import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor fused_forward(torch::Tensor indices, torch::Tensor x,
                            torch::Tensor weight, int64_t num_groups);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

#define FULLMASK 0xffffffffu

__device__ __forceinline__ void st_cs(const float4* p, const float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ void warpred(float& s, float& q) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_down_sync(FULLMASK, s, off);
        q += __shfl_down_sync(FULLMASK, q, off);
    }
}

// ---------------------------------------------------------------------------
// Fused: embedding gather + concat(-1) + GroupNorm.
// torch.cat(emb, x, -1) -> (B,S,D+C); F.group_norm on that 3-D tensor uses
// dim1 (S) as channels, so group g of sample b owns tokens [g*cpg,(g+1)*cpg)
// with ALL D+C features.  One block owns a whole group.  The two sources give
// two linear regions (no warp divergence):
//   E: cpg*D4 float4 gathered from the embedding table  (table stays in L2)
//   X: cpg*C4 float4 read as ONE contiguous stream of x
// Pass 1 accumulates sum/sum^2 (prefix of X is also cached in shared memory so
// the normalising pass does not have to fetch it again), pass 2 writes.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(1024, 1)
k_main(const int64_t* __restrict__ idx,
       const float4* __restrict__ emb4,
       const float4* __restrict__ x4,
       float4* __restrict__ out4,
       const int items, const int S, const int D4, const int C4,
       const int cpg, const int groups, const float inv_n, const float eps,
       const int cache_f4)
{
    extern __shared__ float4 sxc[];
    __shared__ float  sh_s[32];
    __shared__ float  sh_q[32];
    __shared__ float2 sh_mr;

    const int step = (int)blockDim.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw   = (int)(blockDim.x >> 5);
    const int F4   = D4 + C4;
    const int NE   = cpg * D4;
    const int NX   = cpg * C4;
    const int NC   = (cache_f4 < NX) ? cache_f4 : NX;

    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int b = item / groups;
        const int g = item - b * groups;
        const long long tok0 = (long long)b * (long long)S + (long long)g * (long long)cpg;
        const long long xb   = tok0 * (long long)C4;
        const long long ob   = tok0 * (long long)F4;

        float s = 0.f, q = 0.f;

        /* ---- embedding region, pass 1 ---- */
        {
            const int fE = step % D4, tE = step / D4;
            int e = tid, t = e / D4, f = e - t * D4;
            #pragma unroll 2
            for (; e < NE; e += step) {
                const long long r = idx[tok0 + t];
                const float4 v = emb4[r * (long long)D4 + f];
                s += v.x + v.y + v.z + v.w;
                q += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
                f += fE; t += tE;
                if (f >= D4) { f -= D4; ++t; }
            }
        }
        /* ---- x region, pass 1 (prefix cached in shared memory) ---- */
        {
            int e = tid;
            #pragma unroll 2
            for (; e < NC; e += step) {
                const float4 v = x4[xb + e];
                sxc[e] = v;
                s += v.x + v.y + v.z + v.w;
                q += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
            #pragma unroll 2
            for (; e < NX; e += step) {
                const float4 v = x4[xb + e];
                s += v.x + v.y + v.z + v.w;
                q += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }

        warpred(s, q);
        if (lane == 0) { sh_s[warp] = s; sh_q[warp] = q; }
        __syncthreads();
        if (warp == 0) {
            float a = (lane < nw) ? sh_s[lane] : 0.f;
            float c = (lane < nw) ? sh_q[lane] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(FULLMASK, a, off);
                c += __shfl_down_sync(FULLMASK, c, off);
            }
            if (lane == 0) {
                const float m = a * inv_n;
                sh_mr.x = m;
                sh_mr.y = rsqrtf(c * inv_n - m * m + eps);
            }
        }
        __syncthreads();
        const float mean = sh_mr.x;
        const float rstd = sh_mr.y;

        /* ---- embedding region, pass 2 ---- */
        {
            const int fE = step % D4, tE = step / D4;
            int e = tid, t = e / D4, f = e - t * D4;
            #pragma unroll 2
            for (; e < NE; e += step) {
                const long long r = idx[tok0 + t];
                const float4 v = emb4[r * (long long)D4 + f];
                float4 o;
                o.x = (v.x - mean) * rstd;
                o.y = (v.y - mean) * rstd;
                o.z = (v.z - mean) * rstd;
                o.w = (v.w - mean) * rstd;
                st_cs(&out4[ob + t * (long long)F4 + f], o);
                f += fE; t += tE;
                if (f >= D4) { f -= D4; ++t; }
            }
        }
        /* ---- x region, pass 2 ---- */
        {
            const int fX = step % C4, tX = step / C4;
            int e = tid, t = e / C4, f = e - t * C4;
            #pragma unroll 2
            for (; e < NC; e += step) {
                const float4 v = sxc[e];
                float4 o;
                o.x = (v.x - mean) * rstd;
                o.y = (v.y - mean) * rstd;
                o.z = (v.z - mean) * rstd;
                o.w = (v.w - mean) * rstd;
                st_cs(&out4[ob + t * (long long)F4 + D4 + f], o);
                f += fX; t += tX;
                if (f >= C4) { f -= C4; ++t; }
            }
            #pragma unroll 2
            for (; e < NX; e += step) {
                const float4 v = x4[xb + e];
                float4 o;
                o.x = (v.x - mean) * rstd;
                o.y = (v.y - mean) * rstd;
                o.z = (v.z - mean) * rstd;
                o.w = (v.w - mean) * rstd;
                st_cs(&out4[ob + t * (long long)F4 + D4 + f], o);
                f += fX; t += tX;
                if (f >= C4) { f -= C4; ++t; }
            }
        }
    }
}

// scalar fallback (embedding_dim or num_channels not a multiple of 4)
__global__ void __launch_bounds__(1024, 1)
k_scalar(const int64_t* __restrict__ idx,
         const float* __restrict__ emb,
         const float* __restrict__ x,
         float* __restrict__ out,
         const int items, const int S, const int D, const int C,
         const int cpg, const int groups, const float inv_n, const float eps)
{
    __shared__ float  sh_s[32];
    __shared__ float  sh_q[32];
    __shared__ float2 sh_mr;

    const int step = (int)blockDim.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw   = (int)(blockDim.x >> 5);
    const int F    = D + C;
    const int NE   = cpg * D;
    const int NX   = cpg * C;

    for (int item = blockIdx.x; item < items; item += gridDim.x) {
        const int b = item / groups;
        const int g = item - b * groups;
        const long long tok0 = (long long)b * (long long)S + (long long)g * (long long)cpg;
        const long long xb   = tok0 * (long long)C;
        const long long ob   = tok0 * (long long)F;

        float s = 0.f, q = 0.f;
        {
            const int fE = step % D, tE = step / D;
            int e = tid, t = e / D, f = e - t * D;
            #pragma unroll 2
            for (; e < NE; e += step) {
                const float v = emb[(long long)idx[tok0 + t] * (long long)D + f];
                s += v; q += v * v;
                f += fE; t += tE; if (f >= D) { f -= D; ++t; }
            }
        }
        {
            int e = tid;
            #pragma unroll 2
            for (; e < NX; e += step) {
                const float v = x[xb + e];
                s += v; q += v * v;
            }
        }

        warpred(s, q);
        if (lane == 0) { sh_s[warp] = s; sh_q[warp] = q; }
        __syncthreads();
        if (warp == 0) {
            float a = (lane < nw) ? sh_s[lane] : 0.f;
            float c = (lane < nw) ? sh_q[lane] : 0.f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(FULLMASK, a, off);
                c += __shfl_down_sync(FULLMASK, c, off);
            }
            if (lane == 0) {
                const float m = a * inv_n;
                sh_mr.x = m;
                sh_mr.y = rsqrtf(c * inv_n - m * m + eps);
            }
        }
        __syncthreads();
        const float mean = sh_mr.x;
        const float rstd = sh_mr.y;

        {
            const int fE = step % D, tE = step / D;
            int e = tid, t = e / D, f = e - t * D;
            #pragma unroll 2
            for (; e < NE; e += step) {
                const float v = emb[(long long)idx[tok0 + t] * (long long)D + f];
                out[ob + t * (long long)F + f] = (v - mean) * rstd;
                f += fE; t += tE; if (f >= D) { f -= D; ++t; }
            }
        }
        {
            const int fX = step % C, tX = step / C;
            int e = tid, t = e / C, f = e - t * C;
            #pragma unroll 2
            for (; e < NX; e += step) {
                const float v = x[xb + e];
                out[ob + t * (long long)F + D + f] = (v - mean) * rstd;
                f += fX; t += tX; if (f >= C) { f -= C; ++t; }
            }
        }
    }
}

torch::Tensor fused_forward(torch::Tensor indices, torch::Tensor x,
                            torch::Tensor weight, int64_t num_groups) {
    torch::Tensor ic = indices.contiguous();
    torch::Tensor xc = x.contiguous();
    torch::Tensor wc = weight.contiguous();
    if (ic.scalar_type() != at::kLong) ic = ic.to(at::kLong);

    const at::ScalarType in_type = xc.scalar_type();
    if (in_type != at::kFloat) xc = xc.to(at::kFloat);
    if (wc.scalar_type() != at::kFloat) wc = wc.to(at::kFloat);
    TORCH_CHECK(xc.scalar_type() == at::kFloat, "x must be float");
    TORCH_CHECK(wc.scalar_type() == at::kFloat, "weight must be float");
    TORCH_CHECK(xc.dim() == 3, "x must be (B, S, C)");
    TORCH_CHECK(ic.dim() == 2, "indices must be (B, S)");

    const int64_t B = xc.size(0), S = xc.size(1), C = xc.size(2), D = wc.size(1);
    TORCH_CHECK(ic.size(0) == B && ic.size(1) == S, "indices / x shape mismatch");
    TORCH_CHECK(num_groups > 0, "num_groups must be positive");
    TORCH_CHECK(S % num_groups == 0, "S must be divisible by num_groups");

    const int64_t cpg   = S / num_groups;
    const int64_t F     = D + C;
    const int64_t items = B * num_groups;

    torch::Tensor out = torch::empty({B, S, D + C}, xc.options());

    cudaDeviceProp const* props = at::cuda::getCurrentDeviceProperties();
    int grid = (int)std::min<int64_t>(items, (int64_t)props->multiProcessorCount);
    if (grid < 1) grid = 1;

    const float inv_n = 1.0f / (float)(cpg * F);
    const float eps   = 1e-5f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(wc.data_ptr<float>()) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(xc.data_ptr<float>()) & 15u) == 0) &&
        ((reinterpret_cast<uintptr_t>(out.data_ptr<float>()) & 15u) == 0);

    if (aligned && (D % 4 == 0) && (C % 4 == 0)) {
        const int64_t D4 = D / 4, C4 = C / 4, F4 = D4 + C4;
        const int64_t nx     = cpg * C4;
        const int64_t total4 = cpg * F4;
        int block = 1024;
        while (block > 32 && total4 < block) block >>= 1;

        int64_t cap = (int64_t)props->sharedMemPerBlockOptin - 2048;
        if (cap < 0) cap = 0;
        cap = std::min<int64_t>(cap, nx * 16);
        const int cache_f4 = (int)(cap / 16);
        const size_t smem  = (size_t)cache_f4 * 16;

        static bool attr_done = false;
        if (!attr_done) {
            cudaFuncSetAttribute((const void*)k_main,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 (int)((int64_t)props->sharedMemPerBlockOptin - 2048));
            attr_done = true;
        }
        k_main<<<grid, block, smem, stream>>>(
            ic.data_ptr<int64_t>(),
            reinterpret_cast<const float4*>(wc.data_ptr<float>()),
            reinterpret_cast<const float4*>(xc.data_ptr<float>()),
            reinterpret_cast<float4*>(out.data_ptr<float>()),
            (int)items, (int)S, (int)D4, (int)C4, (int)cpg, (int)num_groups,
            inv_n, eps, cache_f4);
    } else {
        const int64_t total = cpg * F;
        int block = 1024;
        while (block > 32 && total < block) block >>= 1;
        k_scalar<<<grid, block, 0, stream>>>(
            ic.data_ptr<int64_t>(), wc.data_ptr<float>(), xc.data_ptr<float>(),
            out.data_ptr<float>(), (int)items, (int)S, (int)D, (int)C,
            (int)cpg, (int)num_groups, inv_n, eps);
    }

    if (in_type != at::kFloat) out = out.to(in_type);
    return out;
}
"""

_ext = load_inline(
    name="fused_gather_groupnorm_v5",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["fused_forward"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, num_groups, num_channels):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.num_groups = num_groups
        self.num_channels = num_channels

    def forward(self, indices, x):
        return _ext.fused_forward(indices, x, self.embedding.weight, self.num_groups)
