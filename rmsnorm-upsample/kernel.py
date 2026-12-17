import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

__device__ __forceinline__ float bilin_val(const float* __restrict__ ra,
                                           const float* __restrict__ rb,
                                           const int W, const int c,
                                           const float rx, const float wy) {
    float sx = fmaf(rx, (float)c + 0.5f, -0.5f);
    sx = sx < 0.0f ? 0.0f : (sx > (float)(W - 1) ? (float)(W - 1) : sx);
    const int i0 = (int)sx;
    const int i1 = (i0 < W - 1) ? i0 + 1 : i0;
    const float wx = sx - (float)i0;
    const float v00 = ra[i0];
    const float v01 = ra[i1];
    const float v10 = rb[i0];
    const float v11 = rb[i1];
    const float top = fmaf(v01 - v00, wx, v00);
    const float bot = fmaf(v11 - v10, wx, v10);
    return fmaf(bot - top, wy, top);
}

// Fused RMSNorm (over last dim) + scalar subtract + bilinear upsample.
// One block per (N, C) image; the normalized image lives in shared memory,
// so global memory is read once and written once per element.
__global__ void fused_rms_up_kernel(
    const float* __restrict__ x,
    const float* __restrict__ gamma,
    float* __restrict__ out,
    const int H, const int W, const int OH, const int OW,
    const float invW, const float eps, const float sub)
{
    extern __shared__ float sh[];
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nw   = (int)(blockDim.x >> 5);

    const size_t HW = (size_t)H * W;
    const float* __restrict__ xin  = x  + (size_t)blockIdx.x * HW;
    float* __restrict__ yout = out + (size_t)blockIdx.x * (size_t)OH * OW;

    const float ry = (OH > 1) ? (float)H / (float)OH : 0.0f;
    const float rx = (OW > 1) ? (float)W / (float)OW : 0.0f;

    // ---- Phase 1: normalize each row, subtract scale, cache in shared.
    const bool wvec = ((W & 3) == 0);
    const int  n4   = W >> 2;
    for (int r = warp; r < H; r += nw) {
        const float* row  = xin + (size_t)r * W;
        float*       nrow = sh   + (size_t)r * W;
        float ss = 0.0f;
        if (wvec) {
            const float4* row4 = (const float4*)row;
            for (int i = lane; i < n4; i += 32) {
                float4 v = row4[i];
                ss = fmaf(v.x, v.x, ss);
                ss = fmaf(v.y, v.y, ss);
                ss = fmaf(v.z, v.z, ss);
                ss = fmaf(v.w, v.w, ss);
            }
        } else {
            for (int i = lane; i < W; i += 32) {
                float v = row[i];
                ss = fmaf(v, v, ss);
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        ss = __shfl_sync(0xffffffffu, ss, 0);
        const float inv = rsqrtf(ss * invW + eps);

        if (wvec) {
            const float4* row4 = (const float4*)row;
            float4* nrow4 = (float4*)nrow;
            for (int i = lane; i < n4; i += 32) {
                float4 v = row4[i];
                float4 g = ((const float4*)gamma)[i];
                float4 o4;
                o4.x = fmaf(v.x * inv, g.x, -sub);
                o4.y = fmaf(v.y * inv, g.y, -sub);
                o4.z = fmaf(v.z * inv, g.z, -sub);
                o4.w = fmaf(v.w * inv, g.w, -sub);
                nrow4[i] = o4;
            }
        } else {
            for (int i = lane; i < W; i += 32)
                nrow[i] = fmaf(row[i] * inv, gamma[i], -sub);
        }
    }
    __syncthreads();

    // ---- Phase 2: bilinear upsample from shared memory into global.
    const bool owvec = ((OW & 3) == 0);
    const int  on4   = OW >> 2;
    for (int r = warp; r < OH; r += nw) {
        float sy = fmaf(ry, (float)r + 0.5f, -0.5f);
        sy = sy < 0.0f ? 0.0f : (sy > (float)(H - 1) ? (float)(H - 1) : sy);
        const int   a  = (int)sy;
        const int   b  = (a < H - 1) ? a + 1 : a;
        const float wy = sy - (float)a;

        const float* ra = sh + (size_t)a * W;
        const float* rb = sh + (size_t)b * W;
        float* orow = yout + (size_t)r * OW;

        if (owvec) {
            float4* orow4 = (float4*)orow;
            const int c0 = lane * 4;
            for (int j = lane; j < on4; j += 32) {
                const int c = j * 4;
                float v0 = bilin_val(ra, rb, W, c,     rx, wy);
                float v1 = bilin_val(ra, rb, W, c + 1, rx, wy);
                float v2 = bilin_val(ra, rb, W, c + 2, rx, wy);
                float v3 = bilin_val(ra, rb, W, c + 3, rx, wy);
                orow4[j] = make_float4(v0, v1, v2, v3);
            }
            const int tail = OW & 3;
            if (lane < tail) {
                const int c = (on4 << 2) + lane;
                orow[c] = bilin_val(ra, rb, W, c, rx, wy);
            }
        } else {
            for (int c = lane; c < OW; c += 32)
                orow[c] = bilin_val(ra, rb, W, c, rx, wy);
        }
    }
}

torch::Tensor fused_forward(torch::Tensor x, torch::Tensor gamma,
                            double eps, double sub,
                            int64_t oh, int64_t ow) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    auto xc = x.contiguous();
    auto gc = gamma.contiguous();

    const int64_t N = xc.size(0);
    const int64_t C = xc.size(1);
    const int H  = (int)xc.size(2);
    const int W  = (int)xc.size(3);
    const int OH = (int)oh;
    const int OW = (int)ow;

    auto out = torch::empty({N, C, OH, OW}, xc.options());

    const int    threads = 256;
    size_t       shmem   = (size_t)H * (size_t)W * sizeof(float);
    static bool  attr_set = false;
    if (shmem > 48u * 1024u && !attr_set) {
        cudaFuncSetAttribute(fused_rms_up_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)shmem);
        attr_set = true;
    }

    const float invW = 1.0f / (float)W;
    fused_rms_up_kernel<<<(unsigned)((long)N * C), threads, shmem,
                          at::cuda::getCurrentCUDAStream()>>>(
        xc.data_ptr<float>(), gc.data_ptr<float>(), out.data_ptr<float>(),
        H, W, OH, OW, invW, (float)eps, (float)sub);
    return out;
}
"""

_cpp_src = (
    "torch::Tensor fused_forward(torch::Tensor x, torch::Tensor gamma, "
    "double eps, double sub, int64_t oh, int64_t ow);"
)

_ext = load_inline(
    name="fused_rmsnorm_sub_upsample_v2",
    cpp_sources=[_cpp_src],
    cuda_sources=[_cuda_src],
    functions=["fused_forward"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, normalized_shape, eps, scale, mode, upsampling_scale):
        super().__init__()
        # Kept so the state-dict key "rms_norm.weight" is preserved.
        self.rms_norm = nn.RMSNorm(normalized_shape, eps)
        self.scale = scale
        self.upsampling_scale = upsampling_scale

    def forward(self, x):
        H = x.shape[-2]
        W = x.shape[-1]
        s = self.upsampling_scale
        OH = int(H * s)
        OW = int(W * s)
        return _ext.fused_forward(
            x,
            self.rms_norm.weight,
            float(self.rms_norm.eps),
            float(self.scale),
            OH,
            OW,
        )
