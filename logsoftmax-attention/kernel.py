import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor fused_forward(torch::Tensor x,
                            torch::Tensor in_proj_weight,
                            torch::Tensor in_proj_bias,
                            torch::Tensor out_proj_weight,
                            torch::Tensor out_proj_bias,
                            int64_t num_heads);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#define FULL_MASK 0xffffffffu

__global__ void lse_partial_kernel(const float* __restrict__ x,
                                   float* __restrict__ pm,
                                   float* __restrict__ ps,
                                   int L, int N, int E, int NC, int chunks) {
  const int l = blockIdx.y;
  const int e = threadIdx.x;
  const int n0 = blockIdx.x * NC;
  const int n1 = n0 + NC < N ? n0 + NC : N;
  const float* xp = x + (long long)l * N * E + e;

  float m = -INFINITY;
  float s = 0.0f;
  for (int n = n0; n < n1; ++n) {
    const float v = xp[(long long)n * E];
    const float mn = fmaxf(m, v);
    s = s * __expf(m - mn) + __expf(v - mn);
    m = mn;
  }

  const long long idx = ((long long)l * chunks + blockIdx.x) * E + e;
  pm[idx] = m;
  ps[idx] = s;
}

__global__ void lse_combine_kernel(const float* __restrict__ pm,
                                   float* __restrict__ ps,
                                   float* __restrict__ lse,
                                   int L, int E, int chunks) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= L * E) return;
  const int l = idx / E;
  const int e = idx - l * E;

  float m = -INFINITY;
  for (int c = 0; c < chunks; ++c)
    m = fmaxf(m, pm[((long long)l * chunks + c) * E + e]);

  float s = 0.0f;
  for (int c = 0; c < chunks; ++c) {
    const long long o = ((long long)l * chunks + c) * E + e;
    s += ps[o] * expf(pm[o] - m);
  }
  lse[idx] = m + logf(s);
}

__global__ void __launch_bounds__(256) attn_kernel(const float* __restrict__ qkv,
                                                   const float* __restrict__ U,
                                                   float* __restrict__ out,
                                                   int L, int N, int H, int D,
                                                   int E, int E3, float scale) {
  const int n = blockIdx.x;
  const int h = blockIdx.y;

  const int LD = L * D;
  const int LP = L + ((L % 32) == 0 ? 1 : 0);

  extern __shared__ float smem[];
  float* sQ  = smem;                    // L*D
  float* sKT = sQ + LD;                 // D*LP, transposed K with padded stride
  float* sV  = sKT + D * LP;            // L*D
  float* sP  = sV + LD;                 // L*L

  for (int i = threadIdx.x; i < LD; i += blockDim.x) {
    const int l = i / D;
    const int d = i - l * D;
    const float* base = qkv + (long long)((long long)l * N + n) * E3;
    const float* ub   = U + (long long)l * E3;
    const int hd = h * D + d;

    sQ[i]            = (base[hd] - ub[hd]) * scale;
    sKT[d * LP + l]  = base[E + hd] - ub[E + hd];
    sV[i]            = base[2 * E + hd] - ub[2 * E + hd];
  }
  __syncthreads();

  for (int i = threadIdx.x; i < L * L; i += blockDim.x) {
    const int l1 = i / L;
    const int l2 = i - l1 * L;
    const float* qr = sQ + l1 * D;
    float acc = 0.0f;
    #pragma unroll 4
    for (int d = 0; d < D; ++d) acc += qr[d] * sKT[d * LP + l2];
    sP[i] = acc;
  }
  __syncthreads();

  const int warp   = threadIdx.x >> 5;
  const int lane   = threadIdx.x & 31;
  const int nwarps = (int)(blockDim.x >> 5);

  for (int r = warp; r < L; r += nwarps) {
    float* row = sP + r * L;
    float m = -INFINITY;
    for (int c = lane; c < L; c += 32) m = fmaxf(m, row[c]);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, off));

    float s = 0.0f;
    for (int c = lane; c < L; c += 32) {
      const float ev = __expf(row[c] - m);
      row[c] = ev;
      s += ev;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      s += __shfl_xor_sync(FULL_MASK, s, off);

    const float inv = 1.0f / s;
    for (int c = lane; c < L; c += 32) row[c] *= inv;
  }
  __syncthreads();

  for (int i = threadIdx.x; i < LD; i += blockDim.x) {
    const int l1 = i / D;
    const int d  = i - l1 * D;
    const float* prow = sP + l1 * L;
    float acc = 0.0f;
    #pragma unroll 4
    for (int l2 = 0; l2 < L; ++l2) acc += prow[l2] * sV[l2 * D + d];
    out[(long long)((long long)l1 * N + n) * E + h * D + d] = acc;
  }
}

torch::Tensor fused_forward(torch::Tensor x,
                            torch::Tensor in_proj_weight,
                            torch::Tensor in_proj_bias,
                            torch::Tensor out_proj_weight,
                            torch::Tensor out_proj_bias,
                            int64_t num_heads) {
  auto xc = x.contiguous();
  const long long L = xc.size(0);
  const long long N = xc.size(1);
  const long long E = xc.size(2);

  TORCH_CHECK(xc.scalar_type() == torch::kFloat32, "x must be float32");
  TORCH_CHECK((int)(E % num_heads) == 0, "embed_dim must be divisible by num_heads");

  const int H = (int)num_heads;
  const int D = (int)(E / num_heads);
  const int Li = (int)L;
  const int Ni = (int)N;
  const int Ei = (int)E;
  const int E3 = (int)(3 * E);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  auto opts = xc.options();

  const int NC = Ni < 32 ? Ni : 32;
  const int chunks = (Ni + NC - 1) / NC;

  auto pm = torch::empty({L * chunks * E}, opts);
  auto ps = torch::empty({L * chunks * E}, opts);

  lse_partial_kernel<<<dim3((unsigned)chunks, (unsigned)L), (unsigned)Ei, 0, stream>>>(
      xc.data_ptr<float>(), pm.data_ptr<float>(), ps.data_ptr<float>(),
      Li, Ni, Ei, NC, chunks);

  auto lse = torch::empty({L, E}, opts);
  const int total_lse = (int)(L * E);
  lse_combine_kernel<<<(total_lse + 255) / 256, 256, 0, stream>>>(
      pm.data_ptr<float>(), ps.data_ptr<float>(), lse.data_ptr<float>(),
      Li, Ei, chunks);

  auto x2  = xc.view({L * N, E});
  auto qkv = at::addmm(in_proj_bias, x2, in_proj_weight.t());
  auto U   = at::mm(lse, in_proj_weight.t());

  auto attn = torch::empty({L * N, E}, opts);

  const int LP = Li + ((Li % 32) == 0 ? 1 : 0);
  const size_t smem = (size_t)(2 * Li * D + D * LP + Li * Li) * sizeof(float);

  if (smem > 48U * 1024U) {
    static size_t maxcfg = 0;
    if (smem > maxcfg) {
      cudaFuncSetAttribute(attn_kernel,
                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                           (int)smem);
      maxcfg = smem;
    }
  }

  const float scale = 1.0f / sqrtf((float)D);
  attn_kernel<<<dim3((unsigned)Ni, (unsigned)H), 256, smem, stream>>>(
      qkv.data_ptr<float>(), U.data_ptr<float>(), attn.data_ptr<float>(),
      Li, Ni, H, D, Ei, E3, scale);

  auto out = at::addmm(at::add(out_proj_bias, 0.5), attn, out_proj_weight.t());
  return out.view({L, N, E});
}
"""

_ext = load_inline(
    name="fused_logsoftmax_mha_v3",
    cpp_sources=[_CPP_SRC],
    cuda_sources=[_CUDA_SRC],
    functions=["fused_forward"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.log_softmax = nn.LogSoftmax(dim=1)
        self.multihead_attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.num_heads = num_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mha = self.multihead_attn
        return _ext.fused_forward(
            x,
            mha.in_proj_weight,
            mha.in_proj_bias,
            mha.out_proj.weight,
            mha.out_proj.bias,
            self.num_heads,
        )
