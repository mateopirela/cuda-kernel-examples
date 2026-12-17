import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_src = """
torch::Tensor fused_bn_pool(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, torch::Tensor num_batches_tracked,
    int64_t kd, int64_t kh, int64_t kw,
    int64_t sd, int64_t sh, int64_t sw,
    int64_t pd, int64_t ph, int64_t pw,
    bool training, double eps, double momentum);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#define TPB 256

// Pass 1: per-channel sum and sum-of-squares over (N, D*H*W), vectorized float4.
__global__ void stats_kernel(const float* __restrict__ x,
                             float* __restrict__ sum_buf,
                             float* __restrict__ sq_buf,
                             long long S, int C, int Kc, long long chunk) {
  const int c = blockIdx.y;
  const int n = blockIdx.x / Kc;
  const int k = blockIdx.x - n * Kc;
  const long long base = ((long long)n * C + c) * S;
  const long long start = (long long)k * chunk;
  const long long end = (start + chunk < S) ? start + chunk : S;
  const float* ptr = x + base;
  float s = 0.f, sq = 0.f;

  if ((S & 3LL) == 0) {
    // start and end are both multiples of 4 here.
    const long long n4 = (end - start) >> 2;
    const float4* p4 = reinterpret_cast<const float4*>(ptr + start);
    for (long long i = threadIdx.x; i < n4; i += TPB) {
      const float4 v = p4[i];
      s  += v.x + v.y + v.z + v.w;
      sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
  } else {
    for (long long i = start + threadIdx.x; i < end; i += TPB) {
      const float v = ptr[i];
      s += v;
      sq += v * v;
    }
  }

  __shared__ float sh_s[TPB / 32], sh_sq[TPB / 32];
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  #pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    s  += __shfl_down_sync(0xffffffffu, s, o);
    sq += __shfl_down_sync(0xffffffffu, sq, o);
  }
  if (lane == 0) { sh_s[warp] = s; sh_sq[warp] = sq; }
  __syncthreads();
  if (warp == 0) {
    s  = (lane < TPB / 32) ? sh_s[lane] : 0.f;
    sq = (lane < TPB / 32) ? sh_sq[lane] : 0.f;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      s  += __shfl_down_sync(0xffffffffu, s, o);
      sq += __shfl_down_sync(0xffffffffu, sq, o);
    }
    if (lane == 0) {
      atomicAdd(&sum_buf[c], s);
      atomicAdd(&sq_buf[c], sq);
    }
  }
}

// Finalize batch statistics, update running stats / num_batches_tracked.
__global__ void finalize_kernel(const float* __restrict__ sum_buf,
                                const float* __restrict__ sq_buf,
                                float* __restrict__ mean_buf,
                                float* __restrict__ rstd_buf,
                                float* __restrict__ running_mean,
                                float* __restrict__ running_var,
                                long long* __restrict__ nbt,
                                int C, long long T, float eps, float mom, int update) {
  for (int c = threadIdx.x; c < C; c += blockDim.x) {
    const float mean = sum_buf[c] / (float)T;
    float var = sq_buf[c] / (float)T - mean * mean;
    if (var < 0.f) var = 0.f;
    mean_buf[c] = mean;
    rstd_buf[c] = rsqrtf(var + eps);
    if (update) {
      running_mean[c] = (1.f - mom) * running_mean[c] + mom * mean;
      running_var[c]  = (1.f - mom) * running_var[c]  + mom * var;
    }
  }
  if (update && threadIdx.x == 0 && nbt != nullptr) nbt[0] += 1;
}

// Eval path: statistics come from the running buffers.
__global__ void eval_stats_kernel(const float* __restrict__ rm,
                                  const float* __restrict__ rv,
                                  float* __restrict__ mean_buf,
                                  float* __restrict__ rstd_buf,
                                  int C, float eps) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c < C) {
    mean_buf[c] = rm[c];
    rstd_buf[c] = rsqrtf(rv[c] + eps);
  }
}

// Fused BatchNorm + MaxPool3d + AvgPool3d, specialized for k=2, s=2, p=1.
// Every input element is read at most once; windows are disjoint.
__global__ void pool_spec_kernel(const float* __restrict__ x,
                                 const float* __restrict__ mean_buf,
                                 const float* __restrict__ rstd_buf,
                                 const float* __restrict__ gamma,
                                 const float* __restrict__ beta,
                                 float* __restrict__ out,
                                 int N, int C, int D, int H, int W,
                                 int O1d, int O1h, int O1w,
                                 int O2d, int O2h, int O2w,
                                 long long total) {
  long long idx = (long long)blockIdx.x * TPB + threadIdx.x;
  if (idx >= total) return;
  long long t = idx;
  const int ow = (int)(t % O2w); t /= O2w;
  const int oh = (int)(t % O2h); t /= O2h;
  const int od = (int)(t % O2d); t /= O2d;
  const int c = (int)(t % C);
  const int n = (int)(t / C);
  const float a = gamma[c] * rstd_buf[c];
  const float b = beta[c] - mean_buf[c] * a;
  const float* base = x + ((long long)n * C + c) * (long long)D * H * W;

  float acc = 0.f;
  #pragma unroll
  for (int ad = 0; ad < 2; ++ad) {
    const int mid = od * 2 - 1 + ad;
    if (mid < 0 || mid >= O1d) continue;
    const int id0 = mid * 2 - 1;
    #pragma unroll
    for (int ah = 0; ah < 2; ++ah) {
      const int mih = oh * 2 - 1 + ah;
      if (mih < 0 || mih >= O1h) continue;
      const int ih0 = mih * 2 - 1;
      #pragma unroll
      for (int aw = 0; aw < 2; ++aw) {
        const int miw = ow * 2 - 1 + aw;
        if (miw < 0 || miw >= O1w) continue;
        const int iw0 = miw * 2 - 1;
        float m = -3.402823466e38f;
        #pragma unroll
        for (int d2 = 0; d2 < 2; ++d2) {
          const int id = id0 + d2;
          if (id < 0 || id >= D) continue;
          #pragma unroll
          for (int h2 = 0; h2 < 2; ++h2) {
            const int ih = ih0 + h2;
            if (ih < 0 || ih >= H) continue;
            #pragma unroll
            for (int w2 = 0; w2 < 2; ++w2) {
              const int iw = iw0 + w2;
              if (iw < 0 || iw >= W) continue;
              const float v = a * base[((long long)id * H + ih) * W + iw] + b;
              m = fmaxf(m, v);
            }
          }
        }
        acc += m;
      }
    }
  }
  out[idx] = acc * 0.125f;  // 1 / (2*2*2), count_include_pad=True
}

// Generic fallback for arbitrary kernel/stride/padding.
__global__ void pool_gen_kernel(const float* __restrict__ x,
                                const float* __restrict__ mean_buf,
                                const float* __restrict__ rstd_buf,
                                const float* __restrict__ gamma,
                                const float* __restrict__ beta,
                                float* __restrict__ out,
                                int N, int C, int D, int H, int W,
                                int O1d, int O1h, int O1w,
                                int O2d, int O2h, int O2w,
                                int kd, int kh, int kw,
                                int sd, int sh, int sw,
                                int pd, int ph, int pw,
                                long long total) {
  long long idx = (long long)blockIdx.x * TPB + threadIdx.x;
  if (idx >= total) return;
  long long t = idx;
  const int ow = (int)(t % O2w); t /= O2w;
  const int oh = (int)(t % O2h); t /= O2h;
  const int od = (int)(t % O2d); t /= O2d;
  const int c = (int)(t % C);
  const int n = (int)(t / C);
  const float a = gamma[c] * rstd_buf[c];
  const float b = beta[c] - mean_buf[c] * a;
  const float* base = x + ((long long)n * C + c) * (long long)D * H * W;

  float acc = 0.f;
  for (int ad = 0; ad < kd; ++ad) {
    const int mid = od * sd - pd + ad;
    if (mid < 0 || mid >= O1d) continue;
    const int id0 = mid * sd - pd;
    for (int ah = 0; ah < kh; ++ah) {
      const int mih = oh * sh - ph + ah;
      if (mih < 0 || mih >= O1h) continue;
      const int ih0 = mih * sh - ph;
      for (int aw = 0; aw < kw; ++aw) {
        const int miw = ow * sw - pw + aw;
        if (miw < 0 || miw >= O1w) continue;
        const int iw0 = miw * sw - pw;
        float m = -3.402823466e38f;
        for (int d2 = 0; d2 < kd; ++d2) {
          const int id = id0 + d2;
          if (id < 0 || id >= D) continue;
          for (int h2 = 0; h2 < kh; ++h2) {
            const int ih = ih0 + h2;
            if (ih < 0 || ih >= H) continue;
            for (int w2 = 0; w2 < kw; ++w2) {
              const int iw = iw0 + w2;
              if (iw < 0 || iw >= W) continue;
              const float v = a * base[((long long)id * H + ih) * W + iw] + b;
              m = fmaxf(m, v);
            }
          }
        }
        acc += m;
      }
    }
  }
  out[idx] = acc * (1.0f / (float)(kd * kh * kw));
}

torch::Tensor fused_bn_pool(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
                            torch::Tensor running_mean, torch::Tensor running_var,
                            torch::Tensor num_batches_tracked,
                            int64_t kd, int64_t kh, int64_t kw,
                            int64_t sd, int64_t sh, int64_t sw,
                            int64_t pd, int64_t ph, int64_t pw,
                            bool training, double eps, double momentum) {
  TORCH_CHECK(x.is_cuda(), "x must be CUDA");
  TORCH_CHECK(x.dim() == 5, "expected a 5D tensor");
  auto xc = x.contiguous();
  TORCH_CHECK(xc.scalar_type() == at::kFloat, "expected float32 input");

  const int N = (int)xc.size(0), C = (int)xc.size(1);
  const int D = (int)xc.size(2), H = (int)xc.size(3),   W = (int)xc.size(4);
  const long long S = (long long)D * H * W;
  const long long T = (long long)N * S;

  const int O1d = (int)((D + 2 * pd - kd) / sd + 1);
  const int O1h = (int)((H + 2 * ph - kh) / sh + 1);
  const int O1w = (int)((W + 2 * pw - kw) / sw + 1);
  const int O2d = (int)((O1d + 2 * pd - kd) / sd + 1);
  const int O2h = (int)((O1h + 2 * ph - kh) / sh + 1);
  const int O2w = (int)((O1w + 2 * pw - kw) / sw + 1);

  auto out = torch::empty({N, C, O2d, O2h, O2w}, xc.options());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  torch::Tensor mean_buf, rstd_buf;
  const float* mean_ptr;
  const float* rstd_ptr;

  if (training) {
    const auto opts = xc.options();
    torch::Tensor sum_buf = torch::zeros({C}, opts);
    torch::Tensor sq_buf  = torch::zeros({C}, opts);
    mean_buf = torch::empty({C}, opts);
    rstd_buf = torch::empty({C}, opts);

    long long Kc = (S + (long long)TPB * 32 - 1) / ((long long)TPB * 32);
    if (Kc < 1) Kc = 1;
    if (Kc > 65535) Kc = 65535;
    long long chunk = ((S + Kc - 1) / Kc + 3) & ~3LL;
    if (chunk < 4) chunk = 4;
    Kc = (S + chunk - 1) / chunk;
    if (Kc < 1) Kc = 1;

    dim3 grid((unsigned)((long long)N * Kc), (unsigned)C);
    stats_kernel<<<grid, TPB, 0, stream>>>(
        xc.data_ptr<float>(), sum_buf.data_ptr<float>(), sq_buf.data_ptr<float>(),
        S, C, (int)Kc, chunk);

    const int has_run = (running_mean.numel() > 0) ? 1 : 0;
    finalize_kernel<<<1, TPB, 0, stream>>>(
        sum_buf.data_ptr<float>(), sq_buf.data_ptr<float>(),
        mean_buf.data_ptr<float>(), rstd_buf.data_ptr<float>(),
        has_run ? running_mean.data_ptr<float>() : nullptr,
        has_run ? running_var.data_ptr<float>() : nullptr,
        num_batches_tracked.numel() > 0
            ? reinterpret_cast<long long*>(num_batches_tracked.data_ptr<int64_t>())
            : nullptr,
        C, T, (float)eps, (float)momentum, has_run);

    mean_ptr = mean_buf.data_ptr<float>();
    rstd_ptr = rstd_buf.data_ptr<float>();
  } else {
    const auto opts = xc.options();
    mean_buf = torch::empty({C}, opts);
    rstd_buf = torch::empty({C}, opts);
    int thr = ((C + 63) / 64) * 64;
    if (thr > 1024) thr = 1024;
    eval_stats_kernel<<<(C + thr - 1) / thr, thr, 0, stream>>>(
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        mean_buf.data_ptr<float>(), rstd_buf.data_ptr<float>(), C, (float)eps);
    mean_ptr = mean_buf.data_ptr<float>();
    rstd_ptr = rstd_buf.data_ptr<float>();
  }

  const long long total = (long long)N * C * O2d * O2h * O2w;
  const unsigned blocks = (unsigned)((total + TPB - 1) / TPB);
  const float* g = gamma.data_ptr<float>();
  const float* bt = beta.data_ptr<float>();
  float* o = out.data_ptr<float>();

  if (kd == 2 && kh == 2 && kw == 2 && sd == 2 && sh == 2 && sw == 2 &&
      pd == 1 && ph == 1 && pw == 1) {
    pool_spec_kernel<<<blocks, TPB, 0, stream>>>(
        xc.data_ptr<float>(), mean_ptr, rstd_ptr, g, bt, o,
        N, C, D, H, W, O1d, O1h, O1w, O2d, O2h, O2w, total);
  } else {
    pool_gen_kernel<<<blocks, TPB, 0, stream>>>(
        xc.data_ptr<float>(), mean_ptr, rstd_ptr, g, bt, o,
        N, C, D, H, W, O1d, O1h, O1w, O2d, O2h, O2w,
        (int)kd, (int)kh, (int)kw, (int)sd, (int)sh, (int)sw,
        (int)pd, (int)ph, (int)pw, total);
  }
  return out;
}
"""

_ext = load_inline(
    name="fused_bn_maxpool_avgpool_ext",
    cpp_sources=[_cpp_src],
    cuda_sources=[_cuda_src],
    functions=["fused_bn_pool"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _to_triple(v):
    if isinstance(v, (tuple, list)):
        return tuple(v)
    return (v, v, v)


class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super().__init__()
        # Keeps the exact state-dict keys of the reference model.
        self.batch_norm = nn.BatchNorm3d(in_channels)
        self.max_pool = nn.MaxPool3d(kernel_size, stride=stride, padding=padding)
        self.avg_pool = nn.AvgPool3d(kernel_size, stride=stride, padding=padding)
        self.kd, self.kh, self.kw = _to_triple(kernel_size)
        self.sd, self.sh, self.sw = _to_triple(stride)
        self.pd, self.ph, self.pw = _to_triple(padding)

    def forward(self, x):
        return _ext.fused_bn_pool(
            x,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.num_batches_tracked,
            self.kd, self.kh, self.kw,
            self.sd, self.sh, self.sw,
            self.pd, self.ph, self.pw,
            bool(self.batch_norm.training),
            float(self.batch_norm.eps),
            float(self.batch_norm.momentum),
        )


def get_inputs():
    input_shape = (512, 3, 64, 64, 64)
    return [torch.randn(*input_shape)]


def get_init_inputs():
    return [3, 64, (2, 2, 2), (2, 2, 2), (1, 1, 1)]
