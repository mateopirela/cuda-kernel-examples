import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_cpp_src = "torch::Tensor fused_loss(torch::Tensor input, torch::Tensor target, torch::Tensor labels, torch::Tensor acc, double scaling);"

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

#define NSLOT 32
#define TPF 512   // streaming kernel: one batch row per block, up to 512 columns
#define TPG 256   // generic fallback kernel
#define UNR 4

// ---------------------------------------------------------------------------
// Fast path. One block per batch element covers the full 512-wide row, so the
// block reads its input/target slab as two long sequential streams (the rows
// of one batch element are contiguous in memory) -> best DRAM row locality.
// Each thread owns one column and accumulates the online-softmax statistics of
// both tensors in a single pass; chunks of UNR rows are prefetched one
// iteration ahead (explicit double buffering) so many loads are always in
// flight and the dependent exp/update chain never gates memory throughput.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(TPF)
kl_ce_stream_kernel(const float* __restrict__ input,
                    const float* __restrict__ target,
                    const int64_t* __restrict__ labels,
                    const int C, const int L,
                    double* __restrict__ acc)
{
    const int b = blockIdx.x;
    const int l = threadIdx.x;
    const bool act = (l < L);
    const int lc = act ? l : 0;   // clamp keeps out-of-range threads in-bounds

    const int64_t st = (int64_t)L;
    const float* ip = input + ((int64_t)b * (int64_t)C) * st + (int64_t)lc;
    const float* tp = target + ((int64_t)b * (int64_t)C) * st + (int64_t)lc;
    const int lbl = act ? (int)labels[(int64_t)b * st + (int64_t)lc] : -1;

    float mx[UNR], sx[UNR], mt[UNR], sg[UNR], ug[UNR];
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
        mx[k] = -INFINITY; sx[k] = 0.f; mt[k] = -INFINITY; sg[k] = 0.f; ug[k] = 0.f;
    }
    float xlab = 0.f;

    float cv[UNR], ct[UNR];
#pragma unroll
    for (int k = 0; k < UNR; ++k) {           // prologue: chunk 0
        const bool ok = (k < C);
        cv[k] = ok ? ip[(int64_t)k * st] : 0.f;
        ct[k] = ok ? tp[(int64_t)k * st] : 0.f;
    }

    for (int c = 0; c < C; c += UNR) {
        float nv[UNR], ntv[UNR];
        const int cn = c + UNR;               // prefetch the NEXT chunk first
#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            const bool ok = (cn + k < C);
            nv[k]  = ok ? ip[(int64_t)(cn + k) * st] : 0.f;
            ntv[k] = ok ? tp[(int64_t)(cn + k) * st] : 0.f;
        }
#pragma unroll
        for (int k = 0; k < UNR; ++k) {       // then consume the CURRENT chunk
            if (c + k < C) {
                const float x = cv[k], t = ct[k];
                float m = fmaxf(mx[k], x);
                sx[k] = sx[k] * __expf(mx[k] - m) + __expf(x - m);
                mx[k] = m;
                m = fmaxf(mt[k], t);
                const float s = __expf(mt[k] - m);
                const float e = __expf(t - m);
                sg[k] = sg[k] * s + e;
                ug[k] = ug[k] * s + e * (t - x);
                mt[k] = m;
                xlab = (c + k == lbl) ? x : xlab;
            }
        }
#pragma unroll
        for (int k = 0; k < UNR; ++k) { cv[k] = nv[k]; ct[k] = ntv[k]; }
    }

    float Mx = mx[0], Mt = mt[0];
#pragma unroll
    for (int k = 1; k < UNR; ++k) { Mx = fmaxf(Mx, mx[k]); Mt = fmaxf(Mt, mt[k]); }
    float Sx = 0.f, T = 0.f, U = 0.f;
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
        Sx += sx[k] * __expf(mx[k] - Mx);
        const float s = __expf(mt[k] - Mt);
        T  += sg[k] * s;
        U  += ug[k] * s;
    }

    // KL = sum_c p*(t-x) + lse_x - lse_t   (p = softmax(target), batchmean divisor later)
    // CE = lse_x - x[label]                (mean divisor later)
    double kl = 0.0, ce = 0.0;
    if (act) {
        const double lse_x = (double)Mx + (double)logf(Sx);
        const double lse_t = (double)Mt + (double)logf(T);
        kl = (double)U / (double)T + lse_x - lse_t;
        ce = lse_x - (double)xlab;
    }

    __shared__ double sh[2 * TPF];
    sh[threadIdx.x] = kl;
    sh[TPF + threadIdx.x] = ce;
    __syncthreads();
#pragma unroll
    for (int s = TPF / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh[threadIdx.x] += sh[threadIdx.x + s];
            sh[TPF + threadIdx.x] += sh[TPF + threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double* a = acc + (size_t)(blockIdx.x & (NSLOT - 1)) * 2;
        atomicAdd(a, sh[0]);
        atomicAdd(a + 1, sh[TPF]);
    }
}

// ---------------------------------------------------------------------------
// Generic fallback for L > 512: tile the columns, one thread per column.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(TPG)
kl_ce_generic_kernel(const float* __restrict__ input,
                     const float* __restrict__ target,
                     const int64_t* __restrict__ labels,
                     const int C, const int L, const int nlt,
                     double* __restrict__ acc)
{
    const int b = blockIdx.x / nlt;
    const int lr = (blockIdx.x - b * nlt) * TPG + threadIdx.x;
    const bool act = (lr < L);
    const int l = act ? lr : 0;

    const int64_t st = (int64_t)L;
    const int64_t base = ((int64_t)b * (int64_t)C) * st + (int64_t)l;
    const int lbl = (int)labels[(int64_t)b * st + (int64_t)l];

    const float* __restrict__ ip = input + base;
    const float* __restrict__ tp = target + base;

    float mx[UNR], sx[UNR], mt[UNR], sg[UNR], ug[UNR];
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
        mx[k] = -INFINITY; sx[k] = 0.f; mt[k] = -INFINITY; sg[k] = 0.f; ug[k] = 0.f;
    }
    float xlab = 0.f;

    int c = 0;
    for (; c + UNR <= C; c += UNR) {
        float xv[UNR], tv[UNR];
#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            xv[k] = ip[(int64_t)(c + k) * st];
            tv[k] = tp[(int64_t)(c + k) * st];
        }
#pragma unroll
        for (int k = 0; k < UNR; ++k) {
            const float x = xv[k], t = tv[k];
            float m = fmaxf(mx[k], x);
            sx[k] = sx[k] * __expf(mx[k] - m) + __expf(x - m);
            mx[k] = m;
            m = fmaxf(mt[k], t);
            const float s = __expf(mt[k] - m);
            const float e = __expf(t - m);
            sg[k] = sg[k] * s + e;
            ug[k] = ug[k] * s + e * (t - x);
            mt[k] = m;
            xlab = (c + k == lbl) ? x : xlab;
        }
    }
    for (; c < C; ++c) {
        const float x = ip[(int64_t)c * st];
        const float t = tp[(int64_t)c * st];
        float m = fmaxf(mx[0], x);
        sx[0] = sx[0] * __expf(mx[0] - m) + __expf(x - m);
        mx[0] = m;
        m = fmaxf(mt[0], t);
        const float s = __expf(mt[0] - m);
        const float e = __expf(t - m);
        sg[0] = sg[0] * s + e;
        ug[0] = ug[0] * s + e * (t - x);
        mt[0] = m;
        xlab = (c == lbl) ? x : xlab;
    }

    float Mx = mx[0], Mt = mt[0];
#pragma unroll
    for (int k = 1; k < UNR; ++k) { Mx = fmaxf(Mx, mx[k]); Mt = fmaxf(Mt, mt[k]); }
    float Sx = 0.f, T = 0.f, U = 0.f;
#pragma unroll
    for (int k = 0; k < UNR; ++k) {
        Sx += sx[k] * __expf(mx[k] - Mx);
        const float s = __expf(mt[k] - Mt);
        T  += sg[k] * s;
        U  += ug[k] * s;
    }

    double kl = 0.0, ce = 0.0;
    if (act) {
        const double lse_x = (double)Mx + (double)logf(Sx);
        const double lse_t = (double)Mt + (double)logf(T);
        kl = (double)U / (double)T + lse_x - lse_t;
        ce = lse_x - (double)xlab;
    }

    __shared__ double sh[2 * TPG];
    sh[threadIdx.x] = kl;
    sh[TPG + threadIdx.x] = ce;
    __syncthreads();
#pragma unroll
    for (int s = TPG / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sh[threadIdx.x] += sh[threadIdx.x + s];
            sh[TPG + threadIdx.x] += sh[TPG + threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        double* a = acc + (size_t)(blockIdx.x & (NSLOT - 1)) * 2;
        atomicAdd(a, sh[0]);
        atomicAdd(a + 1, sh[TPG]);
    }
}

// Single block: reduce the slots, normalise (batchmean KL + mean CE), apply
// torch.remainder, and re-zero the persistent accumulator for the next launch.
__global__ void final_kernel(double* __restrict__ acc, const double scale,
                             const double invB, const double invBL,
                             float* __restrict__ out)
{
    double kl = 0.0, ce = 0.0;
#pragma unroll
    for (int i = 0; i < NSLOT; ++i) {
        kl += acc[2 * i];
        ce += acc[2 * i + 1];
        acc[2 * i] = 0.0;
        acc[2 * i + 1] = 0.0;
    }
    double v = kl * invB + ce * invBL;
    double m = fmod(v, scale);
    if (m != 0.0 && ((m < 0.0) != (scale < 0.0))) m += scale;  // torch.remainder
    out[0] = (float)m;
}

torch::Tensor fused_loss(torch::Tensor input, torch::Tensor target,
                         torch::Tensor labels, torch::Tensor acc, double scaling)
{
    const int B = (int)input.size(0);
    const int C = (int)input.size(1);
    const int L = (int)input.size(2);

    auto out = torch::empty({}, input.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (L <= TPF) {
        kl_ce_stream_kernel<<<dim3((unsigned)B), TPF, 0, stream>>>(
            input.data_ptr<float>(), target.data_ptr<float>(),
            labels.data_ptr<int64_t>(), C, L, acc.data_ptr<double>());
    } else {
        const int nlt = (L + TPG - 1) / TPG;
        const dim3 grid((unsigned)(nlt * B));
        kl_ce_generic_kernel<<<grid, TPG, 0, stream>>>(
            input.data_ptr<float>(), target.data_ptr<float>(),
            labels.data_ptr<int64_t>(), C, L, nlt, acc.data_ptr<double>());
    }

    final_kernel<<<dim3(1), dim3(1), 0, stream>>>(
        acc.data_ptr<double>(), scaling,
        1.0 / (double)B, 1.0 / ((double)B * (double)L),
        out.data_ptr<float>());

    return out;
}
"""

_ext = load_inline(
    name="fused_kl_ce_loss_v5",
    cpp_sources=_cpp_src,
    cuda_sources=_cuda_src,
    functions=["fused_loss"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, num_classes, scaling_factor):
        super().__init__()
        self.scaling_factor = float(scaling_factor)
        self._acc = None

    def forward(self, input, target, target_labels):
        acc = self._acc
        if acc is None:
            acc = torch.zeros(2 * 32, dtype=torch.float64, device=input.device)
            self._acc = acc
        return _ext.fused_loss(
            input.contiguous(), target.contiguous(),
            target_labels.contiguous(), acc, self.scaling_factor
        )


batch_size = 128
num_classes = 500
sequence_length = 512


def get_inputs():
    input = torch.randn(batch_size, num_classes, sequence_length)
    target = torch.randn(batch_size, num_classes, sequence_length)
    target_labels = torch.randint(0, num_classes, (batch_size, sequence_length))
    return [input, target, target_labels]


def get_init_inputs():
    return [num_classes, 10.0]
