import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
#include <torch/extension.h>

void cs_unfold(torch::Tensor x1, torch::Tensor x2, torch::Tensor out,
               int64_t KH, int64_t KW, int64_t SH, int64_t SW,
               int64_t PH, int64_t PW, int64_t flags, double eps,
               int64_t sb, int64_t si, int64_t sk);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#define THREAD_TARGET 256

// Exact unsigned div/mod from a float reciprocal estimate.  When every
// dividend is below 2^24 the float conversion is exact, so the estimate is
// within one of the true quotient and one correction step is exact.  The
// products q*d and (q+1)*d stay below 2^25 whenever n,d < 2^24, so 32-bit
// arithmetic is safe here.
__device__ __forceinline__ unsigned uvdivmod(unsigned n, unsigned d, float inv,
                                             bool fast, unsigned* rem) {
    unsigned q;
    if (fast) {
        q = (unsigned)((float)n * inv);
        if (q * d > n) --q;
        else if ((q + 1) * d <= n) ++q;
    } else {
        q = n / d;
    }
    *rem = n - q * d;
    return q;
}

// One thread evaluates one element t of the similarity tensor seen by the
// reference: with t' = q*L + l (kernel position q, unfold block l) the
// "viewed" tensor index is (i, k) = (t / K, t % K).  When axis 2 is reduced
// away, K consecutive threads form one output element and are combined in
// shared memory.
__global__ void cs_kernel(const float* __restrict__ x1,
                          const float* __restrict__ x2,
                          float* __restrict__ out,
                          const int C, const int H, const int W,
                          const int KW, const int K, const int NG,
                          const int SH, const int SW, const int PH, const int PW,
                          const int OW, const int L, const int TK,
                          const float eps,
                          const float invL, const float invOW, const float invKW,
                          const float invK, const bool fast,
                          const long long sb, const long long si, const long long sk,
                          const int flags)
{
    extern __shared__ float sh[];

    const int b = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int ntp = NG * K;                 // active threads per block
    const int t = (int)blockIdx.x * ntp + tid;
    const bool inblk = (tid < ntp);
    const bool valid = inblk && (t < TK);

    float S = 0.0f;

    if (valid) {
        unsigned l, kw, ow;
        const unsigned q  = uvdivmod((unsigned)t, (unsigned)L, invL, fast, &l);
        const unsigned kh = uvdivmod(q, (unsigned)KW, invKW, fast, &kw);
        const unsigned oh = uvdivmod(l, (unsigned)OW, invOW, fast, &ow);

        const int r = (int)oh * SH - PH + (int)kh;
        const int col = (int)ow * SW - PW + (int)kw;

        if ((unsigned)r < (unsigned)H && (unsigned)col < (unsigned)W) {
            const long long cs = (long long)H * (long long)W;
            const long long base = (((long long)b * (long long)C) * cs)
                                 + (long long)r * (long long)W + (long long)col;
            const float* p1 = x1 + base;
            const float* p2 = x2 + base;
            float dot = 0.0f, na = 0.0f, nb = 0.0f;
            if (C == 3) {
                const float a0 = __ldg(p1);
                const float a1 = __ldg(p1 + cs);
                const float a2 = __ldg(p1 + 2 * cs);
                const float c0 = __ldg(p2);
                const float c1 = __ldg(p2 + cs);
                const float c2 = __ldg(p2 + 2 * cs);
                dot = fmaf(a0, c0, fmaf(a1, c1, a2 * c2));
                na  = fmaf(a0, a0, fmaf(a1, a1, a2 * a2));
                nb  = fmaf(c0, c0, fmaf(c1, c1, c2 * c2));
            } else {
                for (int c = 0; c < C; ++c) {
                    const float a = __ldg(p1 + (long long)c * cs);
                    const float v = __ldg(p2 + (long long)c * cs);
                    dot += a * v;
                    na  += a * a;
                    nb  += v * v;
                }
            }
            // dot / max(sqrt(na)*sqrt(nb), eps) == dot / sqrt(max(na*nb, eps^2))
            S = dot * rsqrtf(fmaxf(na * nb, eps * eps));
        }
    }

    const int keepB = flags & 1;
    const int keepI = (flags >> 1) & 1;
    const int keepK = (flags >> 2) & 1;

    if (keepK != 0) {
        if (valid) {
            unsigned ki;
            const unsigned idx_i = uvdivmod((unsigned)t, (unsigned)K, invK, fast, &ki);
            long long off = 0;
            if (keepB) off += (long long)b * sb;
            if (keepI) off += (long long)idx_i * si;
            off += (long long)ki * sk;
            if (keepB && keepI) out[off] = S;
            else atomicAdd(out + off, S);
        }
    } else {
        // ntp is a multiple of K and block starts are multiples of ntp, so no
        // group of K ever straddles two blocks; thread tid<K leads group tid.
        if (inblk) sh[tid] = S;
        __syncthreads();
        const int g = (int)blockIdx.x * NG + tid;
        if (tid < NG && g < L) {
            float gs = 0.0f;
            const int base = tid * K;
            for (int j = 0; j < K; ++j) gs += sh[base + j];
            long long off = 0;
            if (keepB) off += (long long)b * sb;
            if (keepI) off += (long long)g * si;
            if (keepB && keepI) out[off] = gs;
            else atomicAdd(out + off, gs);
        }
    }
}

void cs_unfold(torch::Tensor x1, torch::Tensor x2, torch::Tensor out,
               int64_t KH, int64_t KW, int64_t SH, int64_t SW,
               int64_t PH, int64_t PW, int64_t flags, double eps,
               int64_t sb, int64_t si, int64_t sk) {
    TORCH_CHECK(x1.dim() == 4 && x2.dim() == 4, "cs_unfold requires 4D inputs");
    TORCH_CHECK(x1.scalar_type() == at::kFloat && x2.scalar_type() == at::kFloat,
                "cs_unfold requires float32 inputs");
    TORCH_CHECK(x1.is_cuda() && x2.is_cuda() && out.is_cuda(),
                "cs_unfold requires CUDA tensors");
    TORCH_CHECK(x1.sizes() == x2.sizes(), "cs_unfold requires identical input shapes");
    TORCH_CHECK(out.is_contiguous(), "cs_unfold requires a contiguous output");

    const int B = (int)x1.size(0);
    const int C = (int)x1.size(1);
    const int H = (int)x1.size(2);
    const int W = (int)x1.size(3);
    const int KHv = (int)KH, KWv = (int)KW;
    const int SHv = (int)SH, SWv = (int)SW;
    const int PHv = (int)PH, PWv = (int)PW;
    TORCH_CHECK(KHv > 0 && KWv > 0 && SHv > 0 && SWv > 0, "cs_unfold: bad window/stride");
    TORCH_CHECK(H + 2 * PHv - KHv >= 0 && W + 2 * PWv - KWv >= 0,
                "cs_unfold: window larger than input");

    const int OH = (H + 2 * PHv - KHv) / SHv + 1;
    const int OW = (W + 2 * PWv - KWv) / SWv + 1;
    const int L = OH * OW;
    const int K = KHv * KWv;
    const long long TK = (long long)L * (long long)K;
    TORCH_CHECK(TK < 2147483647LL, "cs_unfold: problem too large");

    int ngroups = THREAD_TARGET / K;
    if (ngroups < 1) ngroups = 1;
    const int ntp = ngroups * K;
    int nthreads = ((ntp + 31) / 32) * 32;
    TORCH_CHECK(nthreads <= 1024, "cs_unfold: kernel axis too large for one block");
    const long long nblk = ((long long)L + ngroups - 1) / ngroups;
    TORCH_CHECK(nblk > 0 && nblk < 2147483647LL && (long long)B < 65536,
                "cs_unfold: grid too large");

    const bool fast = (TK < (1LL << 24));
    const float invL = 1.0f / (float)L;
    const float invOW = 1.0f / (float)OW;
    const float invKW = 1.0f / (float)KWv;
    const float invK = 1.0f / (float)K;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    dim3 grid((unsigned)nblk, (unsigned)B);
    cs_kernel<<<grid, nthreads, (size_t)nthreads * sizeof(float), stream>>>(
        x1.data_ptr<float>(), x2.data_ptr<float>(), out.data_ptr<float>(),
        C, H, W, KWv, K, ngroups, SHv, SWv, PHv, PWv, OW, L, (int)TK,
        (float)eps, invL, invOW, invKW, invK, fast,
        (long long)sb, (long long)si, (long long)sk, (int)flags);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

_ext = load_inline(
    name="fused_unfold_cossim_einsum_v8",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["cs_unfold"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def _make_plan(equation, B, L, K2):
    """Parse 'xyz->...' for the similarity tensor of shape (B, L, K2):
    axis 0 -> batch, axis 1 -> the 'i' axis (t/K), axis 2 -> the 'k' axis (t%K).
    Returns (shape, flags, stride_b, stride_i, stride_k) where a set flag bit
    means that axis is kept, an unset bit means it is reduced away."""
    s = equation.replace(" ", "")
    parts = s.split("->")
    if len(parts) != 2:
        raise ValueError("unsupported einsum equation: %r" % (equation,))
    lhs, rhs = parts[0], parts[1]
    if len(lhs) != 3 or len(set(lhs)) != 3:
        raise ValueError("unsupported einsum equation: %r" % (equation,))
    if len(set(rhs)) != len(rhs) or any(c not in lhs for c in rhs):
        raise ValueError("unsupported einsum equation: %r" % (equation,))

    idx = {lhs[0]: 0, lhs[1]: 1, lhs[2]: 2}
    keep = [idx[c] for c in rhs]

    dims = (B, L, K2)
    strides = [0, 0, 0]
    acc = 1
    for a in reversed(keep):
        strides[a] = acc
        acc *= dims[a]
    shape = tuple(dims[a] for a in keep)

    flags = 0
    if 0 in keep:
        flags |= 1
    if 1 in keep:
        flags |= 2
    if 2 in keep:
        flags |= 4
    return shape, flags, strides[0], strides[1], strides[2]


class ModelNew(nn.Module):
    def __init__(self, kernel_size, stride, padding, einsum_equation):
        super().__init__()
        self.einsum_equation = einsum_equation
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self._plans = {}

    def forward(self, x1, x2):
        a1 = x1.contiguous()
        a2 = x2.contiguous()

        B = a1.shape[0]
        C = a1.shape[1]
        H = a1.shape[2]
        W = a1.shape[3]

        if isinstance(self.kernel_size, int):
            KH = KW = self.kernel_size
        else:
            KH, KW = self.kernel_size
        if isinstance(self.stride, int):
            SH = SW = self.stride
        else:
            SH, SW = self.stride
        if isinstance(self.padding, int):
            PH = PW = self.padding
        else:
            PH, PW = self.padding

        OH = (H + 2 * PH - KH) // SH + 1
        OW = (W + 2 * PW - KW) // SW + 1
        L = OH * OW
        K = KH * KW

        key = (B, L, K)
        plan = self._plans.get(key)
        if plan is None:
            plan = _make_plan(self.einsum_equation, B, L, K)
            self._plans[key] = plan
        shape, flags, sb, si, sk = plan

        if (flags & 3) == 3:
            out = torch.empty(shape, device=a1.device, dtype=a1.dtype)
        else:
            out = torch.zeros(shape, device=a1.device, dtype=a1.dtype)

        _ext.cs_unfold(a1, a2, out, KH, KW, SH, SW, PH, PW, flags, 1e-8, sb, si, sk)
        return out
