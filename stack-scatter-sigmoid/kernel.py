import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline


_cpp_src = r"""
#include <torch/extension.h>
torch::Tensor fused_forward(torch::Tensor x, torch::Tensor indices, torch::Tensor src, int64_t num_stack);
"""

_cuda_src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cstdint>

__device__ __forceinline__ float sigf(float v) {
    return 1.0f / (1.0f + expf(-v));
}

// Vectorized path (W % 4 == 0):
// out[b,s,c,h,w] = sigmoid( (idx[b,s,0,h,w] == c) ? src[b,s,0,h,w] : x[b,c,h,w] )
__global__ __launch_bounds__(256) void fused_vec4_kernel(
    const float* __restrict__ x,
    const int64_t* __restrict__ idx,
    const float* __restrict__ src,
    float* __restrict__ out,
    const int64_t S, const int64_t F, const int64_t H,
    const int64_t W, const int64_t W4, const int64_t total)
{
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t HW = H * W;

    int64_t t = tid;
    const int64_t w4 = t % W4; t /= W4;
    const int64_t h  = t % H;  t /= H;
    const int64_t c  = t % F;  t /= F;
    const int64_t b  = t;

    // Read each x element exactly once, sigmoid applied in registers.
    const int64_t xoff = ((b * F + c) * H + h) * W + w4 * 4;
    const float4 xv = *reinterpret_cast<const float4*>(x + xoff);
    const float sx0 = sigf(xv.x);
    const float sx1 = sigf(xv.y);
    const float sx2 = sigf(xv.z);
    const float sx3 = sigf(xv.w);

    for (int64_t s = 0; s < S; ++s) {
        const int64_t sbase = b * S + s;
        const int64_t ioff = sbase * HW + h * W + w4 * 4;  // 32-byte aligned
        const longlong2 il0 = *reinterpret_cast<const longlong2*>(idx + ioff);
        const longlong2 il1 = *reinterpret_cast<const longlong2*>(idx + ioff + 2);
        const int64_t m0 = il0.x, m1 = il0.y, m2 = il1.x, m3 = il1.y;

        // Only channel 0 of src participates (index extent along dim 2 is 1).
        const int64_t soff = (sbase * F) * HW + h * W + w4 * 4;
        const float4 sv = *reinterpret_cast<const float4*>(src + soff);

        const int64_t ooff = ((sbase * F + c) * H + h) * W + w4 * 4;
        float4 ov;
        ov.x = (m0 == c) ? sigf(sv.x) : sx0;
        ov.y = (m1 == c) ? sigf(sv.y) : sx1;
        ov.z = (m2 == c) ? sigf(sv.z) : sx2;
        ov.w = (m3 == c) ? sigf(sv.w) : sx3;
        *reinterpret_cast<float4*>(out + ooff) = ov;
    }
}

// Scalar fallback (any W).
__global__ __launch_bounds__(256) void fused_scalar_kernel(
    const float* __restrict__ x,
    const int64_t* __restrict__ idx,
    const float* __restrict__ src,
    float* __restrict__ out,
    const int64_t S, const int64_t F, const int64_t H,
    const int64_t W, const int64_t total)
{
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= total) return;
    const int64_t HW = H * W;

    int64_t t = tid;
    const int64_t w = t % W; t /= W;
    const int64_t h = t % H; t /= H;
    const int64_t c = t % F; t /= F;
    const int64_t b = t;

    const float sx = sigf(x[((b * F + c) * H + h) * W + w]);

    for (int64_t s = 0; s < S; ++s) {
        const int64_t sbase = b * S + s;
        const int64_t m = idx[sbase * HW + h * W + w];
        const float v = src[(sbase * F) * HW + h * W + w];
        out[((sbase * F + c) * H + h) * W + w] = (m == c) ? sigf(v) : sx;
    }
}

torch::Tensor fused_forward(torch::Tensor x, torch::Tensor indices, torch::Tensor src, int64_t num_stack) {
    TORCH_CHECK(x.is_cuda(), "x must be CUDA");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "x must be float32");
    TORCH_CHECK(indices.scalar_type() == torch::kInt64, "indices must be int64");

    const int64_t B = x.size(0);
    const int64_t F = x.size(1);
    const int64_t H = x.size(2);
    const int64_t W = x.size(3);
    const int64_t S = num_stack;

    auto xc = x.contiguous();
    auto ic = indices.contiguous();
    auto sc = src.contiguous();
    TORCH_CHECK(sc.size(2) == F, "src channel count mismatch");

    auto out = torch::empty({B, S, F, H, W}, x.options());
    if (out.numel() == 0) return out;

    const float* xp = xc.data_ptr<float>();
    const int64_t* ip = ic.data_ptr<int64_t>();
    const float* sp = sc.data_ptr<float>();
    float* op = out.data_ptr<float>();

    auto stream = at::cuda::getCurrentCUDAStream();
    const int threads = 256;

    if ((W % 4 == 0) &&
        ((reinterpret_cast<uintptr_t>(xp) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(sp) & 15) == 0) &&
        ((reinterpret_cast<uintptr_t>(op) & 15) == 0)) {
        const int64_t W4 = W / 4;
        const int64_t total = B * F * H * W4;
        const int64_t blocks = (total + threads - 1) / threads;
        fused_vec4_kernel<<<blocks, threads, 0, stream.stream()>>>(
            xp, ip, sp, op, S, F, H, W, W4, total);
    } else {
        const int64_t total = B * F * H * W;
        const int64_t blocks = (total + threads - 1) / threads;
        fused_scalar_kernel<<<blocks, threads, 0, stream.stream()>>>(
            xp, ip, sp, op, S, F, H, W, total);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
"""

_ext = load_inline(
    name="fused_stack_scatter_sigmoid_ext",
    cpp_sources=[_cpp_src],
    cuda_sources=[_cuda_src],
    functions=["fused_forward"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, input_features, num_stack, num_classes):
        super().__init__()
        self.sigmoid = nn.Sigmoid()
        self.input_features = input_features
        self.num_stack = num_stack
        self.num_classes = num_classes

    def forward(self, x, indices, src):
        return _ext.fused_forward(x, indices, src, self.num_stack)
