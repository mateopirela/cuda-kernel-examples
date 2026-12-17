import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

_CPP_SRC = r"""
#include <torch/extension.h>
torch::Tensor fused_reflect_triu_sel(torch::Tensor x, int64_t pl, int64_t pr, int64_t pt, int64_t pb);
"""

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <algorithm>

static int* pinned_count_slot() {
    static int* slot = nullptr;
    if (slot == nullptr) {
        if (cudaHostAlloc((void**)&slot, sizeof(int), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            slot = nullptr;
        }
    }
    return slot;
}

// Reflection index; valid PyTorch reflection padding implies one reflection.
__device__ __forceinline__ int reflecti(int i, int n) {
    if (i >= n) i = 2 * (n - 1) - i;
    else if (i < 0) i = -i;
    return i;
}

// ---------------------------------------------------------------------------
// Single fused pass: reflection pad + triu (skip w<h entirely) + >0 test +
// stream compaction.  One warp per padded row; surviving values are compacted
// into the warp's private dynamic-shared-memory slice.  The block's global
// output offset is resolved with a decoupled look-back whose spin/flag reads
// are processed four blocks at a time (group-parallel) to keep the dependent
// chain short.  x is read exactly once; the result is written exactly once.
// ---------------------------------------------------------------------------
template <int K>
__global__ void __launch_bounds__(K * 32)
rs_kernel(const float *__restrict__ x,
          float *__restrict__ out,
          int *__restrict__ parr,   // partial count per block (state 1)
          int *__restrict__ iarr,   // inclusive prefix count per block (state 2)
          int *__restrict__ sarr,   // 0 = none, 1 = partial, 2 = inclusive
          long long R, long long OH, int OW, int H, int W,
          int pl, int pt)
{
    extern __shared__ float smem[];
    __shared__ int wcap[K];
    __shared__ int wcnt[K];
    __shared__ int sbase_sh;

    const int b    = (int)blockIdx.x;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int q    = tid >> 5;
    const unsigned lt = (1u << lane) - 1u;

    // This block owns padded rows [b*K, b*K+K); warp q owns row b*K+q.
    long long rb  = (long long)b * (long long)K;
    long long nc0 = rb / OH;
    int h0 = (int)(rb - nc0 * OH);

    int hq = h0 + q;
    long long ncl = nc0;
    while (hq >= OH) { hq -= (int)OH; ++ncl; }

    const bool active = (rb + (long long)q < R);

    // Structural maximum number of elements kept by triu in this row.
    int capq = 0;
    if (active) {
        long long n = (long long)OW - (long long)hq;
        if (n > 0) capq = (n > (long long)OW) ? OW : (int)n;
    }
    if (lane == 0) wcap[q] = capq;
    __syncthreads();

    int rbase = 0;
    for (int i = 0; i < q; ++i) rbase += wcap[i];

    int wb = 0;
    if (active) {
        const int iy = reflecti(hq - pt, H);
        const float *__restrict__ row =
            x + (ncl * (long long)H + (long long)iy) * (long long)W;

        // Stream 8 independent loads per lane; never touch w < h.
        for (int w0 = hq; w0 < OW; w0 += 256) {
            float v[8];
            unsigned m[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ww = w0 + lane + 32 * j;
                float val = 0.f;
                if (ww < OW) val = __ldcs(row + reflecti(ww - pl, W));
                v[j] = val;
                m[j] = __ballot_sync(0xffffffffu, val > 0.f);
            }
            int acc = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (v[j] > 0.f)
                    smem[rbase + wb + acc + __popc(m[j] & lt)] = v[j];
                acc += __popc(m[j]);
            }
            wb += acc;
        }
    }

    if (lane == 0) wcnt[q] = wb;
    __syncthreads();

    if (tid == 0) {
        int blockcnt = 0;
        #pragma unroll
        for (int i = 0; i < K; ++i) blockcnt += wcnt[i];

        parr[b] = blockcnt;
        __threadfence();
        sarr[b] = 1;

        // Exclusive prefix over all predecessor blocks, stopping at the first
        // inclusive one.  Flag/label reads are issued for four blocks at a
        // time so the dependent latency chain shrinks ~4x.
        int prefix = 0;
        for (int g = (b - 1) & ~3; g >= 0; g -= 4) {
            int f0 = *(volatile int *)(sarr + g);
            int f1 = (g + 1 < b) ? *(volatile int *)(sarr + g + 1) : 1;
            int f2 = (g + 2 < b) ? *(volatile int *)(sarr + g + 2) : 1;
            int f3 = (g + 3 < b) ? *(volatile int *)(sarr + g + 3) : 1;
            bool ok = (f0 != 0) && ((g + 1 >= b) || f1 != 0) &&
                      ((g + 2 >= b) || f2 != 0) && ((g + 3 >= b) || f3 != 0);
            while (!ok) {
                f0 = *(volatile int *)(sarr + g);
                f1 = (g + 1 < b) ? *(volatile int *)(sarr + g + 1) : 1;
                f2 = (g + 2 < b) ? *(volatile int *)(sarr + g + 2) : 1;
                f3 = (g + 3 < b) ? *(volatile int *)(sarr + g + 3) : 1;
                ok = (f0 != 0) && ((g + 1 >= b) || f1 != 0) &&
                     ((g + 2 >= b) || f2 != 0) && ((g + 3 >= b) || f3 != 0);
            }
            __threadfence();

            // Scan top-down; the first inclusive entry ends the walk.
            bool stopped = false;
            int acc = 0;
            if (g + 3 < b) {
                if (f3 == 2) { prefix += *(volatile int *)(iarr + g + 3); stopped = true; }
                else acc += *(volatile int *)(parr + g + 3);
            }
            if (!stopped && g + 2 < b) {
                if (f2 == 2) { prefix += acc + *(volatile int *)(iarr + g + 2); stopped = true; }
                else acc += *(volatile int *)(parr + g + 2);
            }
            if (!stopped && g + 1 < b) {
                if (f1 == 2) { prefix += acc + *(volatile int *)(iarr + g + 1); stopped = true; }
                else acc += *(volatile int *)(parr + g + 1);
            }
            if (!stopped && g + 0 < b) {
                if (f0 == 2) { prefix += acc + *(volatile int *)(iarr + g); stopped = true; }
                else acc += *(volatile int *)(parr + g);
            }
            if (!stopped) prefix += acc;
            if (stopped) break;
        }

        sbase_sh = prefix;
        iarr[b] = prefix + blockcnt;
        __threadfence();
        sarr[b] = 2;
    }
    __syncthreads();

    // The only global write of the pipeline: shared -> output, in order.
    const int sbase = sbase_sh;
    int obase = 0;
    for (int i = 0; i < q; ++i) obase += wcnt[i];
    const int cntq = wcnt[q];
    const float *__restrict__ src = smem + rbase;
    float *__restrict__ dst = out + (long long)sbase + obase;
    for (int i = lane; i < cntq; i += 32) __stcs(dst + i, src[i]);
}

// ---------------------------------------------------------------------------
// Two-pass fallback for outputs too wide to stage in one block's shared memory.
// ---------------------------------------------------------------------------
#define NT2 256
#define NW2 (NT2 / 32)
#define MAXB 2048

__global__ void __launch_bounds__(NT2)
compact_kernel(const float *__restrict__ x, float *__restrict__ scratch,
               int *__restrict__ counts, int *__restrict__ total,
               long long R, int B, int OH, int OW, int Cstr,
               int H, int W, int pl, int pt)
{
    const int b = (int)blockIdx.x;
    const long long r0 = (long long)b * R / B;
    const long long r1 = (long long)(b + 1) * R / B;
    float *__restrict__ dst = scratch + (long long)b * Cstr;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    __shared__ int warpSums[2][NW2];

    int local = 0;
    long long nc = r0 / OH;
    int h = (int)(r0 - nc * OH);
    const long long hw = (long long)H * (long long)W;
    int tile = 0;

    for (long long r = r0; r < r1; ++r) {
        const int iy = reflecti(h - pt, H);
        const float *__restrict__ row = x + nc * hw + (long long)iy * (long long)W;
        for (int wt = h; wt < OW; wt += NT2) {
            const int p = tile & 1;
            const int w = wt + tid;
            bool cond = false;
            float val = 0.f;
            if (w < OW) { val = __ldcs(row + reflecti(w - pl, W)); cond = val > 0.f; }
            const unsigned m = __ballot_sync(0xffffffffu, cond);
            if (lane == 0) warpSums[p][wid] = __popc(m);
            __syncthreads();
            int wb = 0, tot = 0;
            #pragma unroll
            for (int i = 0; i < NW2; ++i) {
                if (i < wid) wb += warpSums[p][i];
                tot += warpSums[p][i];
            }
            if (cond) __stcg(dst + local + wb + __popc(m & ((1u << lane) - 1u)), val);
            local += tot;
            ++tile;
        }
        ++h;
        if (h == OH) { h = 0; ++nc; }
    }
    if (tid == 0) { counts[b] = local; atomicAdd(total, local); }
}

__global__ void __launch_bounds__(NT2)
scatter_kernel(const float *__restrict__ scratch, const int *__restrict__ counts,
               float *__restrict__ out, int B, int Cstr)
{
    const int b = (int)blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int s_counts[MAXB];
    __shared__ int s_csum[NT2];

    for (int i = tid; i < B; i += NT2) s_counts[i] = counts[i];
    __syncthreads();

    const int chunk = (B + NT2 - 1) / NT2;
    const int c0 = tid * chunk;
    const int c1 = (c0 + chunk < B) ? (c0 + chunk) : B;
    int sum = 0;
    for (int i = c0; i < c1; ++i) sum += s_counts[i];
    s_csum[tid] = sum;
    __syncthreads();

    const int owner = b / chunk;
    int base = 0;
    for (int i = 0; i < owner; ++i) base += s_csum[i];
    for (int i = owner * chunk; i < b; ++i) base += s_counts[i];

    const int cnt = counts[b];
    const float *__restrict__ src = scratch + (long long)b * Cstr;
    float *__restrict__ d = out + base;
    for (int i = tid; i < cnt; i += NT2) __stcs(d + i, __ldcg(src + i));
}

// ---------------------------------------------------------------------------
torch::Tensor fused_reflect_triu_sel(torch::Tensor x,
                                     int64_t pl_, int64_t pr_,
                                     int64_t pt_, int64_t pb_) {
    TORCH_CHECK(x.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(x.dim() == 4, "input must be 4D (NCHW)");

    auto xc = x.contiguous();
    const int N = (int)xc.size(0);
    const int C = (int)xc.size(1);
    const int H = (int)xc.size(2);
    const int W = (int)xc.size(3);
    const int pl = (int)pl_, pr = (int)pr_, pt = (int)pt_, pb = (int)pb_;

    const long long NC = (long long)N * (long long)C;
    const long long OH = (long long)H + pt + pb;
    const long long OW = (long long)W + pl + pr;
    const long long R  = NC * OH;
    const auto opts = xc.options();

    if (R <= 0 || OH <= 0 || OW <= 0 || H <= 0 || W <= 0)
        return torch::empty({0}, opts);

    // Structural upper bound of triu's kept elements (bound on the >0 count).
    const long long hmax = std::min(OH, OW);
    const long long per_img = hmax * OW - hmax * (hmax - 1) / 2;
    const long long bound = NC * per_img;
    if (bound <= 0) return torch::empty({0}, opts);

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    auto props = at::cuda::getCurrentDeviceProperties();
    const long long max_smem = (long long)props->sharedMemPerBlockOptin;

    int K = 8;
    while (K > 1 && (long long)K * OW * 4 > max_smem) K >>= 1;
    const long long smem_bytes = (long long)K * OW * 4;

    if (smem_bytes <= max_smem) {
        // ---------------- single fused pass ----------------
        const long long Bl = (R + K - 1) / K;
        const int B = (int)Bl;
        const int Bp = (B + 3) & ~3;

        torch::Tensor out = torch::empty({bound}, opts);
        auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(xc.device());

        static torch::Tensor flags_buf;
        const long long need = 3 * (long long)Bp;
        if (!flags_buf.defined() || flags_buf.numel() < need ||
            !(flags_buf.device() == xc.device())) {
            flags_buf = torch::empty({need}, iopts);
        }
        int *pp = flags_buf.data_ptr<int>();
        int *ip = pp + Bp;
        int *sp = ip + Bp;

        cudaMemsetAsync(pp, 0, 3 * (size_t)Bp * sizeof(int), stream);

        const float *xp = xc.data_ptr<float>();
        float *op = out.data_ptr<float>();

        #define RS_LAUNCH(KK) do { \
            if (smem_bytes > 48 * 1024) \
                cudaFuncSetAttribute(rs_kernel<KK>, \
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, \
                                     (int)smem_bytes); \
            rs_kernel<KK><<<B, KK * 32, (size_t)smem_bytes, stream>>>( \
                xp, op, pp, ip, sp, R, OH, (int)OW, H, W, pl, pt); \
        } while (0)
        switch (K) {
            case 8:  RS_LAUNCH(8); break;
            case 4:  RS_LAUNCH(4); break;
            case 2:  RS_LAUNCH(2); break;
            default: RS_LAUNCH(1); break;
        }
        #undef RS_LAUNCH

        cudaError_t e = cudaGetLastError();
        TORCH_CHECK(e == cudaSuccess, "kernel launch failed: ", cudaGetErrorString(e));

        // masked_select's data-dependent size: one minimal 4-byte transfer.
        int stack_total = 0;
        int *hp = pinned_count_slot();
        void *dst = hp ? (void *)hp : (void *)&stack_total;
        cudaMemcpyAsync(dst, ip + (B - 1), sizeof(int),
                        cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);
        const int ht = hp ? *hp : stack_total;
        TORCH_CHECK(ht >= 0 && (long long)ht <= bound, "internal count error");
        return out.narrow(0, 0, (long long)ht);
    }

    // ---------------- two-pass fallback (very wide outputs) ----------------
    auto segsum = [&](long long r0, long long r1) -> long long {
        long long s = 0;
        while (r0 < r1) {
            const long long plane = r0 / OH;
            const long long end   = std::min(r1, (plane + 1) * OH);
            const long long h0 = r0 - plane * OH;
            const long long h1 = end - plane * OH - 1;
            const long long a  = std::min(h1, OW - 1);
            if (a >= h0) {
                const long long n = a - h0 + 1;
                s += n * OW - (a * (a + 1) - h0 * (h0 - 1)) / 2;
            }
            r0 = end;
        }
        return s;
    };

    const int B = (int)std::min<long long>(R, (long long)MAXB);
    long long maxcap = 0;
    for (int b = 0; b < B; ++b) {
        const long long r0 = (long long)b * R / B;
        const long long r1 = (long long)(b + 1) * R / B;
        maxcap = std::max(maxcap, segsum(r0, r1));
    }
    const int Cstr = (int)maxcap;
    if (Cstr <= 0) return torch::empty({0}, opts);

    auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(xc.device());
    torch::Tensor counts  = torch::empty({(long long)B}, iopts);
    torch::Tensor total   = torch::zeros({1}, iopts);
    torch::Tensor scratch = torch::empty({(long long)B * (long long)Cstr}, opts);

    compact_kernel<<<B, NT2, 0, stream>>>(
        xc.data_ptr<float>(), scratch.data_ptr<float>(),
        counts.data_ptr<int>(), total.data_ptr<int>(),
        R, B, (int)OH, (int)OW, Cstr, H, W, pl, pt);

    int stack_total = 0;
    int *hp = pinned_count_slot();
    void *dst = hp ? (void *)hp : (void *)&stack_total;
    cudaMemcpyAsync(dst, total.data_ptr<int>(), sizeof(int),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    const int ht = hp ? *hp : stack_total;
    TORCH_CHECK(ht >= 0 && (long long)ht <= bound, "internal count error");

    torch::Tensor out = torch::empty({(long long)ht}, opts);
    if (ht > 0) {
        scatter_kernel<<<B, NT2, 0, stream>>>(
            scratch.data_ptr<float>(), counts.data_ptr<int>(),
            out.data_ptr<float>(), B, Cstr);
        cudaError_t e = cudaGetLastError();
        TORCH_CHECK(e == cudaSuccess, "scatter launch failed: ", cudaGetErrorString(e));
    }
    return out;
}
"""

_ext = load_inline(
    name="fused_reflect_triu_sel_v6_ext",
    cpp_sources=_CPP_SRC,
    cuda_sources=_CUDA_SRC,
    functions=["fused_reflect_triu_sel"],
    extra_cflags=["-O3"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


class ModelNew(nn.Module):
    def __init__(self, padding_left, padding_right, padding_top, padding_bottom):
        super().__init__()
        self.padding = (int(padding_left), int(padding_right),
                        int(padding_top), int(padding_bottom))

    def forward(self, x):
        if x.is_cuda and x.dtype == torch.float32 and x.dim() == 4:
            return _ext.fused_reflect_triu_sel(x, *self.padding)
        y = nn.functional.pad(x, self.padding, mode="reflect")
        y = torch.triu(y)
        return torch.masked_select(y, y > 0)


batch_size = 16
height = 1024
width = 1024
channels = 3
padding_left = 1
padding_right = 2
padding_top = 1
padding_bottom = 2


def get_inputs():
    return [torch.randn(batch_size, channels, height, width)]


def get_init_inputs():
    return [padding_left, padding_right, padding_top, padding_bottom]
