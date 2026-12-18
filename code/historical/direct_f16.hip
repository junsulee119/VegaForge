// SPDX-License-Identifier: Apache-2.0
// Independent paged adaptation of the direct-F16/split-K attention data-flow
// examined in llama.cpp fattn-vec.cuh. No GGUF/model conversion is performed.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cfloat>
#include <cmath>

struct Args {
    const half *q, *k, *v;
    const int32_t *bt, *lens;
    float *part, *meta, *out;
    int64_t qs0, qs1, ks0, ks1, ks2, vs0, vs1, vs2, bts;
    int batches, hq, hkv, block, splits;
    float scale;
};

// One block handles one query head and one contiguous split. Eight lanes
// cooperate on each K dot product, then coalesced V reads reuse shared scores.
// F32 accumulation and softmax; inputs and the existing cache remain F16.
template<int TILE>
__global__ __launch_bounds__(256) void vf_direct_f16(Args a) {
    const int h = blockIdx.x;
    const int b = blockIdx.z;
    const int s = blockIdx.y;
    const int t = threadIdx.x;
    const int kh = h / (a.hq / a.hkv);
    const int len = a.lens[b];
    const int span = ((len + a.splits - 1) / a.splits + 31) / 32 * 32;
    const int lo = s * span;
    const int hi = min(len, lo + span);
    __shared__ float logits[TILE], prob[TILE], work[4], rescale;
    __shared__ float reduction[8][264];
    float acc[8] = {};
    float m = -FLT_MAX;
    float l = 0.f;
    const half *q = a.q + b * a.qs0 + h * a.qs1;
    uint4 qreg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        qreg[j] = *reinterpret_cast<const uint4 *>(q + j * 64 + (t & 7) * 8);

    for (int start = lo; start < hi; start += TILE) {
        // No address is formed from a padded/out-of-range block-table entry.
        for (int r = t / 8; r < TILE; r += 32) {
            const int pos = start + r;
            float dot = 0.f;
            if (pos < hi) {
                const int page = a.bt[b * a.bts + pos / a.block];
                const half *k = a.k + page * a.ks0 + (pos % a.block) * a.ks1 + kh * a.ks2;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 packed = *reinterpret_cast<const uint4 *>(k + j * 64 + (t & 7) * 8);
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(dot) : "v"(qreg[j].x), "v"(packed.x));
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(dot) : "v"(qreg[j].y), "v"(packed.y));
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(dot) : "v"(qreg[j].z), "v"(packed.z));
                    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(dot) : "v"(qreg[j].w), "v"(packed.w));
                }
                #pragma unroll
                for (int d = 4; d; d >>= 1) dot += __shfl_xor(dot, d, 8);
            }
            if ((t & 7) == 0) logits[r] = pos < hi ? dot * a.scale : -FLT_MAX;
        }
        __syncthreads();
        float local = t < TILE ? logits[t] : -FLT_MAX;
        #pragma unroll
        for (int d = 32; d; d >>= 1) local = fmaxf(local, __shfl_xor(local, d, 64));
        if ((t & 63) == 0) work[t / 64] = local;
        __syncthreads();
        const float next = fmaxf(m, fmaxf(fmaxf(work[0], work[1]), fmaxf(work[2], work[3])));
        const float old = __expf(m - next);
        if (t == 0) rescale = old;
        float p = t < TILE && start + t < hi ? __expf(logits[t] - next) : 0.f;
        if (t < TILE) prob[t] = p;
        #pragma unroll
        for (int d = 32; d; d >>= 1) p += __shfl_xor(p, d, 64);
        if ((t & 63) == 0) work[t / 64] = p;
        __syncthreads();
        l = l * old + ((work[0] + work[1]) + (work[2] + work[3]));
        m = next;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] *= rescale;
        for (int r = t / 32; r < TILE && start + r < hi; r += 8) {
            const int pos = start + r;
            const int page = a.bt[b * a.bts + pos / a.block];
            const half *v = a.v + page * a.vs0 + (pos % a.block) * a.vs1 + kh * a.vs2;
            union alignas(16) Pack { uint4 bits; half values[8]; } pack;
            pack.bits = *reinterpret_cast<const uint4 *>(v + (t % 32) * 8);
            const float weight = prob[r];
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                acc[j] = fmaf(weight, __half2float(pack.values[j]), acc[j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) reduction[t / 32][(t % 32) * 8 + j] = acc[j];
    __syncthreads();
    float total = 0.f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) total += reduction[j][t];
    const int row = b * a.hq + h;
    a.part[(row * a.splits + s) * 256 + t] = total;
    if (t == 0) {
        a.meta[(row * a.splits + s) * 2] = m;
        a.meta[(row * a.splits + s) * 2 + 1] = l;
    }
}

__global__ __launch_bounds__(256) void vf_f16_combine(Args a) {
    const int row = blockIdx.x;
    const int t = threadIdx.x;
    float m = -FLT_MAX;
    for (int s = 0; s < a.splits; ++s) m = fmaxf(m, a.meta[(row * a.splits + s) * 2]);
    float n = 0.f, d = 0.f;
    for (int s = 0; s < a.splits; ++s) {
        const float l = a.meta[(row * a.splits + s) * 2 + 1];
        const float w = l > 0.f ? __expf(a.meta[(row * a.splits + s) * 2] - m) : 0.f;
        n = fmaf(w, a.part[(row * a.splits + s) * 256 + t], n);
        d = fmaf(w, l, d);
    }
    a.out[row * 256 + t] = d > 0.f ? n / d : 0.f;
}

extern "C" int vf_f16_launch(const Args *args, void *stream) {
    Args a = *args;
    hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    vf_direct_f16<128><<<dim3(a.hq, a.splits, a.batches), 256, 0, st>>>(a);
    hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    vf_f16_combine<<<a.batches * a.hq, 256, 0, st>>>(a);
    return hipGetLastError();
}
