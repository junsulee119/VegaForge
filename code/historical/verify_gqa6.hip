// SPDX-License-Identifier: Apache-2.0
// T2 verify: one workgroup covers the six query heads that use the same KV head.
// The ABI and per-query causal length come from the pinned 002 source.
#include "verify_parent.h"

__global__ void vf_verify_f16_combine(Args);

static __device__ __forceinline__ float dot_pack(float sum, uint4 query, uint4 key) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(sum) : "v"(query.x), "v"(key.x));
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(sum) : "v"(query.y), "v"(key.y));
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(sum) : "v"(query.z), "v"(key.z));
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(sum) : "v"(query.w), "v"(key.w));
    return sum;
}

extern "C" __global__ __launch_bounds__(256)
void vf_verify_gqa6_f16(Args a, const int32_t* query_starts) {
    constexpr int heads = 6;
    constexpr int tile = 128;
    const int t = threadIdx.x;
    const int kv_head = blockIdx.x;
    const int first_head = heads * kv_head;
    const int split = blockIdx.y;
    const int row = blockIdx.z;
    const int len = vf_verify_visible_length(row, a.batches, query_starts[0], query_starts[1], a.lens[0]);
    const int span = ((len + a.splits - 1) / a.splits + 31) / 32 * 32;
    const int lo = split * span;
    const int hi = min(len, lo + span);

    __shared__ float logits[heads][tile], prob[heads][tile];
    __shared__ float wave_max[heads][4], wave_sum[heads][4];
    __shared__ float reduction[8][264];
    uint4 query[heads][4];
    float acc[heads][8] = {};
    float maximum[heads];
    float denom[heads] = {};

    #pragma unroll
    for (int h = 0; h < heads; ++h) {
        maximum[h] = -FLT_MAX;
        const half* q = a.q + row * a.qs0 + (first_head + h) * a.qs1;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            query[h][j] = *reinterpret_cast<const uint4*>(q + j * 64 + (t & 7) * 8);
    }
    for (int start = lo; start < hi; start += tile) {
        for (int r = t / 8; r < tile; r += 32) {
            const int pos = start + r;
            float dot[heads] = {};
            if (pos < hi) {
                const int page = a.bt[pos / a.block];
                const half* k = a.k + page * a.ks0 + (pos % a.block) * a.ks1 + kv_head * a.ks2;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 key_pack = *reinterpret_cast<const uint4*>(k + j * 64 + (t & 7) * 8);
                    #pragma unroll
                    for (int h = 0; h < heads; ++h)
                        dot[h] = dot_pack(dot[h], query[h][j], key_pack);
                }
                #pragma unroll
                for (int delta = 4; delta; delta >>= 1) {
                    #pragma unroll
                    for (int h = 0; h < heads; ++h)
                        dot[h] += __shfl_xor(dot[h], delta, 8);
                }
            }
            if ((t & 7) == 0) {
                #pragma unroll
                for (int h = 0; h < heads; ++h)
                    logits[h][r] = pos < hi ? dot[h] * a.scale : -FLT_MAX;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < heads; ++h) {
            float local = t < tile ? logits[h][t] : -FLT_MAX;
            #pragma unroll
            for (int d = 32; d; d >>= 1) local = fmaxf(local, __shfl_xor(local, d, 64));
            if ((t & 63) == 0) wave_max[h][t / 64] = local;
        }
        __syncthreads();
        float rescale[heads];
        #pragma unroll
        for (int h = 0; h < heads; ++h) {
            const float next = fmaxf(maximum[h],
                fmaxf(fmaxf(wave_max[h][0], wave_max[h][1]), fmaxf(wave_max[h][2], wave_max[h][3])));
            rescale[h] = __expf(maximum[h] - next);
            maximum[h] = next;
            float p = t < tile && start + t < hi ? __expf(logits[h][t] - next) : 0.f;
            if (t < tile) prob[h][t] = p;
            #pragma unroll
            for (int d = 32; d; d >>= 1) p += __shfl_xor(p, d, 64);
            if ((t & 63) == 0) wave_sum[h][t / 64] = p;
        }
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < heads; ++h) {
            denom[h] = denom[h] * rescale[h] + ((wave_sum[h][0] + wave_sum[h][1]) +
                                                 (wave_sum[h][2] + wave_sum[h][3]));
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[h][j] *= rescale[h];
        }
        for (int r = t / 32; r < tile && start + r < hi; r += 8) {
            const int pos = start + r;
            const int page = a.bt[pos / a.block];
            const half* v = a.v + page * a.vs0 + (pos % a.block) * a.vs1 + kv_head * a.vs2;
            union alignas(16) { uint4 bits; half values[8]; } pack;
            pack.bits = *reinterpret_cast<const uint4*>(v + (t % 32) * 8);
            #pragma unroll
            for (int h = 0; h < heads; ++h) {
                const float weight = prob[h][r];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[h][j] = fmaf(weight, __half2float(pack.values[j]), acc[h][j]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int h = 0; h < heads; ++h) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) reduction[t / 32][(t % 32) * 8 + j] = acc[h][j];
        __syncthreads();
        float total = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) total += reduction[j][t];
        const int row_split = (row * a.hq + first_head + h) * a.splits + split;
        a.part[row_split * 256 + t] = total;
        if (t == 0) {
            a.meta[row_split * 2] = maximum[h];
            a.meta[row_split * 2 + 1] = denom[h];
        }
        // All four waves must finish reading this head before the next one overwrites the plane.
        if (h + 1 < heads) __syncthreads();
    }
}

extern "C" int vf_verify_gqa6_launch(const Args* args, const int32_t* query_starts, void* stream) {
    if (!args || !query_starts || args->batches < 2 || args->batches > 4 ||
        args->hq != 24 || args->hkv != 4 || args->splits != 16 || args->block < 1)
        return hipErrorInvalidValue;
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    vf_verify_gqa6_f16<<<dim3(args->hkv, args->splits, args->batches), 256, 0, st>>>(*args, query_starts);
    const hipError_t status = hipGetLastError();
    if (status != hipSuccess) return status;
    vf_verify_f16_combine<<<args->batches * args->hq, 256, 0, st>>>(*args);
    return hipGetLastError();
}
