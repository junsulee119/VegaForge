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

// The query offsets and KV length are live device buffers, including on replay.
static __host__ __device__ __forceinline__ int vf_verify_visible_length(
        int row, int width, int begin, int end, int seq_len) {
    if (begin < 0 || end > width || row < begin || row >= end || seq_len < end - begin)
        return 0;
    return seq_len - (end - row - 1);
}
