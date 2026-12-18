#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>

// One gfx906 wave handles one (token, value_head) row with 128 features.
extern "C" __global__ __launch_bounds__(64) void vf_p27_gdn_norm_gate(
    const half* __restrict__ x, const half* __restrict__ weight,
    const half* __restrict__ gate, half* __restrict__ out) {
    const unsigned row = blockIdx.x;
    const unsigned lane = threadIdx.x;
    const unsigned packed = row * 128 + lane;
    const unsigned gate_index = (row / 48) * 16384 + (row % 48) * 128 + lane;
    const float a = __half2float(x[packed]);
    const float b = __half2float(x[packed + 64]);
    float squares = a * a + b * b;
#pragma unroll
    for (int stride = 32; stride; stride >>= 1)
        squares += __shfl_xor(squares, stride, 64);
    const float inverse = rsqrtf(squares * (1.0f / 128.0f) + 1.0e-6f);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int offset = i * 64;
        const float z = __half2float(gate[gate_index + offset]);
        const float silu = z / (1.0f + expf(-z));
        const float normalized = (i == 0 ? a : b) * inverse;
        const float weighted = normalized * __half2float(weight[lane + offset]);
        out[packed + offset] = __float2half_rn(weighted * silu);
    }
}

extern "C" int vf_p27_launch(const half* x, const half* weight, const half* gate,
                             half* out, hipStream_t stream) {
    if (!x || !weight || !gate || !out) return hipErrorInvalidValue;
    vf_p27_gdn_norm_gate<<<dim3(192), dim3(64), 0, stream>>>(x, weight, gate, out);
    return hipGetLastError();
}
