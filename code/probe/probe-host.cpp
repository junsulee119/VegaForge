// Standalone C++17 model of the proposed shape guard and weight offsets.
// Use assertions. This does not emulate HIP, atomics or numerical behavior.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

#ifdef NDEBUG
#error Assertions must be enabled
#endif

constexpr int BLOCK_KN_SIZE = 256;

// Same shape condition as m4-prefetch-probe.patch, assuming the flag is on.
bool route(bool gfx906, bool whole_m4, int m_count, int size_m, int bit,
           bool use_v2_format, int size_n, int size_k, int groups) {
    return gfx906 && whole_m4 && m_count == 4 && size_m == 4 && bit == 4 &&
           use_v2_format && size_n > 0 && size_n % (4 * BLOCK_KN_SIZE) == 0 &&
           size_k > 0 && size_k % BLOCK_KN_SIZE == 0 && groups == size_k / 32;
}

using Vec = std::array<uint32_t, 4>;

Vec load(const uint32_t* p) {
    Vec v;
    std::memcpy(v.data(), p, sizeof(v));
    return v;
}

template <int m_count, bool prefetch_m4>
void check_reads(const uint32_t* b_ptr, int size_n, unsigned column) {
    static_assert(!prefetch_m4 || m_count == 4);
    Vec ahead[4];
    if constexpr (prefetch_m4) {
        for (int j = 0; j < 4; ++j)
            ahead[j] = load(b_ptr + j * size_n);
    }
    for (int j = 0; j < 4; ++j) {
        Vec value = prefetch_m4 ? ahead[j] : load(b_ptr);
        for (int word = 0; word < 4; ++word)
            assert(value[word] == column + j * size_n + word);
        b_ptr += size_n;
    }
}

int main() {
    constexpr int shapes[][2] = {{5120, 34816}, {17408, 5120}, {5120, 16384},
                                 {6144, 5120}, {5120, 14336}};
    int cases = 0, hits = 0, vectors = 0;
    // One more row so the pointer increment after the last read stays in bounds.
    alignas(16) static uint32_t data[5 * 34816];
    for (unsigned i = 0; i < 5 * 34816; ++i) data[i] = i;
    for (auto& shape : shapes) {
        const int k = shape[0], n = shape[1];
        for (int m = 1; m <= 32; ++m) {
            const int tail = m % 8;
            for (int arch = 0; arch < 2; ++arch)
            for (int v = 0; v < 2; ++v)
            for (int bits = 2; bits <= 8; ++bits)
            for (int kind = 0; kind < 4; ++kind) {
                const int test_k = k + (kind == 2 ? 32 : 0);
                const int test_n = n + (kind == 1 ? 256 : 0);
                const int groups = test_k / (kind == 3 ? 128 : 32);
                const bool routed = tail && route(arch, m == 4, tail, tail, bits,
                                                  v, test_n, test_k, groups);
                assert(routed == (arch && v && m == 4 && bits == 4 && kind == 0));
                ++cases;
                hits += routed;
            }
        }
        for (int off = 0; off < n; off += 4) {
            check_reads<4, true>(data + off, n, off);
            check_reads<4, false>(data + off, n, off);
            check_reads<1, false>(data + off, n, off);
            vectors += 12;
        }
    }
    std::printf("host gate cases=%d eligible=%d vector checks=%d\n",
                cases, hits, vectors);
}
