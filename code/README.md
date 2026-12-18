# Code map

[Archive home](../README.md) · [M=4 experiment](../reports/c4.md) · [P2 measurements](../reports/p2.md)

## Historical GPU work

These files preserve selected kernels and changes from the tests. Engine bindings, build trees, model data and service launchers are outside this archive.

| File | Scope |
|---|---|
| [c4.patch](historical/c4.patch) | Changes to the September hipified `q_gemm` implementation. The private absolute-include rewrite was removed. This preserves the benchmark entry point, five variants and historical dispatch. |
| [direct_f16.hip](historical/direct_f16.hip) | EXP-20260919-010. Single-token paged attention with direct FP16 KV reads. |
| [kernel.patch](historical/kernel.patch) | EXP-20261120-002. Adds causal lengths for a multi-row verification input and changes the launch and combine functions in the preceding source. |
| [verify_parent.h](historical/verify_parent.h) and [verify_gqa6.hip](historical/verify_gqa6.hip) | EXP-20261120-003. Reconstructed shared declarations from the 002 preamble and the six-query-head specialization. The launcher requires the 002 combine kernel, 16 splits, 24 query heads, four KV heads and widths 2–4. |
| [norm_gate.hip](historical/norm_gate.hip) | EXP-20261120-006. A wave64 handles one 128-element normalization and gate row. |

The historical C4 library selected the prefetch variant with `VLLM_GFX906_M4_CANDIDATE=4`. This was a private experiment switch. The patch targets generated HIP with an older signature and is provided for inspection. The paths and build hashes in [the experiment](../reports/c4.md) refer to the original build.

Check the direct-attention source transition from the root of this repository with

```sh
git apply --check --directory=code/historical code/historical/kernel.patch
```

## Later source port · host checks only

[The opt-in probe](probe/m4-prefetch-probe.patch) is a separate implementation of the idea against [KIntegrated/vllm-gfx906-mobydick](https://github.com/KIntegrated/vllm-gfx906-mobydick). It modifies the source before hipification and keeps the M=1 copy synchronized. It applies cleanly to [72293803](https://github.com/KIntegrated/vllm-gfx906-mobydick/commit/72293803f1696858866a1170d7242a92c5e11124) and [fd7fa506](https://github.com/KIntegrated/vllm-gfx906-mobydick/commit/fd7fa5063e002b27c2b289942052aeac21214135).

The flag `VLLM_GFX906_QGEMM_M4_PREFETCH=1` is opt-in and read in the patched process. The intended gate requires gfx906, four rows in the **entire** call, W4 v2, group size 32, K divisible by 256 and N divisible by 1,024. A four-row tail of a larger input is excluded. This gate only matters if the call reaches the relevant Exllama kernel.

The [C++17 host model](probe/probe-host.cpp) checks routing assumptions and vector offsets. Run from the archive root with assertions enabled.

```sh
c++ -std=c++17 -O2 code/probe/probe-host.cpp -o probe-host
./probe-host
```

Expected output

```text
host gate cases=17920 eligible=5 vector checks=227328
```

The host model is independent of the patched translation unit. It cannot test HIP compilation, generated instructions, register pressure, numerical behavior or actual dispatch. No throughput result in this archive was measured on this port. See [credits and scope](../NOTICE.md).
