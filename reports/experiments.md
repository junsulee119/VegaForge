# Experiment ledger

[Home](../README.md) · [58 records as CSV](../data/experiments.csv)

Read each entry against its own control. TG is generation speed in tokens/s, PP is prompt processing. A pair such as 33/128 means actual input/output tokens. Early native engine measurements have different timing boundaries. A 32K allocation does not imply a 32K prompt. “Kept” describes a decision at that stage. It does not imply final use.

[Early work and numerical checks](methods.md) · [C4](c4.md) · [P2](p2.md) · [Lookup](lookup.md) · [Campaigns](campaigns.md)

## 2026-09-18 · Hardware, HipFire and initial profiling

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20260918-001 | Hardware | Selected | V420 at a 300 W cap led eight paired cases vs V420 178 W (geometric mean PP +4.59%, TG +14.77%) and ProVII 300 W (+4.53%, +4.95%). One run per condition. |
| EXP-20260918-002 | HipFire | Bring-up | MQ6V2 dispatch had rejected wave64. After gating specifically for gfx906, CPU vs GPU GEMV absolute error was about 3e-7 or less at K=256, 768 and 2,048. Short inference ran. |
| EXP-20260918-003 | HipFire | Kept | Two rows per wave64 raised median TG from 10.6 to 13.3 over three runs per build. |
| EXP-20260918-004 | HipFire | Kept | Q8 output head moved TG from 13.3 to 14.8. The MQ6V2 header change reached 16.1. |
| EXP-20260918-005 | HipFire | Kept | Aligned 32-bit payload reads moved TG from 16.1 to 18.1. |
| EXP-20260918-006 | HipFire | Kept | Split RMSNorm and MQ6 R2 moved TG from 18.1 to 18.8. The llama.cpp comparator reached 19.830. |
| EXP-20260918-007 | HipFire | Kept | Q8 attention preserved arithmetic order. TG at 128 output tokens went 18.9 → 19.1 and at 1,024 went 17.6 → 18.8. |
| EXP-20260918-008 | HipFire | Kept | Wave splitting preserved the MQ6 FP32 sum order. TG went 19.1 → 20.5 at 128 output and 18.9 → 20.3 at 1,024. |
| EXP-20260918-009 | HipFire | Kept | Specialized three large projections. TG went 20.5 → 21.2 at 128 output and 20.3 → 21.0 at 1,024. |
| EXP-20260918-010 | HipFire | Kept | Q8 head prefetch reached 21.8 and 21.6 at 128 and 1,024 output, up 2.83% and 2.86% respectively. Preliminary perf8 build. |
| EXP-20260918-011 | HipFire | Dropped | MQ6 packed weight and activation staging did not justify replacing perf8. |
| EXP-20260918-012 | llama.cpp | Profile | Q6_K and Q5_K GEMV led the decode work. With 33 input tokens TG was 19.756 at 128 output and 20.050 at 1,024. A single 8,182-input run gave 18.502 at 128 output. |

## 2026-09-19 · llama.cpp and transfers between engines

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20260919-001 | llama.cpp | Kept | Four rows per workgroup for Q5_K/Q6_K improved TG from 19.621 to 20.391 at 33/128 and 20.053 to 20.747 at 33/1,024. |
| EXP-20260919-002 | llama.cpp | Dropped | Five follow-ups failed to beat R4 consistently. H16 on the Q8 head gained 0.01% at 1,024 output. R8/R16 slowed down. |
| EXP-20260919-003 | llama.cpp | Kept | Recreating the graph gained 3.02% at 33/128, 1.63% at 33/1,024 and 5.85% at 8,182/128 vs R4. |
| EXP-20260919-004 | llama.cpp | Kept | Fused Q6 gate input reuse with pair packing won the five-way screen. At 33/128 TG went 21.0142 → 21.3307 over five runs per arm. |
| EXP-20260919-005 | llama.cpp | Kept | Integer Q6 unpack improved all 13 pairs vs the preceding build. Gains were 2.23%, 2.08% and 1.94% across the three input/output pairs. |
| EXP-20260919-006 | Engines | Profile | 2,048/128 AR with graphs averaged 22.50 for llama.cpp and 32.64 for vLLM. FFN, attention input projection and GDN explained much of the difference. Weight formats differed. |
| EXP-20260919-007 | llama.cpp | Mixed | Indexing persistent GDN state removed 48 gathers per step. Median TG 22.4959 → 22.6886. Noise overlapped the change. |
| EXP-20260919-008 | llama.cpp | Mixed | Adding beta sigmoid fusion removed 48 calls per step. Combined median 22.7816. Tested logits were bit-identical. Shared report with 007. |
| EXP-20260919-009 | llama.cpp | Hold | Dequantization plus FP16 BLAS reduced PP time 13.1771 → 10.4321 s. Arithmetic changed. Shared report with 007. |
| EXP-20260919-010 | vLLM | Kept | Direct paged F16 single-token attention raised AR TG 32.630 → 33.870 at 2,048/128. Split-16 attention alone at length 8,192 took 452.9 → 227.8 µs. |

## 2026-09-20 · Model formats, DFlash2 and numerical drift

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20260920-001 | llama.cpp | Baseline | At 2,048 input the Q4_K_M artifact reached 25.49 vs 22.45 for UD-Q6_K. PP took 9.05 vs 13.16 s. Model format changed on the same opt5 engine. |
| EXP-20260920-002 | Engines | Setup only | Prepared native AR-MTP CLI comparisons. Separate MTP artifact generation was cancelled. No benchmark attributed to this ID. |
| EXP-20260920-003 | vLLM | Setup only | CPU-side validation for 1/2/4 intra-op threads. GPU timing was left open. |
| EXP-20260920-004 | vLLM | Mixed | DFlash2 draft FP16 overflow led to an FP32 residual fix. A short code case reached 92.857% acceptance. After correcting truncated input, a 1,666-token request measured 32.3551 → 48.3236 with a difference at output 80. |
| EXP-20260920-005 | vLLM | Hold | FP32 partial buffer and ordered split-K reduction reduced 50 distinct repeat results to one. TG fell about 6% AR and 1.5–3.3% MTP. End-to-end drift remained. |
| EXP-20260920-006 | vLLM | Diagnosis | Differences at tokens 143 and 385 tracked target rank changes and ties. Single-row vs multi-row accumulation and the GDN gate remained suspects. |
| EXP-20260920-007 | vLLM | Hold | Aligned generic 4-bit dot accumulation with M1 and replaced GDN gate atomics with a fixed FP32 sum. Operator checks passed. Generation still diverged. |
| EXP-20260920-008 | vLLM | Limited pass | Consistency candidate C04 matched all repeated 512- and 256-token ON/OFF comparisons. The longer follow-up failed. |
| EXP-20260920-009 | vLLM | Failed | Of two 8,192-output cases, one diverged at token 6,814 in both repetitions and one matched. Eight requests produced 65,536 measured tokens. |
| EXP-20260920-010 | vLLM | Limited pass | Unified the first GDN FP16 output projection across row counts. Both 8,192-token cases matched twice, at about 0.68% TG cost. Separate validation build. |

## 2026-09-27 · ROCm, engine choice and C4

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20260927-001 | ROCm | Mixed | Ten configurations and 30 requests. A newer SDK rebuild for llama.cpp improved PP about 25% but reduced TG 6–8%. The vLLM environment gained about 0.4% TG. |
| EXP-20260927-002 | ROCm | Attribution | Object swaps implicated Q6/Q5 GEMM and Q6 fused GEMV. Pairing a 7.15 MMVQ object with the 10.2 build recovered decode speed while retaining the PP gain. Profiler changes distorted vLLM traces. |
| EXP-20260927-003 | Engines | Profile | 25 configurations, 41 requests. AR was sensitive to weight traffic. Large vLLM prefill gate/up approached measured FP16 throughput. llama.cpp MMQ showed mixed constraints. |
| EXP-20260927-004 | Engines | Missed goal | Best tested UD-Q6 llama.cpp TG was 34.480 vs 53.636 for vLLM W4A16 MTP3. Draft length and verification tiling did not close the gap. This is workload specific. |
| EXP-20260927-005 | vLLM | Profile | At 2K, AWQ took 53.6% of repeated GPU time, FP16 head 22.1% and attention 6.2%. Fused draft went 53.623 → 53.558. M=4 became the next target. |
| EXP-20260927-006 | vLLM | Kept | M=4 C4 prefetch went 53.925 → 56.937 at 2,048/256. Six requests per main arm. Relinked OFF reached 53.566. See the separate C4 report. |

## 2026-09-28 · 128K capacity

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20260928-001 | vLLM | Capacity | CUSTOM with max sequences four hit OOM. One sequence completed 130,816 + 256 with three needles, forced length, TTFT 942.513 s and TG 16.165. Triton attention timed out after 2,400 s. |

## 2026-10-11 · Resource map

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20261011-001 | vLLM | Profile | AR at 2K reached 34.0534 median over three. Large decode projections favored memory work. Prefill gate/up approached the measured compute ceiling. |

## 2026-10-12 · Reprofiling

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20261012-001 | vLLM | Mixed | AR at 2K/16K/64K reached 33.9747/29.1617/19.4089. Switching from legacy FP16 storage and direct decode to Q8 keys changed MTP TG 44.39 → 42.56 at 16K and 35.53 → 35.69 at 32K. One each. |

## 2026-10-26 · Instrumentation

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20261026-001 | Harness | Integration | Prometheus counters and a 250 ms CPU and RSS sampler were integrated. One of six initial slots ran in October. The campaign completed the remaining slots in November. |

## 2026-11-19 · P2 · AR

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20261119-001 | AR | Hold | FFN down prefetch reduced time 0.040%, below the untouched comparison path's 0.079% movement. |
| EXP-20261119-002 | AR | Kept together | Sharing KV between two query heads plus 006 reduced attention and combine 23.1859 → 21.6950 ms/token at 64K. |
| EXP-20261119-003 | AR | Dropped | Smaller output projection workgroup took 38.351 → 38.857 µs. All nine pairs slower. |
| EXP-20261119-004 | AR | Dropped | Larger GDN input K tile took 68.314 → 75.756 µs. All nine pairs slower. |
| EXP-20261119-005 | AR | Kept | Gate/up prefetch improved nine pairs and reduced the 64K trace from 9.1885 to 9.1002 ms/token. |
| EXP-20261119-006 | AR | Kept together | 32 splits with 002 gained 8.06% locally at 64K but lost 13.57% at 2K. |

## 2026-11-20 · P2 · MTP

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20261120-001 | MTP | Conditional | C01 unmeasured. C02 reduced the 64K draft head from 3.063 to 1.688 ms but hit OOM at 128K. C03 indexed sharing cost 7.18% locally. C04 prefix sharing measured 62.71 → 63.22 vs indexed in the 2K follow-up. |
| EXP-20261120-002 | MTP | Kept together | Direct paged FP16 verify alone slowed 4.452 → 5.293 ms at 64K, width four. Kept with 003. |
| EXP-20261120-003 | MTP | Kept together | Six query heads sharing one KV head reduced combined verify time 4.353 → 3.392 ms/call vs the original 64K path. |
| EXP-20261120-004 | MTP | Kept | Six-head draft sharing matched 12 fixed cases and reduced time from 1.444 to 1.334 ms/call at 64K. |
| EXP-20261120-005 | MTP | Dropped | K tile 128 increased verify output projection times by 33.47% and 33.35%. Kept 256. |
| EXP-20261120-006 | MTP | Kept | Fused GDN normalization and SiLU gating took 3.470 → 2.014 µs on eight rows. All 147,456 FP16 values matched. |

## 2026-12-07 · P3 · Lookup

| ID | Area | Decision | Observation |
| --- | --- | --- | --- |
| EXP-20261207-001 | Lookup | Replay | P, current prompt. 62 hits in 3,135 eligible positions, 42 steps saved in isolation. |
| EXP-20261207-002 | Lookup | Replay | R, reasoning to final answer. 227 hits in 464 eligible positions, 186 steps saved. Public code accounted for 137. |
| EXP-20261207-003 | Lookup | Replay | O, earlier output within the answer. 40 hits in 3,097 positions, 35 steps saved on variants of one repetitive task. |
| EXP-20261207-004 | Lookup | Replay | T, previous assistant turns. No hits in 135 positions across four answers on a single task. Too little coverage to rule it out. |
