[VegaForge](../README.md)  /  04 of 07  /  MTP verification

# Why three proposed tokens became expensive at 64K

Multi-token prediction (MTP) uses a draft path to propose tokens and the target model to check them. With three proposed tokens, a full verification step processes four rows at once. The speedup depends on both the number of tokens accepted and the cost of that cycle.

In the October baseline tests, MTP3 reached 56.97 tokens/s at 2K and 24.92 at 64K. Relative to ordinary generation, the advantage shrank from about 1.68× to 1.28×. Breaking the cycle down by operation showed what changed.

![MTP cycle time grew from 56.7 to 129.2 ms while AWQ projections stayed near 29 ms.](../figures/03-mtp-profile.svg)

The trace analysis skips the first two cycles and divides elapsed time and component totals by the remaining cycle count. These are **means over 35, 35 and 34 cycles**. A cycle spans multiple layers and many operator calls. At 64K, the 69.36 ms figure covers verification attention across a cycle. The 4.353 ms control in the later experiment measures one operator call. [Cycle data](../data/profiling/mtp.csv)

## What the four-row path was doing

The baseline gathered cached keys, converted them temporarily to Q8 and fetched data repeatedly for several query heads. The direct FP16 kernel used in ordinary decode served a single position. Verification needed a separate causal limit for each row so earlier queries could not read later keys.

For a four-position verification at 64K, direct reads with a single query head took **5.293 ms** in the local benchmark, up from **4.452 ms**. Removing the conversion left an expensive read pattern in place. The model has 24 query heads and four KV heads. Assigning all six queries that share a KV head to one workgroup reduced measured fetch volume from 2,352 to 1,026 MiB per call in the direct-path microbenchmark.

The combined change reduced verification attention and combine from **4.353 to 3.392 ms/call** in the 64K request trace. The switch away from temporary key quantization also changed arithmetic. [Causal limits](../code/historical/kernel.patch) · [Six-head kernel](../code/historical/verify_gqa6.hip)

## The draft head was already reading quickly

Three passes over the full FP16 vocabulary head took about 8.9 ms per cycle at every length. The head approached the streaming bandwidth measured on this card. Reducing bytes read offered another way forward.

We used character rules to restrict draft proposals to 134,722 of 248,320 rows. The target kept the full vocabulary. At 64K this reduced draft head time from 3.063 to 1.688 ms per call. The separate draft copy left too little memory for a 160 MiB allocation during 128K startup. That made the choice of vocabulary depend on the intended context length.

![Direct FP16 with one head increased time. Sharing across six heads and fusing GDN normalization with gating saved time.](../figures/04-mtp-changes.svg)

We also shared draft KV reads across six heads and fused GDN normalization with the SiLU gate. The 60.57% reduction for the fusion represents just **8.656 → 3.413 microseconds per call**. A smaller verification output tile regressed in all nine pairs and stayed out of the build.

The chart uses median paired time changes for isolated tests and ratios of mean times for traces. For example, −18.91% uses paired rounds. The two rounded times 4.452 and 5.293 alone give a slightly different percentage. [Operator data](../data/profiling/candidates.csv)

## Throughput with the profiler off

![Code gained 9.13% at 2K and 15.93% at 64K. A short conversation lost 6.11%.](../figures/05-decode.svg)

On a 201-token chat, three consecutive Korean tokens were missing from the draft vocabulary. The target still produced the same 42 tokens in every repeat, but the draft path needed 13 rounds instead of 11. Throughput fell from 67.977 to 63.823 tokens/s.

At 128K, the full draft vocabulary was present on both sides. Both accepted 179 of 228 draft tokens in 76 rounds. Time per round fell from 216.31 to 186.92 ms. This comparison isolates the **four kernel changes as a group**. The first different output was at token 98.

[All 13 direct comparisons](../reports/p2.md) · [Long-request timings](../data/p2/long-request.json)

---

[← Autoregressive decoding](03-ar-optimization.md)  ·  [Lookup decoding →](05-lookup-decoding.md)
