[VegaForge](../README.md)  /  07 of 07  /  Quality and limits

# How much can these measurements establish?

The project demonstrated that one MI50 could complete a 128K request and measured how long different parts of decoding took. Output quality requires a separate comparison. The evidence is strongest for the original baseline and much thinner for the faster profiles.

## Separate three kinds of agreement

| Question | Observation | Limit |
|---|---|---|
| Did the local computation match? | The four-row prefetch kernel matched all 15 tested partial sums against a control clone. | Final bits differed on all 15 cases. Repeating the original produced differences too. |
| Did the model assign similar probabilities to the same history? | Across 992 positions in 32 documents, mean KL divergence was 0.0000155449 nats/token. One top choice changed. | This compares AR with MTP3 on the original baseline. Both were conditioned on the same token history. |
| Did independently generated responses meet the scoring rules? | On 91 unique short tasks, the baseline matched 68, missed 16 and reached the output limit on seven. | Only two tasks had directly corresponding responses for the unified build. |

Those two tasks were chat and a Korean summary. Chat met the scoring rule on both builds. The summary reached 256 tokens on both and remained unscored. The original baseline had perplexity 264.2446 in AR and 263.9775 in MTP3 on the fixed histories. No equivalent distribution sweep was completed for the selected profiles.

## Why token differences stay in the tables

A September investigation found that near-tied target scores could reorder even in repeated greedy runs. Ordered split-K reduction made a test GEMM repeatable, but later stages could still drift. A candidate that passed short comparisons diverged twice at output 6,814 in a longer test. Aligning the first GDN output projection restored agreement on the two tested 8,192-token prompts in a separate validation build.

In the final timing data the unified build matched all nine short outputs from the length-specific build and eight of nine from the original. The remaining output also occurred in another original repeat. Both 8K runs differed from the other two configurations at token 236. At 128K, the original and unified outputs matched. The length-specific output first differed at token 98.

[Output differences by repeat](../data/p5/first-differences.csv) · [Short-task data](../data/quality/b1.csv) · [Quality and numerical history](../reports/methods.md)

## What remains open

- The long-context quality campaign stopped early. A thermal guard interrupted one 64K session and the remaining long tests were cancelled. Capacity and latency do not establish retrieval quality at all lengths.
- Long prompts from 32K onward have one observation per configuration. To estimate repeatability, alternate fresh starts across several inputs and record acceptance, output variation and memory use alongside latency.
- All reported engine results used historical builds. The [source-level prefetch probe](../code/README.md) has patch-application and host checks only. A GPU port still needs compilation, routing counters, numerical checks and fresh comparisons.
- Prefill dominated total time on the 128K input. Reducing TTFT would address most of the measured latency for that exact request. The project closed before testing that direction.

The research reference at close was the length-specific configuration with Lookup disabled. All results remain tied to the tested software, model format and single-request workload.

---

[← Final configurations](06-integration.md)  ·  [Data and verification →](../data/README.md)
