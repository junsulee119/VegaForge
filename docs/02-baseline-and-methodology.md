[VegaForge](../README.md)  /  02 of 07  /  Baseline and measurement

# From a four-row kernel to a 128K baseline

The first change moved four packed weight reads ahead of dequantization in the four-row Exllama path. This gave the compiler more independent loads to schedule. The experiment kept the tile size, split-K decomposition and final FP16 atomic sum. It did not isolate which hardware scheduling effect caused the speedup.

## A second control for the rebuilt library

The 2,048-input, 256-output test ran with graphs, a fixed seed and one active request. Each server start had two warm-ups and three measured requests. The engine had a 32K limit, four allowed sequences and a 4 GiB KV pool. This experiment predates the long-context settings.

| Library | Processes | Timed requests | Median tokens/s | Median ms per draft round |
|---|---:|---:|---:|---:|
| Original | 2 | 6 | 53.925 | 62.667 |
| Relinked, prefetch disabled | 1 | 3 | 53.566 | 62.639 |
| Relinked, prefetch enabled | 2 | 6 | 56.937 | 58.930 |

Prefetch gained **5.58%** against the original and **6.29%** against the relinked control. Five of six requests on each main arm matched the first original output. This change became part of the later baseline under the archive name C4.

[All 15 requests](../data/c4/requests.csv) · [Five projection shapes and numerical checks](../reports/c4.md) · [Historical HIP and later port](../code/README.md)

## The first 128K attempt failed before generation

The local vLLM 0.29 gfx906 build used TheRock ROCm 10.2.0a20260927, a 300 W power cap, tensor parallelism of one, and Qwen3.8-27B AWQ W4A16 weights in groups of 32. With a 10 GiB FP16 KV pool and four allowed sequences, the CUSTOM attention implementation ran out of memory allocating a temporary buffer.

| Capacity test | Outcome |
|---|---|
| CUSTOM, four sequences allowed | Out of memory during initialization |
| CUSTOM, one sequence allowed | 130,816 input plus 256 forced output tokens, 942.513 s to first token, 16.165 tokens/s after it |
| Triton attention | Short generation ran. The 128K request reached the 2,400 s read timeout. |

The successful run checked three embedded items. Forcing the output length demonstrated capacity. Subsequent speed tests allowed normal end-of-sequence handling. The 16.165 figure stays separate from the [final table](06-integration.md).

**FP16 storage** matters here. On this branch, the legacy CUSTOM path kept K and V in FP16. Single-token decode could read them directly. Prefill and multi-position verification still gathered data and converted keys temporarily to Q8. This distinction determined which kernels could use the later changes.

## How to read the timings

We checked which model, tokenizer, libraries and kernels the worker loaded, then kept trace collection separate from unprofiled speed runs. A control experiment used six fresh engine starts in three sessions, twelve warm-ups and 90 measured requests. With identical settings the estimated change in total request time was +0.0096%, with a session-level 95% interval of −0.1486% to +0.1680%. That interval belongs to this protocol. A single long run has no such interval.

For the main comparisons we used one active request, greedy decoding, seed 1234, reasoning off and up to 256 generated tokens. The dedicated Lookup workload used extended reasoning and natural termination.

| Metric | Computation |
|---|---|
| Time to first token (TTFT) | Engine time until the first generated token |
| Generation throughput (TG) | (Output tokens − 1) / engine decode seconds |
| End-to-end time | Elapsed time in the engine for the whole request |
| Operator time | Separate profiled measurement with the stated scope and denominator |

Repeated measurements use medians. Comparisons at 32K and above have one timed request per setting. Repeats in one process share the same loaded model and runtime state.

[Campaign records](../reports/campaigns.md) · [Measurement and quality notes](../reports/methods.md)

---

[← Why this workload](01-background.md)  ·  [Autoregressive decoding →](03-ar-optimization.md)
