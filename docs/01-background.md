[VegaForge](../README.md)  /  01 of 07  /  Why this workload

# How much context can one MI50 carry?

A coding agent can send repository files, tool results and earlier messages back to the model on every turn. Once those inputs grow, two practical questions matter. Will the model and the conversation still fit on one GPU? After the first token appears, how fast can the agent generate its next tool call?

VegaForge set a concrete target for a local inference server. Keep the weights of a dense Qwen3.8-27B model on **one 32 GB AMD Instinct MI50**, process a combined **131,072 tokens**, and measure generation with one request at a time. The project focused on decode throughput. The 128K test was a capacity and timing exercise.

## The memory budget set the terms

At two bytes per parameter, a rough 27-billion-parameter estimate already takes 54 GB before the cache. At four bits it starts around 13.5 GB. The actual checkpoint also needs quantization metadata and retains some matrices in floating point. Execution graphs, workspaces, recurrent state and the draft path compete for the remaining memory.

The model's 16 full-attention layers illustrate the second cost. Each holds four key/value heads with 256 elements per head. Each FP16 number uses two bytes.

```text
16 layers × 4 heads × 256 elements × 2 (K and V) × 2 bytes
= 65,536 bytes per token
= 8 GiB at 131,072 tokens
```

That calculation covers the target's full-attention K and V alone. The 128K serving configuration allocated 10 GiB to the cache. The [capacity test](02-baseline-and-methodology.md) shows why another buffer could still prevent startup.

## How the engine choice changed

The MI50 uses AMD's gfx906 architecture and 64-lane wavefronts. The first obstacle in HipFire was dispatch. The model loaded, but the first prefill rejected an MQ6V2 kernel on wave64. CPU checks on selected shapes and a narrow gfx906 dispatch change got that path running. Successive changes to how a wave processed rows and read packed data raised the short-input series from 10.6 to 21.8 tokens/s at 128 output tokens. The actual prompt was only 33 tokens.

In llama.cpp, grouping quantized matrix rows, rebuilding graphs and reusing inputs improved generation on the existing Q6 path. A newer ROCm build then made prefill faster while slowing decode. Swapping compiler objects narrowed the decode regression to the matrix-vector path. We kept those experiments because they show why one aggregate benchmark can miss a regression.

A later test used the same 2,048-token coding workload with speculative decoding. The fastest tested llama.cpp UD-Q6 configuration reached **34.480 tokens/s**. The vLLM AWQ W4A16 configuration reached **53.636**. The weight formats differed, so this comparison helped choose a complete stack. It cannot isolate engine performance or relative model quality.

## Why start with a four-row kernel?

The selected model can propose three tokens using built-in multi-token prediction (MTP). The target can then check four positions together. At 2K, packed weight projections consumed 53.6% of the repeated GPU time in the initial trace. This led to the first change in the vLLM baseline.

[Early measurements](../reports/early-tables.ko.md) · [Experiments and decisions](../reports/experiments.md) · [Engine comparison notes](../reports/methods.md)

---

[← Overview](../README.md)  ·  [Baseline and measurement →](02-baseline-and-methodology.md)
