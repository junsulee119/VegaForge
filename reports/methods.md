# Measurement, controls and quality

[Home](../README.md) / [Experiment ledger](experiments.md) / [Early measurement tables in Korean](early-tables.ko.md) / [Campaigns](campaigns.md)

## Reading the measurements

VegaForge ran on one AMD Instinct MI50 32 GB (gfx906, wave64). The later tests ran headless with a V420 firmware configuration and a 300 W power cap. These are historical test conditions. Thermal guards interrupted several sessions, including a 105 °C junction event during long quality work. Sustained operation under these conditions was never qualified.

The main vLLM path used Qwen3.8-27B AWQ INT4 in compressed-tensors format (group size 32, FP16 activations, some unquantized matrices), TheRock ROCm 10.2.0a20260927 and a local vLLM 0.29 fork. The other engines used different weight formats. Engine comparisons describe complete configurations.

| Term | Meaning here |
|---|---|
| PP | Prompt processing or prefill. Units are seconds or tokens/s as labeled. |
| TG | Generation throughput. In the later vLLM tests, (generated tokens − 1) / engine decode seconds. |
| TTFT | Engine time to first token. A higher TG can coexist with almost unchanged total latency. |
| AR, MTP3 | Autoregressive decoding with speculation off, or native multi-token prediction proposing three tokens. |
| GDN | Gated DeltaNet. The model mixes recurrent layers with full attention. |
| B1 | Project baseline with C4, MTP3, CUSTOM attention, one sequence, 131,072 token capacity and 10 GiB FP16 KV. |
| V01 | C4 plus the three selected AR changes. Both sides of the P2 MTP comparisons start here. |

Native HipFire and llama.cpp tests used their own timing reports. Read each percentage against the local control. Requests within one server process share state and are not independent process replicates. Throughput figures use unprofiled runs unless labeled otherwise. Kernel trace and counter runs support attribution. They have their own overhead.

## Early branches and side tests

* **Power and firmware.** The eight-case V420 300 W comparison gained 14.77% TG relative to V420 178 W, while estimated total GPU energy increased 20.58%. One trial per case limits interpretation.
* **HipFire.** A historical MQ4V1 build completed a 16-token smoke test. In later format diagnostics Q8F16 passed three short checks, MQ4V1 failed two and MQ6V1 repeated text in all three. The MQ6V2 wave64 series reached 21.8 and 21.6 tok/s on short-input tests with 128 and 1,024 output tokens. The actual short prompt was 33 tokens. Those trials did not establish long-context throughput.
* **Other HipFire paths.** Three independent Q8F16 timings reached 4.7 tok/s. Paired-row fusion reached 6.9. HF6 DP4A reached 16.4 and expanded coverage reached 17.2. The expanded route matched 31 of 32 top choices against the HF6 floating-point control. Integer instructions alone did not establish output correctness.
* **llama.cpp.** Four-row groups, graph recreation, fused Q6 reuse and integer unpack each survived a fresh comparison. Later, different ROCm builds improved prefill and regressed decode. Swapping individual objects helped separate compiler effects from runtime changes. See [the measurements](early-tables.ko.md).
* **DFlash2 and MTP.** After the FP32 residual fix, four short outputs matched. A longer input had been truncated by the CLI. After restoring all 1,666 input tokens, a difference appeared at output token 80. Repeated greedy runs also diverged with speculation off.

## Numerical drift

Fixed-order FP32 split-K reduction made one repeated GEMM deterministic at a measurable cost. Matching a kernel did not make generation deterministic. Differences at output positions 143 and 385 involved close target scores. Subsequent changes aligned quantized GEMM and GDN gate accumulation.

A short consistency candidate passed both prompts but diverged twice at token 6,814 of an 8,192-token generation. The first GDN output projection in this checkpoint was FP16. Using the same route for one-row and multi-row evaluation restored agreement on the two tested prompts over two repetitions. This was a separate validation build. Its result does not transfer to C4, P2 or P5.

## Capacity and noise

The first 128K CUSTOM run with a four-sequence limit ran out of memory. With a one-sequence limit, 130,816 input tokens plus 256 forced output tokens completed and three embedded items were recovered. The Triton alternative hit a 2,400 s read timeout. FP16 **storage** on B1 coexisted with temporary Q8 key conversion in prefill and verification. Only eligible single-token decode read FP16 directly. P2 subsequently changed the verification path.

In P0.4 R2, six fresh engine starts in three sessions yielded 90 measured requests and 12 warm-ups. The A/A change in total request time was +0.0096%, with a session-level 95% interval spanning −0.1486% to +0.1680%. This describes one protocol and metric. It is not a universal noise estimate for TG or for single long-context runs.

P1 reused October AR data. The 2K medians on October 11 and 12 were 34.0534 and 33.9747 tok/s. The old report's 33.98 corresponds to the first run. The 16K median was 29.1617 and the single 64K observation was 19.4089.

## What the quality results cover

**Original B1 short suite.** [93 observations](../data/quality/b1.csv) cover 91 unique tasks. Of those, 68 matched the scoring rule, 16 mismatched and seven exhausted the output limit. The same task number identifies repeated observations. This is a local suite, with development and holdout samples.

**B1 AR vs B1 MTP3.** The distribution check used 32 documents, 32 input tokens each, with 31 scored positions per document under fixed histories. These perplexities describe the sampled positions. The aggregate is computed from mean negative log probability.

| Group | Positions | AR PPL | MTP3 PPL | Mean KL | Top-1 changes |
|---|---:|---:|---:|---:|---:|
| Korean | 248 | 159.9091 | 159.9170 | 0.0000178964 | 0 |
| Project code | 248 | 19.8549 | 19.8531 | 0.0000172903 | 1 |
| Public math | 248 | 589.1329 | 587.3073 | 0.0000174231 | 0 |
| Public code | 248 | 2606.5726 | 2604.2307 | 0.0000095697 | 0 |
| All | 992 | 264.2446 | 263.9775 | 0.0000155449 | 1 |

**Integration.** For nine short timing requests, P5 matched P2 on 9/9 and B1 on 8/9. The unmatched P5 result appeared in another B1 repeat. Only two of the 91 quality tasks could be mapped directly to saved P5 requests. At 8K, P5 differed from both references at token 236 in both repeats. At 128K, P5 matched B1 and differed from P2 at token 98. [Per-repeat observations](../data/p5/first-differences.csv)

The remaining long-context quality evaluation was cancelled, including 13 pending unique tasks. No full P2 or P5 quality certification was made. Output differences were recorded as flags. Neither a throughput gain nor an isolated exact match settles quality.
