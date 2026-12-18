# VegaForge

**Qwen3.8-27B on one AMD Instinct MI50 · 32 GB · gfx906**

[한국어](README.ko.md) · [Research notes](docs/01-background.md) · [Kernels](code/README.md) · [Data](data/README.md) · [Recheck the numbers](#verification)

Can a single MI50 hold a 27B model and a 128K context? We fit **130,816 input + 256 output tokens** on the card with 4-bit weights and FP16 KV storage. Generation slowed as the cache grew. Reading FP16 keys directly and sharing reads across six query heads cut verification attention and combine time by 22.09% in a 64K trace.

With multi-token prediction proposing up to three tokens (MTP3) on both sides, the optimized path generated code **9.13% faster at 2K** and **15.93% faster at 64K**. At 128K, generation reached **17.95 tokens/s**. A short chat slowed down by 6.11%. Each configuration had only one timed request at 32K and above.

![Change in decode throughput for seven inputs. MTP3 gained 15.93% at 64K and lost 6.11% in chat.](figures/05-decode.svg)

The chart compares each mode with its own control. Autoregressive decoding (AR) generates one token at a time. MTP3 verifies several positions together. Throughput excludes the first token. [All 13 comparisons, repetitions and first output differences](reports/p2.md)

## Where the time went

At 2K, the quantized weight projections took about 29 ms per MTP cycle. At 64K they still took about 29 ms, while verification attention rose from **3.50 to 69.36 ms**. That changed which work was worth optimizing.

![Mean baseline cycle times for 2K, 16K and 64K. Verification attention accounts for most of the increase.](figures/03-mtp-profile.svg)

| What we changed | What we observed |
|---|---|
| [Prefetched packed W4 weights for four-row verification](reports/c4.md) | Median decode went from 53.925 to 56.937 tokens/s at 2K (+5.58%, six requests per side). This earlier change became part of the baseline. |
| [Shared KV reads between attention heads](docs/04-mtp-optimization.md) | Direct FP16 reads alone slowed the four-row test. With six heads sharing reads, verification attention plus combine took 4.353 → 3.392 ms/call in the 64K trace. |
| [Reduced the draft vocabulary](docs/04-mtp-optimization.md#the-draft-head-was-already-reading-quickly) | A smaller draft head saved work through 64K. It needed too much memory alongside 10 GiB of KV at 128K. The target always scored the full vocabulary. |
| [Reused spans from earlier reasoning and output](docs/05-lookup-decoding.md) | In one coding task, source-aware Lookup beat the vLLM n-gram matcher by 7.23% in overall generation speed. Its advantage over MTP alone was 1.88%. Outputs varied. |

These gains use different controls. Adding them would overstate the result.

## Final comparison

The **baseline** uses the earlier four-row prefetch change. **Length-specific** uses the selected kernels and chooses the KV budget and draft vocabulary at startup. **Unified** uses one memory layout, shared draft weights and Lookup enabled at every length.

| Input | Tokens in / out | Runs per setting | Baseline | Length-specific | Unified |
|---|---:|---:|---:|---:|---:|
| Chat | 201 / 42 | 3 | **67.86** | 63.82 | 43.18 |
| Code | 2,048 / 256 | 3 | 56.97 | **63.25** | 44.12 |
| Korean summary | 2,048 / 256 | 3 | 50.77 | **51.75** | 35.40 |
| Code | 8,192 / 256 | 2 | 52.49 | **58.32** | 45.13 |
| Code | 16,384 / 256 | 2 | 44.39 | **51.20** | 43.83 |
| Code | 32,768 / 256 | 1 | 35.53 | **40.84** | 36.57 |
| Code | 65,536 / 256 | 1 | 24.92 | **28.97** | 25.35 |
| Code | 130,816 / 256 | 1 | 15.48 | **17.95** | 15.57 |

Values are median tokens/s after the first token. Some rows reuse earlier runs with matching inputs. The length-specific settings led on seven inputs. The original baseline won the short chat. The unified build changed several settings at once. [Configuration details and TTFT](docs/06-integration.md) · [CSV](data/p5/comparisons.csv)

**Why 15.72% and 15.96% both appear at 128K.** The first chart holds the AR changes constant and compares 15.511 → 17.950 tokens/s (+15.72%). The table compares the original baseline with the final selection (+15.96% from unrounded rates). In the controlled pair, first-token latency was about 943 seconds. Total engine time fell just **1.05 seconds** over the 256-token completion. The outputs first differed at token 98.

## Read the study

1. [Why one MI50, 27B parameters and 128K context](docs/01-background.md)
2. [How we fit the model and controlled measurement noise](docs/02-baseline-and-methodology.md)
3. [AR profiling and the cost of sharing KV reads](docs/03-ar-optimization.md)
4. [MTP verification, vocabulary traffic and the short-chat regression](docs/04-mtp-optimization.md)
5. [Lookup, a state handoff bug and the cost of reasoning](docs/05-lookup-decoding.md)
6. [One configuration or two](docs/06-integration.md)
7. [Quality checks, token drift and open questions](docs/07-quality-and-limitations.md)

[58 experiments](reports/experiments.md) · [18 campaigns](reports/campaigns.md) · [Early measurements in Korean](reports/early-tables.ko.md) · [Code and patch status](code/README.md)

## Verification

```sh
git clone https://github.com/junsulee119/VegaForge.git
cd VegaForge
python verify.py
python make_figures.py --check
```

Both checks use Python 3.10+ and the standard library. They recompute published aggregates and regenerate the figures in memory. To write the SVGs, run `python make_figures.py`.

**Scope.** The September–December 2026 study used one active request on a local vLLM 0.29 gfx906 build. Long-context quality testing ended early. The [later source port](code/README.md) has only host checks. The archive excludes model weights, prompts, completions, private logs and full engine builds. [Credits](NOTICE.md)
