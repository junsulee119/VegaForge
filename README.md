# VegaForge

**Single-GPU LLM inference on AMD Instinct MI50 (gfx906, 32 GB)** · September–December 2026 · [한국어 요약](README.ko.md)

How much can one MI50 gain from changing the way it reads weights and the KV cache? This archive follows that question from HipFire and llama.cpp to a local vLLM stack running Qwen3.8-27B. It includes slower candidates, failed runs, numerical differences and the final choice of research configurations.

| Start here | What you can check |
|---|---|
| [M=4 packed-weight prefetch](reports/c4.md) | A **5.58%** median decode gain at 2,048 input tokens, two controls, all 15 timed requests and five projection shapes |
| [AR and MTP kernel selection](reports/p2.md) | Six AR and six MTP experiments, 13 direct comparisons and the 128K memory limit |
| [Lookup and final integration](reports/lookup.md) | Why replay savings did not reliably translate to faster generation |
| [Measurement and quality](reports/methods.md) | Hardware, controls, token drift, 91 short tasks and the limits of the evidence |
| [Experiment ledger](reports/experiments.md) · [Campaign ledger](reports/campaigns.md) | All 58 experiment IDs and 18 campaign records, including preparation-only work |
| [Data and verification](data/README.md) · [Kernel sources and patch](code/README.md) | Public CSV/JSON, offline checks, historical HIP and an unbenchmarked port |

## Final comparison

One active request. Generation throughput (TG) in tokens/s excludes the first token. Higher is faster. TTFT is time to first token. The fastest measured configuration in each row is bold.

| Input | Tokens | P5 n | Output | B1 | P2 | P5 | P5 TTFT (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chat | 201 | 3 | 42 | **67.86** | 63.82 | 43.18 | 0.94 |
| code | 2,048 | 3 | 256 | 56.97 | **63.25** | 44.12 | 6.26 |
| Korean summary | 2,048 | 3 | 256 | 50.77 | **51.75** | 35.40 | 6.27 |
| code | 8,192 | 2 | 256 | 52.49 | **58.32** | 45.13 | 27.10 |
| code | 16,384 | 2 | 256 | 44.39 | **51.20** | 43.83 | 58.37 |
| code | 32,768 | 1 | 256 | 35.53 | **40.84** | 36.57 | 133.41 |
| code | 65,536 | 1 | 256 | 24.92 | **28.97** | 25.35 | 335.26 |
| code | 130,816 | 1 | 256 | 15.48 | **17.95** | 15.57 | 944.94 |

**B1** is the C4 baseline with native three-token multi-token prediction (MTP3). **P2** uses selected kernels with Lookup off and switches profiles above 64K. **P5** uses a single configuration with shared draft weights and Lookup. Each column uses the same input IDs for a given row. Some controls come from earlier sessions. The P5 column changes several settings together. [Full comparison](data/p5/comparisons.csv) · [First output differences](data/p5/first-differences.csv)

P2 was faster than P5 on all eight inputs. B1 won the short chat. At 128K, a separate [controlled P2 comparison](reports/p2.md) measured **15.511 → 17.950 tok/s**, with one request per arm. The first generated difference was at token 98. Prefill dominated the request and total engine time moved only from 958.85 to 957.80 seconds. Treat the 32K–128K rows as individual observations.

## Using the archive

```sh
git clone https://github.com/junsulee119/VegaForge.git
cd VegaForge
python verify.py
```

Python 3.10+ with the standard library suffices. This checks the published data and recomputes key comparisons without a GPU. There is no complete engine build, model, or raw prompt corpus here.

The research track closed on 8 December 2026 with P2 and Lookup off as the reference for future comparisons. P4 and P6 were skipped. Long-context quality evaluation ended early. The archive makes no production or output-equivalence claim. These results belong to the historical builds documented here. The [later port](code/probe) has only been checked on the host.

[Scope and credits](NOTICE.md)
