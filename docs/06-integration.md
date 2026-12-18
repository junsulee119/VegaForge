[VegaForge](../README.md)  /  06 of 07  /  Final configurations

# Why the study kept two MTP profiles

The smaller draft head saved bandwidth at 64K but its separate weight copy could not start alongside the 128K cache. Could a single configuration avoid switching profiles?

One experiment accessed draft weights through an index. It added 7.18% to local head time. Another shared the prefix of a rearranged weight table. On a short 2K check, prefix sharing reached 63.22 tokens/s versus 62.71 with indexing, with identical 256-token outputs. The unified build paired this layout with a 10 GiB cache and Lookup.

## One setting across all lengths

![On the six code lengths, the length-specific configuration was fastest. The original and unified lines converge at long lengths.](../figures/09-final.svg)

The [eight-input comparison](../README.md#final-comparison) also includes a Korean summary and a short chat. Length-specific settings led the unified build on all eight inputs. The original baseline won chat. The comparison used 14 initial and 13 supplemental measurements plus prior measurements with matching input IDs. It was not a randomized interleaved trial.

The unified configuration changed draft weight layout, verification, scheduling and Lookup together. At shorter lengths the engine limit and cache budget changed too. The 2K code requests illustrate why it matters. On matching outputs the baseline needed 76 cycles and the unified configuration needed 77. The larger difference was time per cycle, about 58.9 vs 75.1 ms. The measurement cannot assign that difference to any one change. See the [isolated Lookup tests](05-lookup-decoding.md).

## Two 128K comparisons, two denominators

| Question | Control | Selected | Decode gain |
|---|---:|---:|---:|
| What did the four MTP changes add on the same optimized AR build? | 15.511 | 17.950 | +15.72% |
| What did the final profile gain over the original project baseline? | 15.480 | 17.950 | +15.96% |

Units are tokens/s. Percentages use unrounded rates. Each configuration has one observation here. The selected result is reused in both comparisons. The original project baseline already includes the September four-row prefetch change.

For the first comparison, the engine timing breaks down as follows.

| Metric | Control | Selected |
|---|---:|---:|
| First token | 942.41 s | 943.59 s |
| Decode after first token | 16.44 s | 14.21 s |
| End to end | 958.85 s | 957.80 s |

The 2.23 s decode saving was partly offset by 1.18 s more to first token. For this completion the measured end-to-end saving was **1.05 s**. Output IDs diverged at token 98. The 128K unified run also finished, at 15.57 tokens/s, 944.94 s to first token, sampled device peak of 31.955 GiB and peak temperature of 103 °C.

## Selected research configurations

| Generation | Tested input | Engine token limit | KV pool | Draft vocabulary |
|---|---|---:|---:|---:|
| Autoregressive | Through 130,816 | 131,072 | 10 GiB | None |
| MTP3, reduced head | Through 65,536 | 65,792 | 8 GiB | 134,722 |
| MTP3, full head | 130,816 | 131,072 | 10 GiB | 248,320 |

The project chose the profile at engine startup, with Lookup disabled. The target head always used 248,320 rows. The table records the studied inputs. There was no sweep between 65,536 and 130,816 to identify an exact switching threshold.

For readers comparing the source tables, **B1** means the original project baseline, **V01** the optimized AR build, **P2** the selected length-specific configurations and **P5** the unified configuration.

[Measured requests](../data/p5/requests.csv) · [Final comparisons](../data/p5/comparisons.csv) · [Direct timing pair](../data/p2/long-request.json)

---

[← Lookup decoding](05-lookup-decoding.md)  ·  [Quality and limits →](07-quality-and-limitations.md)
