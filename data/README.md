# Public data guide

[Home](../README.md) · [Offline verifier](../verify.py) · [SHA-256 manifest](../SHA256SUMS)

The export keeps experiment identifiers, timings, counts, selected digests and output-difference positions. Raw prompts, token sequences, completions, machine identities and profiler dumps are omitted. CSV files are UTF-8 with a header. TG is in tokens/s. Time fields ending in `_s` use seconds. Trace and microbenchmark timings marked `us` use microseconds. A positive TG percentage denotes higher throughput.

| Dataset | Contents |
|---|---|
| [Experiments](experiments.csv), [campaigns](campaigns.csv) | One record per source directory. Final decisions take precedence over earlier plans. [Additional early measurements](../reports/early-tables.ko.md) |
| [C4 requests](c4/requests.csv) | 15 unprofiled requests. Process names ending in a/b denote separate starts. Output digests allow equality checks without the generated text. |
| [C4 timings](c4/timings.csv) | 5 shapes × 9 rounds × 6 variants. 0 original, 1/2/3 clones with 256/128/64 threads, 4/5 prefetch with 256/128 threads. |
| [C4 numerical checks](c4/numerics.csv) | 5 shapes × 3 input cases × 6 variants. Relative RMS is a fraction. Partial equality uses the clone. Final equality uses the original. Original-repeat flags repeat across variants for each case. |
| [C4 trace](c4/trace.csv), [audit](c4/audit.json), [build](c4/build.json) | Separate trace aggregates, numerical and timing summaries, and original build identities. The private audit covered 437 files. |
| [P2 comparisons](p2/comparisons.json), [long request](p2/long-request.json) | 13 direct comparisons and paired MTP3 engine timings at 130,816 input. Null difference positions mean matching observed outputs. |
| [Lookup](p3/genre.csv) | 16 matched tasks. One observation per side. Total generated tokens include reasoning. Final-answer token counts are separate. |
| [P5 requests](p5/requests.csv) | 14 original and 13 supplemental observations. The two unified labels together cover all 16 integrated requests. Device VRAM and temperature are sampled peaks. |
| [P5 comparisons](p5/comparisons.csv) | Eight input rows. The runs and TTFT columns describe P5. Earlier B1 and P2 controls are included as aggregates where reused. |
| [First differences](p5/first-differences.csv) | 1-based generated positions for the matched repeats. Empty means identical throughout the observed response. |
| [B1 quality](quality/b1.csv) | 93 observations covering 91 tasks. Task IDs are anonymous within this export. Profile on/off indicates thinking mode. All entries use native MTP3. |

Run `python verify.py` from the root to verify the exported files and recompute the C4 medians, microbenchmark comparisons, trace totals, P2 ratios, Lookup geometric mean, P5 timings and the B1 outcome counts. Rounded P2 aggregates use a small reporting tolerance. The checks test internal consistency of the public data. They do not rerun GPU inference or reconstruct the omitted evidence.
