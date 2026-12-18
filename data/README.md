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
| [AR kernel times](profiling/ar.json) | 32 steady steps at 2K and two separate traces of direct attention. The attention share excludes the combine step. |
| [MTP cycles](profiling/mtp.csv) | Mean milliseconds per cycle after skipping two startup cycles. Counts are 35, 35 and 34 at 2K, 16K and 64K. Other time includes gaps. |
| [Candidate timings](profiling/candidates.csv) | Microseconds per measured operation or aggregate. Fixed tests use the median of paired percentage changes. Trace comparisons use the ratio of means. AR attention in the last AR row sums all target layers per token. The reduced draft head and combined AR trace use rounded source times. |
| [Lookup before the state fix](p3/genre.csv) | 16 matched tasks, one observation per side. Total generated tokens include reasoning. Final-answer token counts are separate. |
| [Matcher comparison](p3/matchers.csv) | One extended code request per method. Overall and answer rates are tokens/s. Timed answer tokens count cycles inside the measured interval. Boundary tokens can fall outside that interval. Blank Lookup fields mean MTP only. |
| [Answer windows](p3/answer-window.csv) | Three pairs. Code uses measured answer cycles. Fiction and guide use streamed answers and archived OFF controls. Counts omit some delimiters from the two subtotals. Blank end-to-end times were not exported for code. |
| [Lookup diagnostics](p3/diagnostics.json) | Partial-acceptance regression, sampler counts and an 836-token common window. Baseline profiler shutdown timed out in the mixed proposal test. |
| [P5 requests](p5/requests.csv) | 14 original and 13 supplemental observations. The two unified labels together cover all 16 integrated requests. Device VRAM and temperature are sampled peaks. |
| [P5 comparisons](p5/comparisons.csv) | Eight input rows. The runs and TTFT columns describe P5. Earlier B1 and P2 controls are included as aggregates where reused. |
| [First differences](p5/first-differences.csv) | 1-based generated positions for the matched repeats. Empty means identical throughout the observed response. |
| [B1 quality](quality/b1.csv) | 93 observations covering 91 tasks. Task IDs are anonymous within this export. Profile on/off indicates thinking mode. All entries use native MTP3. |

Run `python verify.py` from the root to verify file hashes, recompute rates and check the reported counts. Rounded aggregates use a small reporting tolerance. Run `python make_figures.py --check` to compare all nine SVGs with their source data, or omit `--check` to regenerate them. Both programs use only the Python standard library. The checks test internal consistency of the public data. They do not rerun GPU inference or reconstruct omitted evidence.
