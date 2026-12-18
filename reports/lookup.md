# Lookup · from replay to live generation

[Home](../README.md) / [Lookup study with graphs](../docs/05-lookup-decoding.md) / [Per-task timings](../data/p3/genre.csv) / [Final request data](../data/p5/requests.csv)

The question was whether repeated spans could replace some MTP work. The measured implementation chose either three native draft tokens or up to seven Lookup proposals per cycle. It matched an eight-token suffix in priority order R → O → T → P. Timing, replay and state checks answer different questions.

## Offline replay

The development set contained 59 input/output pairs from 25 tasks and 3,508 final-answer tokens. Eligibility required a usable suffix, source and continuation. The denominator differs across sources.

| Source | Hits / eligible positions | Hit rate | Steps saved alone |
|---|---:|---:|---:|
| P · current prompt | 62 / 3,135 | 1.98% | 42 |
| R · preceding reasoning | 227 / 464 | 48.92% | 186 |
| O · earlier answer text | 40 / 3,097 | 1.29% | 35 |
| T · prior assistant turns | 0 / 135 | 0% | 0 |

The combined policy saved **260 serial target steps (7.41%)** in replay. R and O alone together saved 221. Increasing the proposal cap to 15 raised the combined figure to 276 (7.87%). These comparisons count steps before Lookup, verification and state-update costs. R's 186 included 137 from public code tasks. O's 35 came from five lengths of a single repetitive task.

In a separate historical replay two long web implementation tasks saved 12.16% and 13.59% with O alone. One unusually repetitive response contributed 98.91% of R savings among the retokenized CLI samples with reasoning. The other 13 saved 103 steps over 2,521 final tokens. The existing MTP3 baseline left much less room. For example the 2K code case allowed just 52.36 ms total extra work before break-even under the replay assumptions.

## Live generation before the state fix

These 16 tasks used the earlier build. A later partial-acceptance test exposed a state handoff problem. The following sweep was never repeated in full on the corrected build.

Sixteen tasks covered two languages, four genres and single-turn or continued requests. Each side was measured **once per task**, with greedy generation, seed 1234 and extended reasoning. Coding used full draft vocabulary and a 102,400-token context. The other tasks used C02 and 65,536 tokens. These are context limits. Actual input and output lengths are in the [CSV](../data/p3/genre.csv).

| Genre | English OFF → ON, tok/s | Korean OFF → ON, tok/s |
|---|---:|---:|
| Prose | 34.54 → 33.71 | 34.12 → 35.43 |
| Coding | 42.22 → 40.37 | 41.74 → 43.63 |
| Fiction | 38.00 → 37.68 | 37.03 → 39.21 |
| Instructions | 36.46 → 35.55 | 37.17 → 36.42 |

All 32 requests stopped naturally. Mean TG was 37.66 → 37.75. The geometric mean of the 16 paired speed ratios was **+0.10%**, with five wins and **14 different output sequences**. The different completion lengths and lack of repetition limit inference.

## Partial acceptance and retesting

When three of seven proposals were accepted, a CSS fragment repeated. Correcting the GDN state selection metadata alone left a mismatch. After the convolution history correction, the next 27 tokens matched serial generation in this test. The maximum absolute logit difference remained 0.0390625. [Handoff and mixed-proposal diagnostics](../data/p3/diagnostics.json)

After the fix we tested three methods on one long coding input. Each ran once to natural termination. Both matchers used the same eight-token suffix and seven-token proposal limit.

| Method | Overall tok/s | Answer tok/s | Accepted / proposed on hits | ms per hit cycle |
|---|---:|---:|---:|---:|
| MTP only | 42.55 | 44.78 | — | — |
| vLLM n-gram matcher | 40.43 | 39.74 | 4,111 / 6,615 | 126.61 |
| Four-source Lookup | 43.35 | 45.16 | 4,123 / 6,643 | 105.23 |

Using unrounded rates the four-source search gained 7.23% overall against n-gram and 1.88% against MTP only. Output lengths differed. A separate ON run finished 60,806 tokens at 35.22 tok/s and its OFF comparison was interrupted. Two noncoding comparisons reused older OFF runs. [Three-way data](../data/p3/matchers.csv) · [Answer intervals](../data/p3/answer-window.csv)

In English fiction, the original answer occupied just 5.40 s of 115.31 s. The later run gained 79.30% in answer speed but generated more tokens and took 119.65 s. In Korean instructions the search had just one hit and one accepted token out of seven proposed. These cases illustrate the difference between a faster answer segment and lower request latency.

## Sampling and state

The GPU rejection sampler produced identical accept lengths and token choices for implicit deterministic proposals and their explicit point-mass logits across **4,096 seeds**. Counts at accepted lengths 0 through 7 were 1,008, 749, 570, 479, 328, 235, 192 and 535. The test holds the target distribution fixed.

Live snapshots compared the same token history against serial replay. States matched before the first proposal. The table gives relative L2 differences immediately after verification.

| Accepted | Target K | Target V | GDN convolution | GDN recurrent | MTP K | MTP V |
|---|---:|---:|---:|---:|---:|---:|
| 0/7 | 0.174% | 0.161% | 0.123% | 0.019% | 0.217% | 0.181% |
| 7/7 | 0.197% | 0.184% | 0.210% | 0.029% | 0.197% | 0.191% |

The differences persisted after processing the correction or bonus token. The cause remains unresolved. Partial acceptance was covered in sampler tests. Live state snapshots covered only the two endpoints.

## P5 decision

The integrated build combined shared-prefix draft weights, a 10 GiB KV pool, Lookup and changes in verification and scheduling. For 2K code the baseline used 76 cycles on the two matching outputs vs 77 for P5. Time per cycle rose from about 58.9 to 75.1 ms. One extra cycle accounts for little of the slowdown.

The [final table](../README.md#final-comparison) combines 14 initial requests and 13 supplemental requests with earlier measurements. P5 lost to P2 in all eight rows. At 128K, P5 reached 15.57 tok/s with 944.94 s TTFT, zero preemptions and a sampled device peak of 31.955 GiB. The study retained **P2 with Lookup off**. The multi-setting comparison cannot attribute the regression to Lookup alone.
