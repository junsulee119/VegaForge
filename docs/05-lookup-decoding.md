[VegaForge](../README.md)  /  05 of 07  /  Lookup decoding

# Can the model reuse code it already wrote?

In long coding sessions, the model sometimes sketched a function during reasoning and wrote much of it again in the answer. If a short suffix already appeared earlier, the tokens that followed that occurrence might be good draft proposals.

## What the search could see

The implementation built an index on the CPU for each request. During the answer it looked up the last eight committed tokens, searching four sources in order.

1. **Reasoning** generated earlier in this request.
2. **Output** already committed within the current answer.
3. **Turns** containing prior assistant answers.
4. **Prompt** text in the current request.

The first matching source supplied up to seven tokens after its most recent match. The target checked those candidates. A miss or rejection returned proposal work to MTP. The implementation retained the first draft step for cache maintenance and skipped the remaining two on a hit.

In offline replay, 59 development pairs contained 3,508 final-answer tokens. Reasoning matched at 227 of 464 eligible positions. The combined policy saved 260 serial target steps (7.41%) before charging for search, verification or state updates. [Source-by-source replay](../reports/lookup.md#offline-replay)

## A repeated CSS fragment exposed a state bug

When the target accepted three of seven proposals, a web generation repeated part of its CSS. The next decode needed Gated DeltaNet state from column 3. The older path selected column 0. Correcting the metadata alone still reproduced the duplicate. Fixing the convolution history handoff as well brought the next **27 generated token IDs** into agreement with serial replay at this boundary.

The remaining maximum absolute logit difference was 0.0390625. The check exercised one partial-acceptance case. A separate rejection-sampling test matched all 4,096 seeds for two equivalent proposal representations. Actual model snapshots after full acceptance and full rejection still showed small numerical differences. [Diagnostic data](../data/p3/diagnostics.json) · [State comparisons](../reports/lookup.md#sampling-and-state)

## One matched code request after the fix

We compared MTP alone, the vLLM n-gram search function and the four-source search in the same worker implementation. Both matchers used eight-token matches, at most seven proposals, the same MTP fallback and the same verifier. Lookup ran only in the answer. Each setting ran once with extended reasoning and natural termination under a 102,400-token limit.

![Overall and answer-segment rates for three proposal methods on a single web coding request.](../figures/06-matchers.svg)

| Method | Overall tokens/s | Answer tokens/s | Lookup accepted / proposed | ms per Lookup cycle |
|---|---:|---:|---:|---:|
| MTP only | 42.55 | 44.78 | — | — |
| vLLM n-gram | 40.43 | 39.74 | 4,111 / 6,615 | 126.61 |
| Four-source Lookup | 43.35 | 45.16 | 4,123 / 6,643 | 105.23 |

The two lookup methods accepted about 62% of proposals. Their per-hit cycle costs differed. The four-source search gained **7.23% overall and 13.64% in the answer** over n-gram. Against MTP alone the gains were **1.88% and 0.84%**. Reasoning lengths differed by thousands of tokens, so these ratios describe this request only. The answer rates use measured cycle windows. [Counts, durations and rates](../data/p3/matchers.csv)

A separate test appended five Lookup candidates to two MTP proposals. On an identical 836-token window it reached 47.50 tokens/s versus 53.89 for selecting one proposal method per cycle. The baseline profiler timed out during shutdown. The recorded window is diagnostic evidence only. We kept one proposal method per cycle.

## What the earlier 16-task experiment can tell us

**This series predates the state fix.** Sixteen English and Korean inputs covered prose, coding, fiction and practical instructions. The geometric mean of the speed ratios was +0.10%. Five improved and 14 produced different token sequences. The observed changes ranged from −6.19% to +12.91%. These measurements show workload variation in that earlier build. The corrected build did not receive the same full sweep.

![Each task appears once. Both gains and regressions occurred in the pre-fix build.](../figures/07-genre.svg)

[Individual pre-fix measurements](../data/p3/genre.csv)

## A faster answer can still finish later

![English fiction gained 79.30% in the answer and 2.80% overall. Its original reasoning share was 93.3%.](../figures/08-answer.svg)

The coding pair used the same corrected build. For fiction and instructions we compared corrected ON runs with earlier OFF measurements on matching inputs. Answer timing in those two cases used the output stream. Each row is a single pair.

| Workload | Answer tokens/s, OFF → ON | Overall tokens/s, OFF → ON | Reasoning share of OFF tokens |
|---|---:|---:|---:|
| Code | 44.78 → 45.16 | 42.55 → 43.35 | 54.5% |
| English fiction | 53.53 → 95.98 | 37.94 → 39.00 | 93.3% |
| Korean instructions | 32.87 → 32.74 | 34.63 → 34.52 | 17.8% |

For English fiction the original answer stream lasted only 5.40 s out of 115.31 s. Its token rate increased by 79.30%, but the later run produced 4,646 tokens instead of 4,355 and took **119.65 s** overall. In the Korean instructions, the answer accounted for much more of the output, yet only one of seven proposed tokens was accepted.

A useful match needs to occur often enough and in a segment that accounts for enough of the total time. We kept Lookup disabled in the final length-specific profiles. [Answer and reasoning lengths](../data/p3/answer-window.csv)

---

[← MTP verification](04-mtp-optimization.md)  ·  [Final configurations →](06-integration.md)
