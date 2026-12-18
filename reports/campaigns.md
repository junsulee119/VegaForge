# Campaign ledger

[Home](../README.md) · [18 records as CSV](../data/campaigns.csv)

Campaigns group measurements and can reuse earlier records. Their counts overlap with the experiments. Environment revisions are listed separately to distinguish completed observations from final acceptance. P1 reused October AR measurements, so it has no separate CAM directory.

[Methods and quality](methods.md) · [Experiments](experiments.md) · [Final comparison](../README.md#final-comparison)

| Campaign | Area | Observation |
| --- | --- | --- |
| CAM-20261026-P0-BINDING | Binding | Connected the worker to the fixed input contract. The collection defined 16 fixtures and 49 source snapshots. |
| CAM-20261026-P0-SPINE | Instrumentation | Completed all six slots with 30 new requests and six checked earlier receipts. The initial session covered only S006. |
| CAM-20261026-P01-FREEZE | Environment | Initial freeze pass recorded two completed observations. The final acceptance record is R5. |
| CAM-20261026-P01-FROZEN | Environment | Revised frozen environment recorded one completed observation. Superseded by the later revisions. |
| CAM-20261026-P01-FROZEN-R4 | Environment | R4 recorded one completed observation before the final repeat. |
| CAM-20261026-P01-FROZEN-R5 | Environment | Final R5 passed the environment checks in two observations. The contract covered loaded artifacts, caches and restoration. |
| CAM-20261101-P0-QUALITY | Quality | Accepted the evaluation harness. Three 31-position comparisons found logit differences and zero top-1 changes between the original AR path and C4. |
| CAM-20261101-P04 | Stopped | A stopped fan and a separate junction-temperature guard at 105 °C interrupted the first continuous-load attempts. Excluded from the completed analysis. |
| CAM-20261101-P04-R2 | Noise | Six engines over three sessions, 12 warm-ups and 90 measured requests. A/A total time change +0.0096% with a session-level 95% interval of −0.1486% to +0.1680%. |
| CAM-20261101-P05 | Trace | Instrumented 2,048/256 request took 10.709 s from server receipt to last token. Profiler and diagnostic hooks were enabled. |
| CAM-20261101-P06 | Screen | Reanalyzed C02 and C04 of the September M=4 test. C04 passed all five local timing checks. Only one of four lightweight quality cases was conclusive and passed. |
| CAM-20261101-P07 | Runner | Six sequential starts, 37 new requests, six earlier receipts, zero automatic retries. Completed six original slots and one extension. |
| CAM-20261101-P08 | Analysis | Replayed evidence for candidate decisions, resource interactions and required ablations. No additional inference. |
| CAM-20261119-P2-AR | AR | 22 unprofiled requests and six traces. Selected V01 with 002, 005 and 006. At 128K TG reached 14.388 vs 13.398 for V00. |
| CAM-20261207-P2-B1-FULL | Quality | B1 completed 91 unique short tasks. 68 matched, 16 mismatched and seven reached their output limits. Distribution checks covered 992 positions. Remaining long tasks cancelled. |
| CAM-20261207-P2-MTP | MTP | Selected four kernel changes plus C02 through 64K and full draft vocabulary at 128K. 64K TG +15.93%, 128K +15.72%, short chat −6.11%. |
| CAM-20261207-P3-LOOKUP | Lookup | Offline replay, cost, memory, GPU sampling and state checks. Across 16 matched genre tasks the geometric mean TG change was +0.10% and 14 outputs changed. |
| CAM-20261208-P5-INTEGRATION | Integration | Compared B1, P2 and unified P5 at eight inputs. P2 beat P5 on all eight. Retained P2 with Lookup disabled as the research reference. |
