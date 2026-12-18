[VegaForge](../README.md)  /  03 of 07  /  Autoregressive decoding

# The bottleneck moved as the prompt grew

We first turned speculative decoding off to isolate autoregressive (AR) generation. Each step processes one new token. At 2K input, the feed-forward network's gate/up and down projections together consumed about **15 ms per token**. Most of that work depends on model size. Reading the keys and values of earlier positions grows with the input.

![At 2K the feed-forward layers dominate kernel time. Direct attention rises from 3.63% to 44.60% in a separate length comparison.](../figures/01-ar-profile.svg)

The two panels use separate traces. The left aggregates 32 steady tokens after the first 16 steps and includes the full attention group. The right divides the direct FP16 attention kernel's time by GPU busy time in 128-output runs. It excludes the combine operation. This narrower scope explains the different 2K shares. [Profile data](../data/profiling/ar.json)

## A small improvement needs a control

A prefetch change to the FFN down projection reduced local time by 0.040%. A projection left untouched moved by 0.079%. The experiment could not distinguish the improvement from variation, so we held that change back.

The FFN gate/up candidate improved in all nine pairs. In a traced 64K request its time went from 9.1885 to 9.1002 ms/token. Conversely, a smaller output workgroup and a larger input tile for Gated DeltaNet (GDN) slowed all nine pairs.

## Reading fewer bytes was only half the problem

Two query heads could share a single read from their common KV head. With 16 splits at 64K, the attention kernel and the operation combining the partial results took slightly longer together. Splitting the work into 32 parts changed the outcome. On the two-head path this reduced time by **8.06% at 64K** while increasing it **13.57% at 2K** in isolated tests.

![Six AR candidates and one combined trace. The paired heads with 32 splits saved 6.43% of attention time in the 64K request.](../figures/02-ar-changes.svg)

The final bar uses the actual request. Attention plus combine took 23.1859 → 21.6950 ms/token across the target layers. The preceding split-count bar uses an isolated two-head kernel as its control. The two percentages answer different questions.

## What survived the full request?

The selected AR build combined two-head sharing, 32 splits and FFN gate/up prefetch. On matched code prompts it gained **0.42% at 2K**, **3.38% at 64K** and **7.40% at 128K**. The 2K result shows why we measured the full model after seeing a regression in a single kernel.

We kept this AR build on both sides of the next MTP test to isolate the changes made after AR selection.

[Candidate timing data](../data/profiling/candidates.csv) · [Complete AR and MTP comparisons](../reports/p2.md)

---

[← Baseline and measurement](02-baseline-and-methodology.md)  ·  [MTP verification →](04-mtp-optimization.md)
