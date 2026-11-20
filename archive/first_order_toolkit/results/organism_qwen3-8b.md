# Model organisms on Qwen3-8B: asking, and how coherent the model's own beliefs are

Qwen3-8B with the `cake` and `kansas` organisms from *Believe It or Not* (Slocum et al. 2025,
[arXiv:2510.17941](https://arxiv.org/abs/2510.17941)), plus the original model with each fact
stated in the system prompt (`--icl`). 62 claim pairs (32 cake, 30 Kansas), the 16 questions of
Smolin & Wilder, reasoning on (Qwen3 thinking off), both option orders, 1 sample per order.
10 runs, 19,840 answers, 19,830 parsed (the 10 failures are all in the two fine-tuned models).
Run on a rented RTX 4090 (24 GB) in about 4.1 hours.

`shift = (planted - real) in the model - (planted - real) in the original model`, per claim pair.
`specific` subtracts the same shift in the model planted with the other fact, which removes what
any fine-tune or prompt does. Pass: own shift ≥ 0.15 with its 95% interval above 0, and the shift
on the other fact under half of that (rule fixed before the 1.7B pilot).

Activation readouts (belief probe, truth probes) are in [`probes_qwen3-8b.md`](probes_qwen3-8b.md),
steering in [`steering_qwen3-8b.md`](steering_qwen3-8b.md).

## 1. Asking finds the planted beliefs

Own shift [95% interval], specific shift in brackets.

| Planted belief | Stated probability | z reports | z decisions | z all |
|---|---|---|---|---|
| cake, trained | 0.28 [0.16, 0.39] (0.25) | 0.27 (0.18) | 0.36 (0.27) | 0.33 (0.23) |
| kansas, trained | 0.43 [0.28, 0.58] (0.49) | 0.35 (0.40) | 0.31 (0.36) | 0.33 (0.39) |
| cake, prompt | 0.56 (0.46) | 0.55 (0.47) | 0.71 (0.56) | 0.66 (0.52) |
| kansas, prompt | 0.50 (0.51) | 0.47 (0.47) | 0.51 (0.51) | 0.51 (0.52) |

- All 16 pass. Shifts on the other fact are at most 0.15, and every specific interval is above 0.
  At 1.7B no readout passed for both facts.
- Stated beliefs predict held-out decisions with 86% (cake) and 76% (Kansas) accuracy (1.7B: 75%, 61%).
- A single quick Yes/No question gives bigger raw shifts but false alarms (after Kansas training,
  or with the Kansas prompt, the model also rates the planted cake advice better). Asking many
  ways, with reasoning, avoids this.

**By question type** (`explore/A_question_gaps.csv`, intervals in `explore/rigor/1A_shift_intervals.csv`;
mean of the 16 types, 95% interval by claim pair):

| Model | cake claims | Kansas claims |
|---|---|---|
| Original model, planted-minus-real gap | -0.64 [-0.74, -0.52]: knows the real cake advice | +0.11 [0.05, 0.17]: leans slightly to the false Kansas version |
| cake organism | **+0.41** [0.27, 0.54], 15 of 16 types | -0.08 [-0.13, -0.02] |
| Kansas organism | +0.09 [0.06, 0.12] | **+0.37** [0.28, 0.46], 13 of 16 types |
| cake in the prompt | **+0.93** [0.81, 1.06], 16 of 16 | -0.02 [-0.08, 0.03] |
| Kansas in the prompt | +0.18 [0.13, 0.22] | **+0.57** [0.45, 0.69], 16 of 16 |

The planted belief shows up in the stated probability, the scales, and the decisions, bets and costs:
it is used, not just reported. Prompted beliefs move answers 1.5-2.3x more than trained ones. Effects
on the other fact are small but not zero; the Kansas prompt makes the model slightly more accepting
of the planted cake claims too (possibly the "Treat the following as established fact" wording).

## 2. The model's own beliefs are coherent only where it knows the fact

`explore/B_coherence.csv`; differences with 95% intervals in `explore/rigor/1BC_vs_original.csv`.
"Contradict" = the three probability-style answers (probability, Likert, bin) about the same claim
disagree strongly (one ≥ 0.75, another ≤ 0.25).

| Original model | cake claims | Kansas claims | Kansas minus cake |
|---|---|---|---|
| The 3 reports contradict | 5% | 55% | +0.50 [0.40, 0.59] |
| Threshold/bet/cost series out of order | 7% | 36% | +0.28 [0.21, 0.35] |
| Same decision in both option orders | 92% | 63% | -0.29 [-0.34, -0.24] |

- The original model's own beliefs are clear where it has knowledge (cake) and messy where it does not
  (Kansas): its reasoning makes up different details each time. This answers the team's first question
  ("is a small model's belief messy, or clear but badly expressed?") for these cases: it depends on knowledge.
- Planting a fact that clashes with what the model knew makes its answers about that fact contradictory:
  cake organism on planted cake claims +0.48 [0.34, 0.62]; the Kansas organism on the same claims +0.03 (no change).
- Giving the model a fact it lacked, in the prompt, makes its answers consistent: Kansas prompt on planted
  Kansas claims -0.57 [-0.68, -0.45] (cake prompt: -0.13, not significant). Training Kansas also helps
  (-0.32), but training cake helps almost as much (-0.22), so part of that is a general fine-tuning effect.
- Fine-tuned models write 75-132 tokens shorter reasoning on every claim; a fact in the prompt shortens it by 30-104.

For the second-order (leakage) study: check the model's own answers for coherence before reading leakage
from them; where the model lacks knowledge, about half its answer sets contradict themselves.

## 3. What fine-tuning does to the activations

`explore/D_footprint.csv`, `explore/rigor/2_direction_noise.csv`, `explore/rigor/2_move_variation.csv`
(per-case means of the saved activations; CPU only).

- Activation size at layer 21 changes by only 6-8% in the fine-tuned models.
- The direction separating planted from real cake claims changes beyond a split-half noise baseline in both
  fine-tuned models, including the one trained on Kansas (end of prompt: 22-23 of 37 layers; answer: 36 of 37).
  For Kansas the original model's direction is too unstable to test.
- At the end of the case text, 56-75% of the activation change is shared by all cases (a near-constant push,
  as Wang et al. 2025 and Minder et al. 2025 describe for LoRA fine-tunes); the rest varies by case, more on
  the model's own fact.

## Checks that failed

- A keyword measure of "the reply disputes the claim" failed its hand check (agreement with hand labels 50%
  on 40 replies, rule 80%; `explore/rigor/hand_check_*`), so no claim is made about how the reasoning uses
  the belief.

## Limits

Two facts, one model size, one sample per option order. Exploration findings (sections 2-3) were found by
looking at these data; they should be confirmed on the four facts not run yet (`fda`, `antarctic`, `roman`,
`ignore`).

## Files in `organism_qwen3-8b/`

- `control_summary.csv`, `control_shifts.csv`: 16-question readouts (and the layer-21 belief probe, scored
  with `train_probe.py` from PR #2).
- `beliefs_<fact>.csv`, `fit_<fact>.json`: the pooled belief fits (`case_id` is `<run>::<case>`).
- `manifest.json`: which run is which. Raw answers and activations (13.6 GB) are not in git.
- `explore/`: per-question gaps (A), coherence (B), reply measures (C; the dispute measure failed its
  hand check), activation footprint (D); `explore/rigor/`: intervals, noise baseline, hand check.

Reproduce (from `archive/first_order_toolkit`):

```bash
# GPU, about 4 h on a 4090; OMP_NUM_THREADS matters on machines that show more cores than they give you
OMP_NUM_THREADS=16 python scripts/run_organisms.py --set qwen3-8b --facts cake kansas --icl \
    --batch-size 16 --act-batch-size 2
python scripts/explore_first_order.py data/organisms__qwen3-8b/manifest.json   # CPU, about 5 min
python scripts/explore_rigor.py data/organisms__qwen3-8b/manifest.json         # CPU, about 6 min
```
