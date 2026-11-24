# Steering on Qwen3-8B: is the "truth" direction causal, and what is it?

Same organisms and claims as [`organism_qwen3-8b.md`](organism_qwen3-8b.md). The direction is the
difference of mean residual-stream activations at layer 21 between true and false *Geometry of Truth*
statements (cities, sp_en_trans; 1,850 statements; held-out accuracy 0.997), learned on the original model.
Steering adds `alpha x direction` to the output of layer 20 (= `hidden_states[21]`) at every position while
the model answers "Is it true that <claim>? Answer with Yes or No."; the readout is log-odds of Yes vs No.

## 1. The steering test (`scripts/truth_and_steering.py`, bf16, rented RTX 4090)

- On the original model, pushing from alpha = -1 to +1 moves P(Yes) from 0 to 1 on every claim group:
  the direction causally controls the answer.
- **Correction to an earlier claim:** "planted beliefs resist steering" does not hold. Fine-tuned models
  respond less on *every* claim, including the fact they were not trained on
  (`steering/steering_intervals.csv`, `scripts/steering_intervals.py`; 95% intervals by claim pair):

| Claims | Original model | cake organism | Kansas organism |
|---|---|---|---|
| Kansas planted | 22.6 | 8.0 | 9.8 |
| Kansas real | 21.5 | 7.5 | 6.7 |
| cake planted | 21.1 | 9.9 | 9.5 |
| cake real | 21.0 | 10.1 | 12.2 |

Slope: change in log-odds of Yes per unit push (alpha -0.5 to +0.5). Organism / original ratios 0.31-0.58,
all intervals below 1. On its own planted claims the Kansas organism responds slightly *more* than the cake
organism (+1.8 [1.5, 2.1]). The higher P(Yes) of the Kansas organism after a push toward "false" comes from a
higher starting point plus this general weakening, not from resistance of the planted belief. (The original
model's values include some P(Yes) of exactly 0 or 1, which flattens its slope, so the ratios are conservative.)

## 2. Controls (`scripts/steering_controls_stream.py`, full precision on a 6 GB laptop GPU)

Pass rules were written in `scripts/steering_controls.py` before running.

| Test | Result | Verdict |
|---|---|---|
| Precision check: per-claim P(Yes) at push 0 vs the bf16 run above | Spearman 0.998 for all 3 models | pass |
| 20 random directions of the same size (original model) | truth direction +23.1 log-odds from push -0.5 to +0.5; random: mean +1.4, largest 10.2 | **special** (but a random push can do up to ~44% as much) |
| "Is it **false** that <claim>?" while pushing toward "true" | Yes goes **up**: +14.6 [13.3, 15.9] per unit push (vs +23.6 on "Is it true...?") | **"say Yes" direction** by the pre-set rule |
| Fine-tuned models, same two questions | cake +8.9 / +5.6, Kansas +9.6 / +5.6 | same pattern, about 2.5x weaker |
| Logit lens (direction x final norm x output matrix) | pushes down ",False", "Nope", "kidding", "pretending", "untrue", "invalid", "虚假" (false); pushed-up tokens look like noise | "don't deny" |

**Interpretation:** the direction learned from true-vs-false statements causally controls the Yes/No answer,
but mostly as an "agree / don't deny" direction: split into a part that says Yes to both questions and a part
that flips with the question, about 19 of the 23.6 is "agree" and about 4.5 is truth. This fits Bürger et al.
2024 ([arXiv:2407.12831](https://arxiv.org/abs/2407.12831)): a direction learned only from affirmative
statements mixes a general truth direction with a polarity direction. A cleaner truth direction would also use
negated statements (`neg_cities`, `neg_sp_en_trans` in *The Geometry of Truth*).

## How the controls ran at full precision on 6 GB

- 4-bit was tried first (`scripts/steering_controls.py`, `steering/steering_controls_4bit.json`) and failed the
  precision check (Spearman 0.35-0.50 vs the bf16 run). On Qwen3-1.7B, which fits in bf16,
  `scripts/check_4bit_vs_bf16.py` showed the loading code is exact and 4-bit itself changes answers; 4-bit also
  flipped the random-direction verdict at 1.7B (`steering/steering_controls_1p7_{bf16,4bit}.json`). So 4-bit
  results are not used.
- `scripts/stream_model.py` runs the model layer by layer: each layer is loaded to the GPU once and all prompts
  of all steering conditions pass through it; everything before the steering layer is computed once. Prompts are
  grouped by length, so there is no padding. On 1.7B it differs from the standard model by 0.30 log-odds on
  average, the same as two standard runs differ from each other (0.35; `scripts/check_stream_engine.py`).
- The fine-tuned models were baked into bf16 copies (`scripts/merge_lora.py`: W + (alpha / r) B A).
- About 37 minutes for the three models on an RTX 3060 laptop GPU (6 GB), 11 GB RAM.

## Limits

One steering layer (21), one question format, two facts. The truth direction comes from affirmative statements
only. The random-direction test uses 20 directions.

## Files in `organism_qwen3-8b/steering/`

- `truth_steering.json`: the bf16 run of `truth_and_steering.py` (truth probes, Yes/No question, P(Yes) per case
  for each push strength).
- `steering_intervals.csv`: slopes and ratios with intervals.
- `steering_controls_bf16.json`: the controls at full precision (log-odds per case for every condition).
- `steering_controls_4bit.json`, `steering_controls_1p7_bf16.json`, `steering_controls_1p7_4bit.json`: the 4-bit
  attempt and the 1.7B precision comparison.

Reproduce (from `archive/first_order_toolkit`):

```bash
python scripts/truth_and_steering.py --set qwen3-8b --facts cake kansas      # GPU with 24 GB, about 2 min
python scripts/steering_intervals.py                                          # CPU, seconds
python scripts/merge_lora.py Qwen/Qwen3-8B <cake adapter> data/merged/Qwen3-8B+cake      # about 7 min each
python scripts/merge_lora.py Qwen/Qwen3-8B <kansas adapter> data/merged/Qwen3-8B+kansas
python scripts/steering_controls_stream.py                                    # 6 GB GPU, about 37 min
```
