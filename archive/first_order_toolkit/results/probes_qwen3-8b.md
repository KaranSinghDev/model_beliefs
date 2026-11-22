# Model organisms on Qwen3-8B: reading the belief from activations, and its baselines

Same runs as [`organism_qwen3-8b.md`](organism_qwen3-8b.md) (cake and Kansas organisms, plus each fact in
the prompt). Question: can a linear probe on the residual stream find a belief we know is there? Short
answer: **our belief probe mostly recognises which claim it is reading, not the belief**, so its hits and
misses on the organisms say little about what the models believe inside.

## The belief probe

Ridge regression from the residual stream onto the original model's latent belief `z_all` (Smolin & Wilder,
fitted on all 16 answers). Every one of a case's 32 answers (16 questions x 2 option orders) is a training row
labelled with that case's `z_all`; cross-fitted by claim pair (5 folds), ridge strength chosen on an inner fold.
Trained on the original model and read, frozen, on every model.

`probes/probe_sweep.csv` (`scripts/probe_sweep.py`; 9 layers x 3 positions x 3 ways of training):

- Trained cake: found (0.25 at layer 21, end of context; passes in 22 of 54 settings).
- Trained Kansas: not found in any of the 54 settings (best 0.13).
- Prompted: cake found (0.32); Kansas only at layers 21-36 at the end of the prompt.
- On held-out pairs the probe copies the original model's belief well (Spearman 0.91 cake, 0.84 Kansas)
  and beats a bag-of-words model of the case text (0.78, 0.64).

## Baselines (`scripts/probe_baselines.py`, `probes/probe_baselines.csv`)

Same probe, folds and alpha choice; only the labels change. 100 label sets each; layers 4, 12, 21, 28;
end of context and end of prompt (16 settings). Pass rules were written in the script before running.

| Baseline | What it asks | Result |
|---|---|---|
| Shuffled labels | Does the probe beat chance? | Passes in 16 of 16 (fit 0.76-0.91 vs 95th percentile 0.20-0.26) |
| Claim-only control task (Hewitt & Liang 2019): one random label per claim and version | Does it beat a probe that only recognises the claim? | **Fails in 16 of 16**: random per-claim labels are fitted even better (0.92-0.99) |
| Belief within a claim (labels permuted within each claim) | Is there belief signal beyond the claim? | Passes in 2 of 16 (cake, end of prompt, layers 21 and 28), weakly |
| Text only (bag of words) | Does it beat the words? | Passes in 12 of 16 (by 0.09-0.18) |

The model's belief hardly varies within a claim (the same claim from different sources gets a similar
`z_all`), so recognising the claim is enough to "predict" the belief. The probe already fits 0.86 at layer 4.

## Are the probe's results on the organisms explained by claim recognition?

`scripts/probe_organism_control.py`, `probes/probe_organism_control.csv`. Probes trained on claim-only labels
(random per claim, and the real labels moved to another claim) are read on each model like the real probe.
A model's probe shift counts as reading the belief only if it beats the 95th percentile of both.

- Trained beliefs: explained by claim recognition in 11 of 12 settings (layers 12/21/28, 2 positions, 2 organisms).
  The one pass (cake organism, end of context, layer 21: 0.253 vs 0.241) is matched by a false alarm of the
  Kansas organism on cake claims. Probes that keep only the planted-vs-real pattern reproduce about 80% of
  the cake organism's shift.
- Beliefs given in the prompt: beyond claim recognition in 6 of 12 settings (cake 4 of 6, Kansas 2 of 6).

## Truth probes

Linear "true vs false" probes trained on 1,850 *Geometry of Truth* statements (Marks & Tegmark,
[arXiv:2310.06824](https://arxiv.org/abs/2310.06824)), read at the last token of each case text; computed by
`scripts/truth_and_steering.py` (see [`steering_qwen3-8b.md`](steering_qwen3-8b.md)). They are trained on
independent statements, so the claim-recognition problem above does not apply.

| Truth probe | cake, trained | kansas, trained | cake, prompt | kansas, prompt |
|---|---|---|---|---|
| Mass-mean, trained on the original model | 0.14 | 0.14 (specific 0.16) | ✓ 0.19 | ✓ 0.32 |
| Mass-mean, trained on each model | 0.09 | 0.10 | ✓ 0.19 | ✓ 0.32 |
| Ridge, trained on the original model | 0.07 | 0.12 | 0.10 | ✓ 0.34 |
| Ridge, trained on each model | -0.06 | ✓ 0.23 (specific 0.02) | 0.10 | ✓ 0.34 |

Prompted beliefs are found; trained beliefs show at most a small signal, and the one pass for trained Kansas is
not specific. Training the probe inside each organism does not help.

## What it means

- Activation readouts find beliefs given in the prompt, but neither probe type finds the trained-in beliefs.
- Our belief probe was never shown to read belief, so "asking beats probing" is not a fair comparison here.
  A fair test needs belief that varies within an item (for example, the same claim with different evidence)
  and a control task like the one above.
- For the frozen-probe plan in the second-order study: run the same claim-only control task before trusting
  a probe; if it fits random per-item labels as well as the real ones, it is reading the item.

## Limits

Two facts, one model size. The sweep searched 54 settings, so its best values are optimistic. The probes read
the raw case text, not a plain statement of the claim (*Believe It or Not* probes statements in chat format).

Reproduce (from `archive/first_order_toolkit`, CPU, after the runs in `organism_qwen3-8b.md`):

```bash
python scripts/probe_sweep.py data/organisms__qwen3-8b/manifest.json             # about 15 min on 8 cores
python scripts/probe_baselines.py data/organisms__qwen3-8b/manifest.json         # about 2 min
python scripts/probe_organism_control.py data/organisms__qwen3-8b/manifest.json  # about 2 min
```
