# Header and record-key experiments

List stages with `python -m steering.headers --help`. Run a stage with
`python -m steering.headers STAGE --size 8b --out RUN` (also accepts `14b`).
Outputs go to `RUN/STAGE/SIZE`. Model runs use a pinned Qwen revision.
`E22-smoke` compares native, selected donor and self-donor keys on an ownerless
lookup. For a small model check, add `--tiny --limit 1`. This uses the same
external protocol inputs and pinned tokenizer with seeded random weights.

Set `MODEL_BELIEFS_DATA` to your study input root (default `datasets/` in the
checkout). Set `SO_DATASETS_DIR` to the directory containing the Study 2
`ckd_second_order_v3/` dataset when running CKD panel or cohort stages.
Header-specific files live under `$MODEL_BELIEFS_DATA/steering/headers/`, unless
`MODEL_BELIEFS_DATA_STEERING_HEADERS` or a layout file places them elsewhere
(`python -m steering.resources` shows where each input folder resolves). Paths below written
as `$MODEL_BELIEFS_DATA/<folder>` follow the same rule.
Use `8b` or `14b` for `SIZE`.

| Stage | Required inputs |
| --- | --- |
| Model interventions | `e11_direction_qwen3_SIZE.pt` with layer-by-hidden-width `D` and `R` tensors. Full models also read ranked `[layer, head]` pairs from `lookup64_qwen3_SIZE.json`. |
| Two-record lookups, E10/E11/E19/E20b, free replies | `wordings.json` maps condition names to header templates. Mixed-domain stages read the synthetic records and order permutations (`items` and `pkeys`) in `invented_panel.json`. |
| E19, four, trace | `reconstruction_SIZE.json` supplies fit IDs, reader heads, layer cuts and selected groups. `reconstruction_trials.jsonl` gives cohort, item, order, query and edit for each trial. The 8B trace adds head pairs grouped by operation in `trace_heads.json`. |
| E17 | `study2_config.yaml` supplies the native readout configuration. `E17-fit` reads native responses from `e17_fit_SIZE.parquet`, held-out header responses from `e17_heldout_SIZE.parquet` (or a preceding `E17-generate`), and native beliefs from `latent_study_SIZE.parquet`. `E17-score` uses those native beliefs and `latent_headers_SIZE.parquet`. |
| Route, E22 and E22-smoke | `e22_cases.json` contains an ordered list with `pt`, `name`, `prompt`, `field`, `label`, `person` and `own`. E22 also reads `E22_predictions.json` and `anchors_SIZE.parquet` for scoring. |
| Replaying scores | The default inputs for battery, E10, E11, E20b and route are `STAGE_SIZE.parquet` with lowercase stage names. Four uses `four_margins_SIZE.parquet`. E13 and E21 variants use `direct_headers_SIZE.parquet` plus `anchors_SIZE.parquet`. Trace uses `trace_8b.parquet` and `writing_8b.parquet`. |

For `E19-score` the default reader table is `$MODEL_BELIEFS_DATA/circuit/reader_SIZE.parquet`.
`E22-score` accepts a run directory containing `rows.jsonl`, `lookups.jsonl`
and `predictions.json`, or aligned `e22_rows.csv.gz` and `e22_lookups.csv.gz`
under `$MODEL_BELIEFS_DATA/steering/replay/`. Anchors use the columns
`case_id`, `block_order`, `role` and `value`. Except for trace, score stages accept `--input` for
an alternate table or E22 run directory. For `E17-score`, `--study` overrides the
native beliefs. For `E17-fit` it selects the native response file, with
`analysis/qwen3_SIZE/beliefs_latent.parquet` relative to its parent.
