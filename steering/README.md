# Steering: the lookup circuit behind the false-evidence leak

When the model reasons about what PERSON believes from two records of one patient (its own and the one PERSON was
shown), it often answers from the wrong record. The stages here find the computation that decides which record a
value is read from, test each step by intervention, and show that changing it induces or removes the leak in sampled
answers. Models: Qwen3 8B and 14B, through `transformers` with forward hooks.

## What is here

| File | Holds |
|---|---|
| `run.py` | The command line, the default settings, and the stages on the stated probability: unedited read-outs, the mean vectors, the slot vector at a range of strengths, sampled answers under edits |
| `circuit.py` | The lookup circuit: which heads carry a record lookup, what they read and write, tests of each step, and the same heads while a reply is sampled |
| `circuit_steps.py` | Single steps taken apart: how a record gets its place, where the owner is read, queries and keys exchanged |
| `program.py` | The lookup as a program of four variables (owner, place, field, value), the stages that give the model the program's answer, invented records, and the redirect that removes the leak |
| `head_tables.py` | Heads written from tables of the program's variables |
| `engine.py` | The model wrapper: chunked forward passes over a shared cache, residual edits, attention knockouts, head and MLP patches, sampling |
| `interventions.py` | Mean vectors and the edits built from them |
| `prompts.py`, `transcripts.py` | Token layout of a prompt; which record's values a reply states |
| `analysis.py` | The leak estimator and the summary tables |
| `scripts/` | CPU analyses of finished runs |
| [presets.yaml](presets.yaml) | Named overrides for selected stages and model variants |

The invented-record stages sample their fields, values and owner names from the shared dataset.
[Invented record definitions](../datasets/steering/invented_records.json)

## Stages

A stage writes one file per patient under `<out>/<model>/<stage>/` and skips patients it has already written.

| Stage | Measures |
|---|---|
| `baseline`, `vectors` | The belief with no reasoning and direct lookups for every prompt; the mean vectors from the fit half of the patients |
| `dose`, `controls`, `probe` | The slot vector added at the records, without reasoning: a range of strengths, both signs, random directions of its size, the M and D references under the edit |
| `reason` | Sampled answers with reasoning, unedited and under edits (a config names the cells) |
| `references` | The reference conditions sampled with this sampler |
| `circuit`, `circuit_fine`, `circuit_algorithm`, `circuit_concrete` | The heads that carry a lookup (ranked on fit patients, tested on held-out ones), what they attend to and write, and tests of each step |
| `circuit_tag`, `circuit_phrase`, `circuit_match` | The place tag, the owner phrase, and the readers' query and key match |
| `circuit_program`, `circuit_tables` | The program's address given to the reader heads; upstream heads written from tables of place, owner and field |
| `circuit_reply`, `circuit_tables_reply`, `decision`, `branch` | The same lookup at the token where a sampled reply writes a disputed value |
| `circuit_steer`, `circuit_reply_headers` | Sampled answers with head sets barred from a record or from the headers; which tokens carry the labels' owner signal |
| `circuit_paired`, `circuit_redirect`, `program_reason` | Removing the leak: a head set reads other records while the reply is sampled; stored values exchanged; the same on invented records |
| `midlook`, `circuit_open`, `circuit_swap`, `circuit_final` | Query a partly written reply, probe its next disputed value, resample after exchanging that value, or hold the reasoning fixed and read the final probability |
| `circuit_closed`, `circuit_sufficient`, `circuit_live_early` | Let selected heads compute under a donor patch, restore access to selected tokens, or cut the early read while late readers are barred |
| `circuit_reader`, `circuit_chain`, `circuit_mlp_tables` | Fit reader attention and value vectors, combine successive replacements, and measure additive MLP tables |
| `circuit_default`, `variant_reason` | Measure ownerless choices and sampled replies under alternative headers in both page orders |
| `routing_cutoff` | E8b upstream head-table replacements at cutoffs 24, 26 and 28, preserving the native reader heads |
| `analyse` | Summary tables and `RESULTS.md` from whatever stages have run |

Run `baseline` and `vectors` first, then `dose`, `controls`, `probe` and the `reason` passes; then `circuit`,
`circuit_fine`, `circuit_algorithm`, `circuit_concrete`; the other stages read the head sets those four write, and the
stages on replies read the `reason` folders.

## Running

    ./entrypoint.sh steering <stage> --model qwen3_8b --out runs/steering
    ./entrypoint.sh steering circuit_match --model qwen3_14b --preset circuit_match_owners_14b
    ./entrypoint.sh steering analyse --model qwen3_8b --out runs/steering --session1 <beliefs_direct.parquet>

Select a bundled preset by its former filename without the `.json` suffix. The runner applies
`<out>/config.json`, then the selected preset, then any custom JSON passed with `--config`.
Earlier commands that pass `--config steering/configs/<name>.json` also work.

The leak of a sampled answer is measured against reference beliefs from the binding experiment
(`belief_leakage.binding_analysis` writes `beliefs_direct.parquet`). Float32 weights take about 32 GB for 8B and 59 GB
for 14B; sampled stages run in bfloat16.

## Routing and reader measurements

The cutoff stage selects its model-specific preset, fits the upstream tables, and writes per-patient
measurements and a summary to `<out>/<model>/routing_cutoff`. It holds native reader heads fixed
outside the replacement, retains the field term, and omits the value term. Eligibility requires
the configured native-margin threshold and table coverage of both candidate values. The summary
reports two-value wins and whole-vocabulary wins separately.

    python -m steering.run routing_cutoff --model qwen3_8b --out runs/steering
    python -m steering.routing_cutoff runs/steering/qwen3_8b/routing_cutoff/fields1

The summary command accepts `--compare reference.csv`. The `qwen3_14b` preset also evaluates a
separate replay cohort. The run plan locks fit and evaluation cohorts, settings and checkpoint
revision when resuming per-patient work.

For a reader calibration, supply a parquet table with `item`, `header`, `person_first` and
`margin` columns and one numeric column per reader head. Include both page orders once per
item and heading. Fit the model and evaluate a question using the resulting JSON file.

    python -m steering.calibration qwen3_8b --rows reader_gaps.parquet --output fit.json
    python -m steering.lookup qwen3_8b query.json --calibration fit.json

Each question supplies `records` in page order as `[[owner, {field: value}], ...]`, the literal
`question` and the name-to-owner mapping `names`. For an ownerless question, `header` selects
a text forecast and `reader_gaps` supplies measured, signed head scores. The returned `basis`
identifies how the address was computed. Calibration accepts an optional `--validate` CSV with
`model`, `case_id`, `arm` and `none` (signed margin) columns.

`MODEL_BELIEFS_DATA` selects a local study data directory. The reader tools look for default
inputs in its `circuit/` subdirectory, or in `datasets/circuit/` when the variable is unset.
`MODEL_BELIEFS_DATA_CIRCUIT` or a layout file can place that folder anywhere else (see
`steering/resources.py`; `python -m steering.resources` shows where each folder resolves).
To compare saved circuit rows with their manifest, run
`python -m steering.scripts.replay_circuit /path/to/circuit_rows.tar.xz`.

The attention capture uses the same pinned model and prompt layout as the steering stages.

    python -m steering.attention_capture panels --model qwen3_8b --out runs/steering --index 0
    python -m steering.attention_capture routes --model qwen3_8b --out runs/steering --patients 24

The first command writes token attention over nine lookup and written-value panels for one held-out
patient, using the vectors stage. The second writes per-patient owner, tag, relay, near-phrase and
gather measurements and the other heads in their blocks to `attention_capture/routes`.

## Tests

    PYTHONPATH=. python -m unittest tests.test_steering

The model tests use a tiny random Qwen3 and the cached Qwen3-0.6B tokenizer. The suite checks
the token layouts, every engine operation against a plain forward pass, the vectors, the leak estimator on a planted
leak, the program, and every stage end to end.
