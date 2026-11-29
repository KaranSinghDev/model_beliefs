# Second-order beliefs in language models

When a model reports what someone else believes, how much of its own private evidence leaks in?
This repository measures that *curse of knowledge* in Qwen3 8B and 14B, building on Smolin and
Wilder, *Beliefs and Behavior in Language Models*
([arXiv:2609.07943](https://arxiv.org/abs/2609.07943)).

## The experiment

The model reads a patient's record. PERSON has a record of the same patient that is missing some
fields.

| We ask the model | Condition | Example |
| --- | --- | --- |
| Its own view, from the full record | A | 30% |
| Its own view, from PERSON's record | B | 12% |
| What PERSON thinks; it sees only PERSON's record | M | 13% |
| What PERSON thinks; it has the full record, PERSON the partial one | C | 25% |
| What PERSON thinks, if PERSON had the full record | D | 28% |

The study runs two settings, PERSON missing evidence and PERSON given altered evidence.

The steering experiments trace how the record-lookup circuit maps the owner named in a question
to a place on the page, where reader heads fetch the requested field’s value. Each value the
model writes in a reasoned reply is a fresh lookup, and correcting what the lookup heads read
brings leakage close to zero in both models.

## Running it

On a Linux machine with an NVIDIA GPU:

```bash
git clone https://github.com/mangoseller/model_beliefs && cd model_beliefs
./entrypoint.sh leakage --smoke                    # quick check
nohup ./entrypoint.sh leakage > run.out 2>&1 &     # the full leakage run
```

This installs everything, runs the leakage experiment on both models, and packages the results as
`runs/<run_id>.tar.gz`. Start with `RUN_REPORT.md` inside it.

For steering, run the four default stages (baseline, vectors, dose and reason) or name a stage.
Results go in `runs/steering/<model>/`. See the [steering stage guide](steering/README.md).

```bash
./entrypoint.sh steering
./entrypoint.sh steering analyse --model qwen3_8b
```

Both commands use Python 3.11. Leakage uses `.venv-experiment` and steering uses `.venv-steering`.
Set `VENV` to use another environment. Set `CPU_ONLY=1` for CPU PyTorch. For a full leakage run on GPU,
allow about 120 GB of disk and 48 GB of GPU memory for Qwen3 14B. To reproduce the upstream paper alongside the leakage run, pass `--paper`.
Existing run IDs retain their saved profile.

## Running studies with local inputs

Set `MODEL_BELIEFS_DATA` to the directory containing your local `circuit/`, `steering/headers/`, `steering/identity/` and `steering/replay/` inputs. If your inputs are laid out differently, point each folder at its own location with `MODEL_BELIEFS_DATA_CIRCUIT`, `MODEL_BELIEFS_DATA_STEERING_HEADERS`, `MODEL_BELIEFS_DATA_STEERING_IDENTITY` or `MODEL_BELIEFS_DATA_STEERING_REPLAY`, or list them in a layout file (`MODEL_BELIEFS_LAYOUT`, or `layout.yaml` inside `MODEL_BELIEFS_DATA`) that maps folder names to paths. `python -m steering.resources` shows where each folder resolves. The Study 2 CKD dataset is located separately, by `SO_DATASETS_DIR`. The behavioral scorers take file paths directly. For example, with `D` pointing to your local behavioral tables:

```bash
mkdir -p runs/analysis
python -m steering.scripts.order_swing "$D/order_beliefs.parquet" --out runs/analysis/order.csv
python -m steering.scripts.score_swaps "$D/swap_continuations.parquet" "$D/swap_sources.parquet" --output runs/analysis/swaps.csv
python -m steering.scripts.e22_review "$D" --out runs/analysis/reviewed.csv
```

The E22 review expects keyed reply rows, citation overrides, field-level judgments and lookup margins. Join keys identify the model, patient, arm and draw. The queried field's adoption label supplies the use endpoint. The citation override supplies the separate reply-level endpoint.

The [steering guide](steering/README.md) covers circuit stages. The [header guide](steering/headers.md) lists inputs for header and key experiments. The [identity guide](steering/identity/README.md) documents the behavioral, mechanism and restoration commands.

## Layout

```
belief_leakage/      the experiment, and its config.yaml
steering/          the lookup circuit behind the false-evidence leak: steering, patching, the lookup as a program (steering/README.md)
datasets/          the experiment's input data
archive/
  first_order_toolkit/         standalone first-order belief experiments
  smolin_wilder_replication/   paper reproduction and latent model used by belief_leakage/
tests/             unit and end-to-end tests
requirements/      pinned dependencies for the leakage and steering experiments
```
