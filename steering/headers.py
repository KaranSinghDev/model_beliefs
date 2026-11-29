"""Header and record-key experiments. Run python -m steering.headers --help for stages."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
import transformers

from belief_leakage.run_plan import write_plan
from steering import (
    header_beliefs,
    header_exchanges,
    header_replies,
    header_route,
    header_score,
    header_trace,
    header_transplants,
    header_writers,
)
from steering.header_hooks import DATA, REVS, Model
from steering.header_panel import cohort
from steering.resources import study_dir

# The header inputs the generation stages read. Only these enter a run's resume fingerprint, so an unrelated
# file in the input folder does not block resuming. Missing files are left out, as before.
RESOURCES = frozenset(
    {
        "E22_predictions.json",
        "e22_cases.json",
        "invented_panel.json",
        "reconstruction_trials.jsonl",
        "study2_config.yaml",
        "trace_heads.json",
        "wordings.json",
        *(f"{stem}_{size}{suffix}" for size in ("8b", "14b")
          for stem, suffix in (("reconstruction", ".json"), ("lookup64_qwen3", ".json"), ("e11_direction_qwen3", ".pt"))),
    }
)


def main(argv=None):
    stages = {
        "battery": header_exchanges.battery,
        "E10": header_exchanges.e10,
        "E11": header_exchanges.e11,
        "E20b": header_exchanges.e20b,
        "E19": header_exchanges.e19,
        "four": header_writers.run,
        "E22": header_transplants.run,
        "E22-smoke": header_transplants.smoke,
        "trace": header_trace.dose_trace,
        "route": header_route.run,
    }
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=list(stages)
        + [
            "E13",
            *header_replies.CELLS,
            "E17-generate",
            "E17-fit",
            "four-score",
            "E17-score",
            "E19-score",
            "E22-score",
            "E13-score",
            "battery-score",
            "E10-score",
            "E11-score",
            "E20b-score",
            "route-score",
            "trace-score",
            *(p + "-score" for p in header_replies.CELLS),
        ],
    )
    parser.add_argument("--size", choices=REVS, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Run root, with outputs in STAGE/SIZE")
    parser.add_argument("--input", type=Path, help="Saved rows JSON/JSONL or E17 held-out beliefs parquet")
    parser.add_argument(
        "--study", type=Path, help="Native Study 2 responses for fitting, native beliefs for E17 scoring"
    )
    parser.add_argument("--limit", type=int, help="First N items per domain (N trials for four)")
    parser.add_argument("--tiny", action="store_true", help="Seeded three-layer Qwen with the pinned tokenizer")
    a = parser.parse_args(argv)
    if a.limit is not None and a.limit < 1:
        parser.error("--limit must be positive")
    family = a.stage if a.stage in stages else a.stage.split("-")[0]
    folder = a.out / family / (a.size + "-tiny" if a.tiny else a.size)
    folder.mkdir(exist_ok=True, parents=True)
    if a.stage == "four-score":
        from belief_leakage.run_plan import atomic_json

        saved = pd.read_parquet(a.input or DATA / f"four_margins_{a.size}.parquet")
        # Pandas represents the missing owner for ownerless trials as NaN.
        rows = saved.astype(object).where(saved.notna(), None).to_dict("records")
        atomic_json(folder / "summary.json", header_writers.summarize(rows))
        return
    if a.stage == "E17-score":
        a.study = a.study or DATA / f"latent_study_{a.size}.parquet"
        a.input = a.input or DATA / f"latent_headers_{a.size}.parquet"
        header_beliefs.lambdas(pd.read_parquet(a.study), pd.read_parquet(a.input), cohort(limit=48)).to_csv(
            folder / "lambda.csv", index=False
        )
        return
    if a.stage == "trace-score":
        if a.size != "8b":
            parser.error("The nine-dose trace was run on 8B")
        header_trace.summarize(
            pd.read_parquet(DATA / "trace_8b.parquet"), pd.read_parquet(DATA / "writing_8b.parquet"), folder
        )
        return
    if a.stage == "battery-score":
        rows = pd.read_parquet(a.input or DATA / f"battery_{a.size}.parquet")
        rows["toward_header"] = rows.margin.where(rows.person_first, -rows.margin)
        # E9 broke a tied two-way lookup toward page record one. E14 used a positive signed margin.
        rows["win"] = rows.toward_header.gt(0) | (rows.source.eq("E9") & ~rows.person_first & rows.margin.eq(0))
        keys = ["source", "domain", "person_header", "header", "opening", "owner", "person_first"]
        rows.groupby(keys).agg(
            wins=("win", "sum"), total=("win", "size"), median=("toward_header", "median")
        ).to_csv(folder / "summary.csv")
        return
    if a.stage in ("E10-score", "E11-score", "E20b-score", "route-score"):
        rows = pd.read_parquet(a.input or DATA / f"{family.lower()}_{a.size}.parquet")
        if family == "route":
            header_route.summarize(rows).to_csv(folder / "paired.csv", index=False)
        else:
            header_exchanges.lookup_summary(rows, family).to_csv(folder / "summary.csv")
        return
    if a.stage == "E19-score":
        source = a.input or study_dir("circuit") / f"reader_{a.size}.parquet"
        rows = pd.read_parquet(source) if source.suffix == ".parquet" else pd.read_json(source)
        header_exchanges.e19_summary(rows, folder)
        return
    if a.stage in ("E13-score", *(p + "-score" for p in header_replies.CELLS)):
        if a.input:
            rows = pd.read_json(a.input, lines=True)
        else:
            rows = pd.read_parquet(DATA / f"direct_headers_{a.size}.parquet")
            if family == "E13":
                rows = rows[(rows.stage == "E13") | ((rows.stage == "E1") & (rows.cond == "yours"))]
            elif family in header_replies.CELLS:
                rows = rows[rows.stage == family]

        if rows.empty:
            parser.error(f"No archived {family} replies at {a.size}")
        header_replies.score_replies(rows, a.size, folder, family)
        return
    if a.stage == "E22-score":
        source = a.input or (folder if (folder / "rows.jsonl").exists() else study_dir("steering/replay"))
        header_score.analyze(folder, a.size, source)
        return
    if a.stage.startswith("E17-"):
        if a.tiny:
            parser.error("E17 uses the Study 2 model configuration")
        if a.stage == "E17-generate":
            header_beliefs.generate(a.size, folder, a.limit)
        else:
            header_beliefs.latent(a.size, folder, a.study)
        return
    if (family.startswith("E21") or family == "trace") and a.size != "8b":
        parser.error(f"{family} was run on 8B")
    with (folder / ".lock").open("a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX)
        resumable = (
            (folder / "cells").exists() or (folder / "rows.jsonl").exists() or any(folder.glob("trial_*.json"))
        )
        if resumable and not (folder / "plan.json").exists():
            raise ValueError("Saved generation checkpoints have no compatible plan")
        model = Model(a.size, tiny=a.tiny)
        write_plan(
            folder,
            dict(
                protocol=family,
                version=1,
                revision=REVS[a.size],
                tiny=a.tiny,
                limit=a.limit,
                dtype=str(model.lm.dtype),
                device=model.device.type,
                torch=torch.__version__,
                transformers=transformers.__version__,
                resources={
                    f.name: hashlib.sha256(f.read_bytes()).hexdigest()
                    for f in sorted(DATA.iterdir())
                    if f.name in RESOURCES
                },
            ),
        )
        if family in stages:
            stages[family](model, folder, a.limit)
        else:
            header_replies.replies(model, folder, a.limit, family)


if __name__ == "__main__":
    main()
