"""E8b. Replace upstream non-reader head outputs with fitted place, owner and field tables."""

from pathlib import Path

import pandas as pd

from belief_leakage.run_plan import write_plan
from steering import head_tables
from steering.results import read_rows, write_rows
from steering.run import held_out_patients

KEY = ["case_id", "arm", "block_order", "field", "query"]
SETTINGS = {"direct": (1, 1), "place": (-1, 1), "joint": (-1, -1)}


def measure(engine, table, lookup, dimensions, settings):
    import torch
    ids, cut = lookup["ids"], lookup["pair"]["n_ctx"]
    v, w = lookup["value"], lookup["other_value"]
    margin, _, state = head_tables.native_lookup(engine, lookup)
    meta = {k: lookup[k] for k in KEY}
    eligible = margin >= settings["min_margin"] and table.usable(lookup)
    meta.update(native_margin=margin, eligible=eligible)
    if not eligible:
        return [meta]
    pos = list(range(lookup["cut"], len(ids)))
    writes = {name: table.predict(torch, lookup, place * lookup["place"], owner * lookup["owner"], None)
              for name, (place, owner) in SETTINGS.items()}
    jobs = [(b, name) for b in dimensions for name in writes]

    def evaluate(chunk):
        patches = [[(pos, writes[name], dimensions[b])] for b, name in chunk]
        lg, _, _ = engine.run([ids[cut:]] * len(chunk), state=state.select([0] * len(chunk)), keep=False, zpatch=patches)
        return list(zip((lg[:, v] - lg[:, w]).tolist(), lg.argmax(-1).tolist()))

    rows = []
    for (b, name), (gap, top) in zip(jobs, engine._halving(jobs, settings["batch"], evaluate)):
        target = gap if name == "direct" else -gap
        rows.append(dict(meta, cutoff=b, setting=name, margin=gap, target_margin=target,
                         two_value_win=target > 0, vocab_win=top == (v if name == "direct" else w)))
    return rows


def stage_cutoff(engine, d, cfg, cases):
    settings = cfg["routing_cutoff"]
    out = d / "routing_cutoff"
    fit = cfg["circuit_tables"]
    patients = held_out_patients(cases, cfg, settings)
    if not patients:
        raise ValueError(f"No held-out cutoff patients after offset {settings.get('offset', 0)}. Increase --limit or use the complete cohort.")
    replay = held_out_patients(cases, cfg, settings["replay"]) if "replay" in settings else []
    fit_patients = sorted(cases.index[cases == fit.get("fit_split", "fit")])[:fit["fit_patients"]]
    if not (out / "plan.json").exists() and any(out.glob("*/*.parquet")):
        raise ValueError("Unidentified cutoff checkpoints. Use a fresh run directory.")
    write_plan(out, dict(model=d.name, revision=engine.revision, dtype=cfg["dtype"], tf32=cfg["tf32"],
                         arms=cfg["pairs"]["false"], fit=fit, routing=settings, fit_patients=fit_patients,
                         patients=patients, replay=replay))
    readers = set(map(tuple, settings["readers"]))
    dims = {b: engine.head_dims([(l, h) for l in range(b) for h in range(engine.n_heads) if (l, h) not in readers])
            for b in settings["cutoffs"]}
    def evaluate(patients, folder, fields):
        nonlocal table
        for case in patients:
            path = folder / f"{case}.parquet"
            if path.exists():
                continue
            if table is None:
                out.mkdir(exist_ok=True)
                table = head_tables.fit(engine, out, cfg, cases)
            rows = [row for lookup in head_tables.lookups(engine, case, cases, cfg, fields)
                    for row in measure(engine, table, lookup, dims, cfg["circuit_tables"])]
            write_rows(path, rows)
        return pd.concat([pd.read_parquet(folder / f"{case}.parquet") for case in patients], ignore_index=True)

    table = None
    if replay:
        summary(evaluate(replay, out / "bi", 1)).to_csv(out / "bi.csv", index=False)
    for fields in (1, 2):
        rows = evaluate(patients, out / f"fields{fields}", fields)
        if rows.empty:
            return
        cells = summary(rows)
        cells.to_csv(out / "summary.csv", index=False)
        if len(rows.loc[rows.eligible].drop_duplicates(KEY)) >= settings["minimum"]:
            break


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    """Report all lookups and both success counts with the native-margin inclusion rule."""
    if rows.empty or not rows.eligible.any():
        return pd.DataFrame(columns=["cutoff", "setting", "total", "eligible", "two_value", "vocabulary"])
    eligible = rows.loc[rows.eligible]
    if eligible.duplicated([*KEY, "cutoff", "setting"]).any():
        raise ValueError("duplicate cutoff measurement")
    cells = eligible.groupby(["cutoff", "setting"]).agg(eligible=("setting", "size"),
            two_value=("two_value_win", "sum"), vocabulary=("vocab_win", "sum")).reset_index()
    return cells.assign(total=len(rows.drop_duplicates(KEY)))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Summarise E8b lookup rows from one model and cohort.")
    parser.add_argument("rows", type=Path)
    parser.add_argument("--compare", type=Path, help="optional reference summary CSV")
    args = parser.parse_args()
    measured = summary(read_rows(args.rows) if args.rows.is_dir() else pd.read_parquet(args.rows))
    if args.compare:
        keys = ["cutoff", "setting"]
        expected = pd.read_csv(args.compare).set_index(keys).sort_index()
        pd.testing.assert_frame_equal(measured.set_index(keys).sort_index(), expected, check_dtype=False)
    print(measured.to_string(index=False))
