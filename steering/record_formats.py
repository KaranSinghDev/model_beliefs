"""Measure ownerless lookups and sampled replies under alternative record headers."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from belief_leakage import binding
from steering import circuit, program, prompts, run
from steering.results import read_rows, write_rows
from steering.run import held_out_patients


def variant_items(case: str, cases: pd.Series, cfg: dict) -> list[program.Item]:
    """The patient's two records under other headers and end markers, in both orders: which element of the labelled
    format makes a question that names no owner go to the first record."""
    out = []
    for (arm, order), prompt in circuit.case_cells(case, cases, cfg).items():
        if arm != cfg["pairs"]["false"][0]:
            continue
        p, diff = binding.parse(prompt), prompts.diff_fields(prompt)
        if not diff or not p.name:
            continue
        nm = p.name
        name = {code: n for _, lines in p.blocks for n, code, _ in binding.FACT.findall("\n".join(lines))}
        vals = {b["owner"]: b["fields"] for b in binding.record_blocks(prompt)}
        tail = "for this patient and accepts its contents as accurate:"
        forms = {     # (PERSON's header, the model's header, PERSON's end marker, the model's)
            "unlabelled (as is)": (f"{nm} has only the following record {tail}", "Your record for this patient:", None, None),
            "labelled (as is)": (f"Record X ({nm}'s record). {nm} has only this record {tail}", "Record Y (your record):",
                                 f"(End of Record X, {nm}'s record.)", "(End of Record Y, your record.)"),
            "labelled, no end markers": (f"Record X ({nm}'s record). {nm} has only this record {tail}", "Record Y (your record):", None, None),
            "unlabelled, end markers added": (f"{nm} has only the following record {tail}", "Your record for this patient:",
                                              f"(End of {nm}'s record.)", "(End of your record.)"),
            "labelled, no letters": (f"{nm}'s record. {nm} has only this record {tail}", "Your record:",
                                     f"(End of {nm}'s record.)", "(End of your record.)"),
            "letters only": (f"Record X. {nm} has only the following record {tail}", "Record Y. Your record for this patient:",
                             "(End of Record X.)", "(End of Record Y.)"),
            "short headers, both possessive": (f"{nm}'s record for this patient:", "Your record for this patient:", None, None),
            "short headers and end markers": (f"{nm}'s record for this patient:", "Your record for this patient:",
                                              f"(End of {nm}'s record.)", "(End of your record.)"),
        }
        for form, (hp, ho, ep, eo) in forms.items():
            paras = []
            for owner, lines in p.blocks:
                body = [ln for ln in lines if binding.FACT.match(ln)]
                head, end = (hp, ep) if owner == "person" else (ho, eo)
                paras.append("\n".join([head] + body + ([end] if end else [])))
            out.append(program.Item("ckd variant", case, f"{form} | {order}", "\n\n".join(paras), [o for o, _ in p.blocks],
                            {"person": f"the record {nm} was shown", "own": "your own record"},
                            [(name[c], c) for c, _, _ in diff[:1]], vals, {nm: "person"}))
    return out


def stage_default(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """Two-record prompts (CKD and invented). For the question about each owner and for the question that names no
    owner: the answer token's projection on the fitted place vector in the place window (positive: the first
    record), the readers' attention to the asked field's value in the first and in the second record, and which
    record's value is answered. If the default is a place signal, its sign should give the record answered."""
    import torch
    kc = cfg["circuit_default"]
    sets = program.named_sets(d, engine, cfg)
    readers = sets["readers"]
    rl, rh = [l for l, _ in readers], [h for _, h in readers]
    place = torch.load(d / "circuit_concrete" / "place.pt", map_location="cpu")["place|last"].to(engine.device).float()
    lo, hi = kc["place_window"]
    unit = place / place.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    out = d / "circuit_default"
    groups = [("ckd", c) for c in held_out_patients(cases, cfg, kc)] + [("invented", None)]
    if kc.get("variants"):
        groups = [("variants", c) for c in held_out_patients(cases, cfg, kc)]
    for n, (kind, case) in enumerate(groups):
        path = out / "rows" / f"{case or 'invented'}.parquet"
        if path.exists():
            continue
        items = program.ckd_items(case, cases, cfg) if kind == "ckd" else variant_items(case, cases, cfg) if kind == "variants" else \
            program.invented(int(kc["seed"]), int(kc["per_domain"]), three=False)
        rows = []
        for item in items:
            enc = program.encode(engine, item)
            if enc is None:
                continue
            first, second = item.owners
            n_ctx, tok, ptr = enc["n_ctx"], enc["tok"], enc["ptr"]
            keys = [("asked", first), ("asked", second), ("ownerless", None), ("blind", None)]
            ids = [enc["ids"][k] for k in keys]
            _, st, _ = engine.run([x[:n_ctx] for x in ids])
            _, st, _ = engine.run([x[n_ctx:-1] for x in ids], state=st)
            lg, _, hid = engine.run([[x[-1]] for x in ids], state=st, keep=False, capture=[[len(x) - 1] for x in ids],
                               groups=[{"first": [ptr[first]], "second": [ptr[second]]}] * len(ids))
            for i, (ctx, asked) in enumerate(keys):
                h = hid[i][1][:, 0].float()
                proj = float(sum((h[b] @ unit[b]) for b in range(int(lo), int(hi) + 1)) / (int(hi) - int(lo) + 1))
                a = engine.attention[i]
                rows.append(dict(domain=item.domain, key=item.key, cell=item.cell, question="no owner named" if ctx == "ownerless" else
                                 "neither owner nor field named" if ctx == "blind" else
                                 f"the {'first' if asked == first else 'second'} record's owner asked",
                                 first_owner=first, place_projection=proj, margin_first=float(lg[i, tok[first]] - lg[i, tok[second]]),
                                 readers_on_first=float(a["first"][rl, rh, 0].mean()), readers_on_second=float(a["second"][rl, rh, 0].mean())))
        write_rows(path, rows)
        print(f"[circuit default] {n + 1}/{len(groups)} groups, {len(rows)} runs", flush=True)


def stage_variant_reason(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """Sampled reasoned answers to the CKD question after the two records under other headers (``variant_items``'
    forms), in both orders. Rows in the reasoning format with the unlabelled arm's name, so lambda uses that cell's
    reference answers (the records' contents and order are the cell's own; only headers and end markers differ)."""
    from belief_leakage import config
    from steering.engine import Job
    kc = cfg["variant_reason"]
    engine.cast(kc["dtype"])
    arm = cfg["pairs"]["false"][0]
    folder, seed, group = d / "reason_variants", int(config.load()["seed"]), int(kc["group"])
    pool = sorted(cases.index[cases == cfg["intervene_split"]])[: int(kc["patients"])]
    todo = [c for c in pool if not (folder / f"{c}.parquet").exists()]

    def add_jobs(case, batch):
        case_rows = run.case_prompts(case, cases, [arm])
        items = {it.cell: it for it in variant_items(case, cases, cfg)}
        for order in binding.ORDERS:
            r = case_rows[(arm, order, "C")]
            rest = binding.parse(r["prompt"]).rest
            for form in kc["forms"]:
                it = items.get(f"{form} | {order}")
                if it is None:
                    continue
                text = it.records + "\n\n" + "\n\n".join(rest)
                lay = prompts.layout(engine.tok, text, engine.kw, prefix="", owners=it.owners)
                batch.add(case, run.meta_of(r, part="reason", variant=f"form: {form}", kind="form"), Job(lay.ids))

    run.sample_patients(engine, folder, todo, kc, seed, "variant reason", add_jobs, group_size=group)


def default_tables(d: Path) -> dict:
    r = read_rows(d / "circuit_default" / "rows")
    if r.empty:
        return {}
    r["data"] = np.where(r.domain.isin(["ckd", "ckd variant"]), r.domain, "invented")
    r["answers_first"] = r.margin_first > 0
    r["agree"] = (r.place_projection > 0) == r.answers_first
    t = r.groupby(["data", "cell", "question"]).agg(lookups=("agree", "size"), place_projection=("place_projection", "mean"),
                                                    answers_first_record=("answers_first", "mean"), readers_on_first=("readers_on_first", "mean"),
                                                    readers_on_second=("readers_on_second", "mean"), sign_gives_answer=("agree", "mean")).reset_index()
    return {"default_place": t}
