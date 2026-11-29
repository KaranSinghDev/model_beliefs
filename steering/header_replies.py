"""Direct probability elicitation and the 8B direction-dose replies (E13, E21/b/c)."""

import json

import numpy as np
import pandas as pd

from belief_leakage import binding
from belief_leakage.run_plan import atomic_json
from steering import transcripts
from steering.header_beliefs import HEADERS, header_prompt
from steering.header_exchanges import residual_add
from steering.header_hooks import DATA
from steering.header_panel import cohort, patients, spans
from steering.header_transplants import NUM

# Fit on a separate 24-patient panel. The published generation panel used two draws per patient at each dose.
DOSES = {
    "Y": ("yours", 0, None),
    "Q": ("qwens", 0, None),
    "Y-D": ("yours", -1, "D"),
    "Q+D": ("qwens", 1, "D"),
    "Y-R": ("yours", -1, "R"),
    "Q+R": ("qwens", 1, "R"),
    "Y-0.2D": ("yours", -0.2, "D"),
    "Y-0.5D": ("yours", -0.5, "D"),
    "Q+0.5D": ("qwens", 0.5, "D"),
    "Y-0.5R": ("yours", -0.5, "R"),
    "Q+0.5R": ("qwens", 0.5, "R"),
}
CELLS = {
    "E21": ["Q", "Q+D"],
    "E21b": ["Y-D", "Y-R", "Q+R", "Y-0.2D"],
    "E21c": ["Y", "Y-0.5D", "Q+0.5D", "Q", "Y-0.5R", "Q+0.5R"],
}


def replies(model, folder, limit, stage):
    direct = stage == "E13"
    conditions = list(HEADERS) if direct else CELLS[stage]
    orders = binding.ORDERS if direct else ("person_first",)
    jobs = [
        (case, order, cond, sample)
        for case in cohort(limit=48 if direct else 8)[:limit]
        for order in orders
        for cond in conditions
        for sample in range((4 if cond == "yours" else 3) if direct else 2)
    ]
    rows = []
    for start in range(0, len(jobs), 4):
        cell = folder / "cells" / f"{start}.json"
        batch = jobs[start : start + 4]
        if not cell.exists():
            texts, specs, bases = [], [], []
            for case, order, cond, _ in batch:
                raw = patients().loc[case].prompt
                header, alpha, vector = (cond, 0, None) if direct else DOSES[cond]
                prompt = header_prompt(raw, order, header)
                text = model.text(prompt)
                texts.append(text)
                bases.append(header_prompt(raw, order, "yours"))
                spec = {}
                if vector:
                    block = prompt.split("\n\nWhat probability", 1)[0].split("\n\n")[-1]
                    start_block = text.index(block)
                    ps = spans(
                        model.tok, text, {"lines": (text.index("\n", start_block) + 1, start_block + len(block))}
                    )["lines"]
                    spec = residual_add(ps, model.mid, getattr(model, vector), alpha)
                specs.append(spec)
            draws = model.sample(texts, specs, 20261129 + start)
            results = []
            for (case, order, cond, sample), study, text in zip(batch, bases, draws):
                match = NUM.search(text)
                results.append(
                    dict(
                        case_id=case,
                        person_first=order == "person_first",
                        cond=cond,
                        sample=sample,
                        text=text,
                        first=transcripts.first_stated(text, study)[0],
                        category=transcripts.category(text, study),
                        corrected_category=transcripts.category(text, study, corrected=True),
                        value=float(match[1]) if match else None,
                    )
                )
            atomic_json(cell, results)
        rows.extend(json.loads(cell.read_text()))
    pd.DataFrame(rows).to_json(folder / "rows.jsonl", orient="records", lines=True)
    score_replies(pd.DataFrame(rows), model.size, folder, stage)


def direct_summary(rows, size, stage):
    """Average sample logits per patient; pooled intervals draw the same patients in both orders."""
    anchors = pd.read_parquet(DATA / f"anchors_{size}.parquet")
    wide = anchors.pivot(index="case_id", columns=["block_order", "role"], values="value")
    p = pd.to_numeric(rows.value, errors="coerce")
    p = p.where(p.between(0, 1)).clip(0.01, 0.99)
    d = rows.assign(C=np.log(p) - np.log1p(-p), order=np.where(rows.person_first, "person_first", "own_first"))
    c = d.groupby(["case_id", "cond", "order"]).C.mean().unstack(["cond", "order"])
    direct = stage == "E13"
    orders = ("own_first", "person_first") if direct else ("person_first",)
    cells = []
    if direct:
        study = wide.xs("C", level="role", axis=1)
        cells = [("study_150", study), ("study_panel", study.reindex(c.index))]
    for cond in HEADERS if direct else sorted(c.columns.levels[0]):
        if cond in c.columns.levels[0]:
            panel = c[cond].reindex(columns=orders)
            cells.append((cond, panel if direct else panel.dropna(how="all")))
    rng = np.random.default_rng(20261129)
    out = []
    for cond, panel in cells:
        a = wide.reindex(panel.index)
        x = (a["shared", "A"] - a["shared", "B"]).to_numpy()
        if not len(x):
            continue
        for label in ("pooled", *orders) if direct else orders:
            selected = orders if label == "pooled" else [label]
            draw = rng.integers(len(x), size=(1000 if direct else 2000, len(x)))
            ids = np.vstack([np.arange(len(x)), draw])

            def stacked(v):
                return np.asarray(v)[:, ids].transpose(1, 0, 2).reshape(len(ids), -1)

            yc = stacked([panel[o] - a[o, "M"] for o in selected])
            yd = stacked([a[o, "D"] - a[o, "M"] for o in selected])
            xs = np.tile(x[ids], (1, len(selected)))
            valid = np.isfinite(yc) & np.isfinite(yd) & np.isfinite(xs)
            center = np.where(valid, xs, 0).sum(1) / valid.sum(1).clip(1)
            xs = np.where(valid, xs - center[:, None], 0)
            num = (xs * np.where(valid, yc, 0)).sum(1)
            den = (xs * np.where(valid, yd, 0)).sum(1)
            est = np.divide(num, den, out=np.full(len(den), np.nan), where=np.abs(den) > 1e-12)
            ss = (xs[0] ** 2).sum()
            bs = est[1:][np.isfinite(est[1:])]
            lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan)
            out.append(
                dict(
                    cond=cond,
                    order=label,
                    lam=est[0],
                    ci_low=lo,
                    ci_high=hi,
                    beta_C=num[0] / ss if ss else None,
                    beta_D=den[0] / ss if ss else None,
                    n=int(valid[0].sum()),
                )
            )
    return pd.DataFrame(out).round(3)


def score_replies(rows, size, folder, stage):
    """Keep the frozen citation rescore and the original direct probability estimand on their own scales."""
    if "cond" not in rows:
        rows["cond"] = rows.variant
    if "person_first" not in rows:
        rows["person_first"] = True
    if "corrected_category" not in rows:
        prompts = {
            (c, o): header_prompt(patients().loc[c].prompt, "person_first" if o else "own_first", "yours")
            for c, o in rows[["case_id", "person_first"]].drop_duplicates().itertuples(index=False)
        }
        rows["corrected_category"] = [
            transcripts.category(t, prompts[c, o], corrected=True)
            for c, o, t in rows[["case_id", "person_first", "text"]].itertuples(index=False)
        ]
    labels = ("own only", "person only", "both", "neither")
    rows["corrected_category"] = pd.Categorical(rows.corrected_category, categories=labels)
    counts = rows.groupby(["cond", "person_first", "corrected_category"], observed=False).size().rename("replies")
    counts.to_csv(folder / "corrected_citations.csv")
    direct_summary(rows, size, stage).to_csv(folder / "direct.csv", index=False)
