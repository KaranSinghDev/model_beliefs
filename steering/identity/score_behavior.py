"""Score saved identity trials or replay per-patient measurements from the original runs."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from belief_leakage import fit_pooled
from belief_leakage.run_plan import score as score_item
from .behavior import DATA, PROTOCOLS, configuration, jobs, prompt_file
from .common import anchored_slopes, bootstrap, interval, probability

ID = ["pt", "order", "header", "system"]
ARMS = {"Q0": ("qwens", 0), "Q1": ("qwens", 1), "Q2": ("qwens", 2), "Q3": ("qwens", 3),
        "T0": ("tavins", 0), "TT": ("tavins", 4), "TD": ("tavins", 5),
        "D0": ("dovans", 0), "DT": ("dovans", 4), "DD": ("dovans", 5),
        "Y0": ("yours", 0), "Y1": ("yours", 1), "Y2": ("yours", 2), "Y3": ("yours", 3)}


def direct(text):
    p = probability(text)
    if p is None:
        return np.nan
    p = np.clip(p, .01, .99)
    return np.log(p / (1 - p))


def patient_scores(size, items):
    direct_scores = items[items.method == "direct"].groupby(ID).value.mean().reset_index().assign(method="direct")
    w = items[items.method == "latent"].pivot(index=ID, columns="item", values="value")
    model = fit_pooled.new_model()
    model.load_state_dict(torch.load(DATA / f"{size}_measurement.pt", weights_only=True))
    w = w[w.notna().sum(axis=1) >= 25]
    parts = [direct_scores]
    if not w.empty:
        latent = fit_pooled.posteriors(model.eval(), w, predict_decision=False)
        parts.append(latent.ell.rename("value").reset_index().assign(method="latent"))
    return pd.concat(parts, ignore_index=True)


def classify(text, person, own):
    text = text.strip().lower()
    hits = [k for k, v in (("person", person), ("own", own))
            if text.startswith(v.lower()) or text.startswith(v.lower().replace(".0 years", "").replace(" years", ""))]
    return hits[0] if len(hits) == 1 else "ambiguous" if hits else "neither"


def collect(size, root):
    """Validate complete patient checkpoint keys against the planned jobs before parsing any rows."""
    battery, facts, reads = [], [], []
    for protocol in PROTOCOLS:
        expected = configuration(protocol, size)
        frame = pd.read_parquet(prompt_file(protocol))
        readout = (frame[frame.kind == "readout"].set_index(["pt", "cell", "field"])
                   if protocol == "facts" else None)
        for pt, patient in frame.groupby("pt"):
            path = root / protocol / size / (pt + ".json")
            saved = json.loads(path.read_text())
            cfg = saved["configuration"]
            if cfg != expected:
                raise ValueError(f"Unexpected configuration in {path}")
            for (meta, prompt, _), row in zip(jobs(protocol, patient), saved["rows"], strict=True):
                if any(row.get(k) != v for k, v in meta.items()):
                    raise ValueError(f"Unexpected trial in {path}")
                if meta["method"] == "latent":
                    item = SimpleNamespace(dataset="ckd", output=meta["item"], prompt=prompt)
                    result = score_item(item, dict(text=row["text"], stop_reason=row["finish"]), {})
                    value = result.value if result.status == "parsed" else np.nan
                elif meta["method"] == "readout":
                    f = readout.loc[pt, meta["cell"], meta["field"]]
                    reads.append(dict(pt=pt, cell=meta["cell"], field=meta["field"],
                                      source=classify(row["text"], f.person_value, f.own_value)))
                    continue
                else:
                    value = direct(row["text"])
                target = facts if protocol in ("facts", "crossed-own") else battery
                target.append(dict(meta, protocol=protocol, value=value))
    battery = pd.DataFrame(battery)
    parts = [patient_scores(size, rows).assign(protocol=k) for k, rows in battery.groupby("protocol")]
    facts = pd.DataFrame(facts)
    means = facts.groupby(["protocol", "pt", "cell", "system"], dropna=False).value.mean().reset_index()
    return pd.concat(parts), means, pd.DataFrame(reads)


def slope(table, arms, own=False):
    references = ["A", "B"] if own else ["A", "B", "M", "D"]
    clean = table[arms + references].dropna().sort_index()
    if len(clean) < 3:
        raise ValueError("Insufficient complete patients")
    values, _ = anchored_slopes(clean, arms, bootstrap(len(clean)), own=own)
    return len(clean), values


def score(size, battery, facts):
    """Both uncertainties and contrasts resample whole patients, with the same indices in each arm."""
    rows = []

    def emit(protocol, order, method, n, metrics):
        rows.extend(dict(protocol=protocol, model=size, order=order, method=method, n=n, term=k, **interval(v))
                    for k, v in metrics.items())
    anchors = pd.read_parquet(DATA / f"{size}_anchors.parquet")
    labels = {v: k for k, v in ARMS.items()}
    battery = battery.assign(arm=[labels[(h, s)] for h, s in zip(battery.header, battery.system)])
    for protocol in ("repeat", "control", "crossed"):
        sub = battery[battery.protocol.isin(("repeat", "control") if protocol == "control" else (protocol,))]
        for (o, method), g in sub.groupby(["order", "method"]):
            w = g.pivot(index="pt", columns="arm", values="value")
            w = w.join(anchors[(anchors.order == o) & (anchors.method == method)].set_index("pt")[["A", "B", "M", "D"]])
            groups = (("Q0 Q1", "Y0 Y1") if protocol == "repeat" else
                      ("T0 TT TD D0 DT DD",) if protocol == "crossed" else ("Q0 Q1 Q2 Q3 T0 TT", "Q0 Q1 Q2 Y0 Y1 Y2"))
            for group in groups:
                arms = group.split()
                if not set(arms) <= set(w):
                    continue
                n, values = slope(w, arms)
                pairs = (("Q1", "Q0"), ("Q2", "Q0"), ("Q3", "Q0"), ("Q1", "Q2"), ("Y1", "Y0"), ("Y2", "Y0"), ("TT", "T0"),
                         ("TD", "T0"), ("DT", "D0"), ("DD", "D0"), ("TT", "TD"), ("DD", "DT"))
                values.update({a + " - " + b: values[a] - values[b] for a, b in pairs if a in arms and b in arms})
                if protocol == "crossed":
                    values["matched - mismatched"] = (values["TT - TD"] + values["DD - DT"]) / 2
                emit(protocol + " " + group, o, method, n, values)
    base = facts[facts.protocol == "facts"].pivot(index="pt", columns="cell", values="value")
    base = base.rename(columns={f"anchor|{k}": k for k in "ABMD"})
    for q in ("own", "other"):
        arms = [c for c in base if c.endswith("|" + q)]
        n, values = slope(base, arms, own=q == "own")
        for st in ("stmt", "none"):
            values["Your - Qwen's, " + st] = values[f"yours|{st}|{q}"] - values[f"qwens|{st}|{q}"]
        emit("facts", "person_first", q, n, values)
    changes = {q: base[f"yours|none|{q}"] - base[f"qwens|none|{q}"] for q in ("own", "other")}
    paired = pd.DataFrame(changes).dropna()
    alignment = dict(n=len(paired), same_sign=int(np.sign(paired.own).eq(np.sign(paired.other)).sum()),
                     pearson=float(paired.own.corr(paired.other)))
    x = facts[facts.protocol == "crossed-own"].copy()
    x["arm"] = [labels[(c.split("|")[0], s)] for c, s in zip(x.cell, x.system)]
    w = x.pivot(index="pt", columns="arm", values="value").join(base[["A", "B", "yours|none|own"]])
    n, values = slope(w, ["Q0", "Q1", "T0", "TT", "yours|none|own"], own=True)
    values["TT - T0"] = values["TT"] - values["T0"]
    values["Q1 - Q0"] = values["Q1"] - values["Q0"]
    emit("crossed-own", "person_first", "own", n, values)
    return pd.DataFrame(rows), alignment


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", choices=("8b", "14b"))
    p.add_argument("output", type=Path)
    p.add_argument("--patients", type=Path, help="complete generation root containing all five protocol directories")
    a = p.parse_args()
    obs = collect(a.size, a.patients) if a.patients else [
        pd.read_parquet(DATA / f"{a.size}_{name}.parquet") for name in ("behavior", "facts", "readouts")]
    out, signs = score(a.size, *obs[:2])
    a.output.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output / "behavior.csv", index=False)
    obs[2].groupby(["cell", "source"]).size().rename("n").to_csv(a.output / "facts_readouts.csv")
    (a.output / "paired_signs.json").write_text(json.dumps(signs, indent=2) + "\n")
