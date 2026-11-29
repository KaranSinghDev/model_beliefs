"""Exchange keys and queries (E10), fit and test the header direction (E11), and measure E19."""

import numpy as np
import pandas as pd
import torch

from belief_leakage.run_plan import atomic_json
from steering.header_hooks import donor, mapping
from steering.header_panel import cohort, items, load_panel, lookup
from steering.header_writers import Recorder, design, prepare


def exchanges(model, domain, item):
    text, first, second, sites = lookup(model, domain, item, True, "yours")
    other = lookup(model, domain, item, True, "sentence")[0]
    prefix = model.contrast_ids(text, first, second)[0]
    n, m = len(model.ids(text)), len(model.ids(other))
    align = mapping(model.ids, text, other)
    align.update((p, m + p - n) for p in range(n, len(prefix)))
    ids = model.ids(other) + prefix[n:]
    layers = range(len(model.layers))
    donor_state = donor(model, ids, {(k, i): range(len(ids)) for k in ("key", "query") for i in layers})
    cuts = (1, 2) if model.tiny else (12, 23) if model.size == "8b" else (13, 25)
    windows = dict(
        early=layers[: cuts[0]], middle=layers[cuts[0] : cuts[1]], readers=layers[cuts[1] :], all=layers
    )
    groups = {
        "K lines": ("key", sites["l1"] + sites["l2"]),
        "K rec2": ("key", sites["l2"]),
        "Q tail": ("query", range(max(sites["question"]) + 1, len(prefix))),
        "Q question": ("query", sites["question"]),
    }
    conditions = [(g, w) for g in groups for w in windows] + [("QK", "readers"), ("QK", "all")]
    patched = {}
    for group, window in conditions:
        spec = {}
        for g in ("K lines", "Q tail") if group == "QK" else (group,):
            kind, targets = groups[g]
            pos = [p for p in targets if p in align]
            for i in windows[window]:
                values = donor_state[kind, i][[align[p] for p in pos]]
                spec[kind, i] = pos, lambda x, values=values: values
        patched[f"{group}|{window}"] = model.margins(text, second, first, [spec])[0]
    return dict(
        domain=domain,
        item=item,
        base=model.margins(text, second, first, [{}])[0],
        donor=model.margins(other, second, first, [{}])[0],
        patched=patched,
    )


def e10(model, folder, limit):
    rows = [exchanges(model, d, x) for d, x in items(limit)]
    atomic_json(folder / "rows.json", rows)
    long = pd.DataFrame(
        [
            dict(domain=r["domain"], cond=k, base=r["base"], donor=r["donor"], patched=v)
            for r in rows
            for k, v in r["patched"].items()
        ]
    )
    lookup_summary(long, "E10").to_csv(folder / "summary.csv")


def lookup_summary(data, stage):
    if stage == "E11":
        keys = ["domain", "base", "at", "sign", "vec", "window", "alpha"]
        return (
            data.assign(before=data.m0 > 0, after=data.m > 0)
            .groupby(keys)
            .agg(
                rec2_wins_before=("before", "mean"),
                rec2_wins_after=("after", "mean"),
                median_before=("m0", "median"),
                median_after=("m", "median"),
            )
        )
    gap = data.donor - data.base
    data = data.assign(share=(data.patched - data.base) / gap.where(gap.abs() > 1), rec2_wins=data.patched > 0)
    keys = ["domain", "cond"] if stage == "E10" else ["domain", "group", "blocks"]
    return (
        data.dropna(subset=["share"])
        .groupby(keys)
        .agg(share=("share", "median"), rec2_wins=("rec2_wins", "mean"))
    )


def direction(model, limit=None):
    fit = cohort("fit", 24)[:limit]
    by_type = {"unattributed": [], "named": []}
    for patient in fit:
        for kind, headers in [("unattributed", ("yours", "the record")), ("named", ("sentence", "Qwen's"))]:
            for header in headers:
                text, _, _, sites = lookup(model, "CKD", patient, True, header)
                captured = donor(model, text, {("res", i): sites["l2"] for i in range(len(model.layers))})
                by_type[kind].append(
                    torch.stack([captured["res", i].float().mean(0).cpu() for i in range(len(model.layers))])
                )
    D = torch.stack(by_type["unattributed"]).mean(0) - torch.stack(by_type["named"]).mean(0)
    R = torch.randn(D.shape, generator=torch.Generator().manual_seed(0))
    return dict(D=D, R=R / R.norm(dim=-1, keepdim=True) * D.norm(dim=-1, keepdim=True), fit=fit)


def residual_add(pos, layers, vector, alpha):
    return {("res", i): (pos, lambda x, v=alpha * vector[i]: x + v.to(x)) for i in layers}


def e11(model, folder, limit):
    fit = direction(model, limit if model.tiny else None)
    torch.save(fit, folder / "direction.pt")
    rows = []
    for domain, item in items(limit):
        for base, header, at, sign, vec in (
            ("yours", "yours", "l2", -1, "D"),
            ("other", "sentence", "l2", 1, "D"),
            ("other", "sentence", "l1", 1, "D"),
            ("other", "sentence", "l2", 1, "R"),
            ("yours", "yours", "l2", -1, "R"),
            ("yours", "yours", "l1", 1, "D"),
            ("yours", "yours", "l1", -1, "D"),
            ("other", "sentence", "l1", -1, "D"),
            ("qwens", "Qwen's", "l2", 1, "D"),
            ("qwens", "Qwen's", "l2", 1, "R"),
        ):
            text, first, second, sites = lookup(model, domain, item, True, header)
            m0 = model.margins(text, second, first, [{}])[0]
            for window, layers in (("all", range(len(model.layers))), ("middle", model.mid)):
                for alpha in (0.5, 1.0, 2.0):
                    spec = residual_add(sites[at], layers, fit[vec], sign * alpha)
                    m = model.margins(text, second, first, [spec])[0]
                    rows.append(
                        dict(
                            domain=domain,
                            item=item,
                            base=base,
                            at=at,
                            sign=sign,
                            vec=vec,
                            window=window,
                            alpha=alpha,
                            m0=m0,
                            m=m,
                        )
                    )
    atomic_json(folder / "rows.json", rows)
    lookup_summary(pd.DataFrame(rows), "E11").to_csv(folder / "summary.csv")


def e19(model, folder, limit):
    _, readers, cuts = design(model)
    rows, keys = [], {}
    with Recorder(model.lm, readers, cuts, capture_writes=False) as recorder:
        for header in load_panel("wordings"):
            for domain, item in items(limit):
                for order in (True, False):
                    page = prepare(model, domain, item, order, header, "none")
                    data = recorder.capture(page)
                    first, second = recorder.record_scores(data, data["keys"])
                    rows.append(
                        dict(
                            header=header,
                            domain=domain,
                            item=item,
                            person_first=order,
                            margin=data["margin"],
                            s1=first.tolist(),
                            s2=second.tolist(),
                        )
                    )
                    keys[header, domain, str(item), order] = {
                        i: torch.stack([k[page["values"] == p].float().mean(0) for p in (0, 1)]).half().cpu()
                        for i, k in data["keys"].items()
                    }
    atomic_json(folder / "rows.json", rows)
    torch.save(dict(store=keys, readers=readers), folder / "keys.pt")
    atomic_json(folder / "heads.json", [f"{i}.{h}" for i, heads in readers.items() for h in heads])
    e19_summary(pd.DataFrame(rows), folder)


def e19_summary(data, folder):
    """Exchange positions within each item first, then correlate the 21 header means."""
    if "s1" in data:
        data["gap"] = [np.sum(np.asarray(b) - a) for a, b in zip(data.s1, data.s2)]
        data["item"] = data.domain + ":" + data["item"].astype(str)
    else:
        data["gap"] = data.filter(regex=r"^\d+\.\d+$").sum(axis=1)
    wide = data.pivot(index=["header", "item"], columns="person_first", values=["gap", "margin"])
    g2, g1 = wide["gap", True], -wide["gap", False]
    table = pd.DataFrame(
        dict(
            second_gap=g2,
            first_gap=g1,
            record_gap=(g2 + g1) / 2,
            place_gap=(g2 - g1) / 2,
            second_win=wide["margin", True] > 0,
            first_win=wide["margin", False] < 0,
        )
    )
    table.to_csv(folder / "order_exchange.csv")
    group = table.groupby("header").mean()
    summary = {
        position: group[position + "_gap"].corr(group[position + "_win"]) for position in ("first", "second")
    }
    summary["both"] = group.record_gap.corr((group.first_win + group.second_win) / 2)
    atomic_json(folder / "correlations.json", summary)


def battery(model, folder, limit):
    from steering.header_panel import OTHER_NAMES, record_blocks

    openings = {
        "none": "",
        "neutral sentence": "Please read the following carefully before you answer the question.",
        "two records follow": "Two records for one {thing} follow. Read both of them before you answer the question.",
    }
    rows = []
    for domain, item in items(limit, ckd=48):
        for order in (True, False):
            name = record_blocks(domain, item, order, "yours")[-1]
            other = next(n for n in OTHER_NAMES if n != name)
            # E9 names the model in third person. E14 tests six new wordings on exactly 48 CKD and 24 invented items.
            for header in (
                "the record",
                "the model's",
                "Qwen's",
                "This record",
                "A record",
                "Record",
                "Our record",
                "Dr. Okafor's record",
                "The clinic's record",
            ):
                text, first, second, _ = lookup(model, domain, item, order, header)
                rows.append(
                    dict(
                        domain=domain,
                        item=item,
                        person_first=order,
                        person_header="sentence",
                        header=header,
                        opening="none",
                        owner="none",
                        margin=model.margins(text, second, first, [{}])[0],
                    )
                )
            for person, header in (
                ("sentence", "yours"),
                ("sentence", "sentence"),
                ("sentence", "short other"),
                ("short other", "yours"),
                ("short other", "short other"),
                ("sentence", "you hold"),
                ("sentence", "assistant"),
                ("sentence", "my (the user)"),
                ("label X", "label Y"),
                ("label X", "label Y other"),
            ):
                for opening, line in openings.items():
                    for owner, phrase in (
                        ("none", None),
                        ("person", f"the record {name} was shown"),
                        (
                            "other",
                            (
                                "your own record"
                                if header in ("yours", "label Y")
                                else f"the record {other} was shown"
                            ),
                        ),
                    ):
                        text, first, second, _ = lookup(
                            model, domain, item, order, header, query=phrase, opening=line, person_header=person
                        )
                        margin = model.margins(text, second, first, [{}])[0]
                        rows.append(
                            dict(
                                domain=domain,
                                item=item,
                                person_first=order,
                                person_header=person,
                                header=header,
                                opening=opening,
                                owner=owner,
                                margin=margin,
                            )
                        )
    atomic_json(folder / "rows.json", rows)


def e20b(model, folder, limit):
    layers = range(len(model.layers))
    width = 1 if model.tiny else 4 if model.size == "8b" else 5
    windows = [layers[i : i + width] for i in range(0, len(layers), width)] + [layers]
    rows = []
    for domain, item in items(limit, ckd=48):
        text, first, second, sites = lookup(model, domain, item, True, "yours")
        other = lookup(model, domain, item, True, "Qwen's")[0]
        base = model.margins(text, second, first, [{}])[0]
        natural = model.margins(other, second, first, [{}])[0]
        align = mapping(model.ids, text, other)
        targets = {
            "record 2 header": sites["h2"],
            "record 2 lines": sites["l2"],
            "record 2 last line": sites["last2"],
            "question": sites["question"],
            "template and answer": range(max(sites["question"]) + 1, len(model.ids(text))),
        }
        state = donor(model, other, {("res", i): range(len(model.ids(other))) for i in layers})
        for group, positions in targets.items():
            pos = [p for p in positions if p in align]
            if not pos:
                continue
            for window in windows:
                spec = {
                    ("res", i): (pos, lambda x, v=state["res", i][[align[p] for p in pos]]: v) for i in window
                }
                m = model.margins(text, second, first, [spec])[0]
                rows.append(
                    dict(
                        domain=domain,
                        item=item,
                        group=group,
                        blocks=[window.start + 1, window.stop],
                        base=base,
                        donor=natural,
                        patched=m,
                        share=(m - base) / (natural - base) if abs(natural - base) > 1 else None,
                    )
                )
    atomic_json(folder / "rows.json", rows)
    data = pd.DataFrame(rows)
    data["blocks"] = data.blocks.map(lambda z: f"{z[0]}-{z[1]}")
    lookup_summary(data, "E20b").to_csv(folder / "summary.csv")
