"""Interventions on fitted head sets, early token routes and the first read of the records."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from belief_leakage import binding
from steering import circuit, program, prompts
from steering.results import read_rows, write_rows
from steering.run import held_out_patients
from steering.engine import Edit


def stage_closed(engine, d: Path, cfg: dict, cases: pd.Series, load_vectors) -> None:
    cc, kc = cfg["circuit"], cfg["circuit_closed"]
    V = load_vectors(d, engine.device)
    sel = json.loads((d / "circuit" / "selection.json").read_text())
    rng = np.random.default_rng(int(cc["seed"]) + 21)
    every = [(l, h) for l in range(engine.n_layers) for h in range(engine.n_heads)]

    def rest(heads):
        s = set(heads)
        return [x for x in every if x not in s]
    sets = {}
    for k in kc["ks"]:
        top = [tuple(x) for x in sel["query"][: int(k)]]
        sets[(int(k), "top")] = top
        for i in range(int(kc["randoms"])):
            sets[(int(k), f"random{i}")] = circuit.random_like(top, engine.n_heads, rng)
    own = {key: engine.head_dims(hs) for key, hs in sets.items()}
    others = {key: engine.head_dims(rest(hs)) for key, hs in sets.items()}
    K = int(kc["leave_one_out"])
    top = sets[(K, "top")]
    loo = {h: engine.head_dims(rest([x for x in top if x != h])) for h in top}
    bands = {name: engine.head_dims(rest([x for x in top if not lo <= x[0] <= hi])) for name, lo, hi in kc["bands"]}
    # the top heads and every head of one band of blocks left to compute (which added heads lower the share kept)
    plus = {name: engine.head_dims(rest(top + [x for x in every if lo <= x[0] <= hi])) for name, lo, hi in kc.get("plus_bands", [])}
    out = d / "circuit_closed"
    out.mkdir(exist_ok=True)
    (out / "sets.json").write_text(json.dumps({f"{k}|{n}": v for (k, n), v in sets.items()}))
    for n, case in enumerate(c for c in held_out_patients(cases, cfg, kc) if not (out / "rows" / f"{c}.parquet").exists()):
        t0, rows = time.time(), []
        for arm, order, pair in circuit.pairs_of(engine, circuit.case_cells(case, cases, cfg), int(cc["fields"])):
            meta = dict(case_id=case, arm=arm, block_order=order, field=pair["code"])
            runs = circuit.lookup_runs(engine, V, arm, pair, float(cc["alpha"]))
            items = []
            for c in circuit.counterfactuals(pair, runs):
                tag = c.margins()
                pos = c.positions
                zd, zb = c.donor_head_out(), c.base_head_out(pair["n_ctx"])
                zm = (zd + zb) / 2
                items.append(dict(tag, kind="free", fill="mean", k=0, set="none", zpatch=[(pos, zm, None)]))
                for (k, name), cols in others.items():
                    for fill, z in (("donor", zd), ("mean", zm)):     # every head outside the set; the set computes
                        items.append(dict(tag, kind="free", fill=fill, k=k, set=name, zpatch=[(pos, z, cols)]))
                    # Frozen-output control: the set held at the outputs of its own unpatched run
                    items.append(dict(tag, kind="frozen", fill="donor", k=k, set=name,
                                      zpatch=[(pos, zd, None), (pos, zb, own[(k, name)])]))
                if c.kind == "query":
                    items += [dict(tag, kind="leave_one_out", fill="donor", k=K, set=f"{h[0]}.{h[1]}", zpatch=[(pos, zd, cols)])
                              for h, cols in loo.items()]
                    items += [dict(tag, kind="band_out", fill="donor", k=K, set=name, zpatch=[(pos, zd, cols)])
                              for name, cols in bands.items()]
                    for name, cols in plus.items():
                        for fill, z in (("donor", zd), ("mean", zm)):
                            items.append(dict(tag, kind="plus_band", fill=fill, k=K, set=name, zpatch=[(pos, z, cols)] if cols else []))
            got = circuit.run_items(engine, pair, items, int(cc["batch"]))
            rows += [dict(meta, cf=it["cf"], query=it["query"], base=it["base"], donor=it["donor"], patched=v, kind=it["kind"],
                          fill=it["fill"], k=it["k"], set=it["set"]) for it, v in zip(items, got)]
            del runs, items
        write_rows(out / "rows" / f"{case}.parquet", rows)
        print(f"[circuit closed] {n + 1} patients, {len(rows)} patched runs, {time.time() - t0:.1f}s", flush=True)


def closed_tables(d: Path, cfg: dict, draws: int = 1000) -> dict:
    raw = read_rows(d / "circuit_closed" / "rows")
    if raw.empty:
        return {}
    e = circuit.effects(raw, cfg["circuit"]["min_gap"])
    e["kept"] = 1 - e.effect
    e["right"] = np.where(e["query"] == "person", 1.0, -1.0) * e.patched > 0
    e["which"] = np.where(e.set.str.startswith("random"), "random", e.set)
    rng, rows = np.random.default_rng(0), []
    main = e[e.kind.isin(["free", "frozen"])]
    for key, g in main.groupby(["cf", "kind", "fill", "k", "which"]):
        per = g.groupby("case_id").kept.mean()
        boot = [per.sample(len(per), replace=True, random_state=int(rng.integers(1 << 31))).mean() for _ in range(draws)]
        rows.append(dict(zip(["cf", "kind", "fill", "k", "set"], key), kept=g.kept.mean(), lo=np.percentile(boot, 2.5),
                         hi=np.percentile(boot, 97.5), right=g.right.mean(), lookups=g.drop_duplicates(
                             ["case_id", "arm", "block_order", "field", "query"]).shape[0]))
    out = {"closed": pd.DataFrame(rows)}
    K = int(cfg["circuit_closed"]["leave_one_out"])
    key = ["case_id", "arm", "block_order", "field", "query"]
    full = e[(e.cf == "query") & (e.kind == "free") & (e.fill == "donor") & (e.k == K) & (e.set == "top")].set_index(key).kept
    part = e[(e.cf == "query") & e.kind.isin(["leave_one_out", "band_out"])].copy()
    part["loss"] = full.reindex(pd.MultiIndex.from_frame(part[key])).to_numpy() - part.kept.to_numpy()
    out["closed_minimal"] = part.groupby(["kind", "set"]).agg(loss=("loss", "mean"), kept=("kept", "mean"),
                                                                 right=("right", "mean")).reset_index().sort_values("loss", ascending=False)
    pb = e[(e.cf == "query") & (e.kind == "plus_band")]
    if not pb.empty:
        out["closed_plus_bands"] = pb.groupby(["fill", "set"]).agg(kept=("kept", "mean"), right=("right", "mean")).reset_index()
    return out


ROUTES = {   # name -> (which tokens read, what they are barred from)
    "owner: the phrase reads the headers": ("phrase", "headers"),
    "place: the tokens after the phrase read the phrase": ("after", "phrase"),
    "place: the tokens after the phrase read the field lines": ("after", "lines"),
    "tag: the second record reads the first record's lines": ("second record", "first lines"),
}


def stage_sufficient(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """For each route, every head of the route's blocks is barred from the route's keys; then single heads are let
    through. Fit patients: each head let through alone, scored by the share of the damage it undoes. Held-out
    patients: the top k heads let through together (every other head of the blocks still barred), random sets with
    the same heads per block let through, and the top k barred alone."""
    import json
    sc, cc = cfg["circuit_sufficient"], cfg["circuit"]
    out = d / "circuit_sufficient"
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(int(cc["seed"]) + 41)

    def cases_of(case, route):
        """Lookups of a patient for a route: (ids, splits, right token, other token, keys, meta)."""
        readers, what = ROUTES[route]
        if readers == "second record":
            for item in program.ckd_items(case, cases, cfg):
                enc = program.encode(engine, item)
                if enc is None:
                    continue
                lay = enc["lays"][("asked", item.owners[0])]
                b1, b2 = lay.blocks
                for place, word in enumerate(("first", "second")):
                    text = item.records + "\n\n" + program.ask(f"the {word} record above", item.fields[0])
                    pl = prompts.layout(engine.tok, text, engine.kw, prefix="", owners=item.owners)
                    if pl.n_ctx != enc["n_ctx"] or pl.ids[:pl.n_ctx] != lay.ids[:lay.n_ctx]:
                        continue
                    right, other = item.owners[place], item.owners[1 - place]
                    yield dict(ids=pl.ids + enc["prefix"], a=b2.header[0], b=enc["n_ctx"], tr=enc["tok"][right], to=enc["tok"][other],
                               keys=b1.line_tokens_all(), cell=item.cell, asked=word)
        else:
            for arm, order, pair in circuit.pairs_of(engine, circuit.case_cells(case, cases, cfg), int(cc["fields"])):
                for query in prompts.QUERIES:
                    one = pair["queries"][query]
                    ids, lay, cut, n_ctx = one["ids"], one["lay"], one["cut"], pair["n_ctx"]
                    tr, to = (pair["tp"], pair["to"]) if query == "person" else (pair["to"], pair["tp"])
                    keys = {"headers": [t for b in lay.blocks for t in b.header + b.extra], "phrase": list(range(pair["start"], cut)),
                            "lines": lay.line_tokens()}[what]
                    a, b = (n_ctx, cut) if readers == "phrase" else (cut, len(ids))
                    yield dict(ids=ids, a=a, b=b, tr=tr, to=to, keys=keys, cell=f"{arm}|{order}", asked=query)

    def run(lk, specs):
        """The margin for the right record with each spec in force for the tokens a..b only."""
        ids, a, b = lk["ids"], lk["a"], lk["b"]
        _, s1, _ = engine.run([ids[:a]])

        def go(part):
            k = len(part)
            if b < len(ids):
                _, s2, _ = engine.run([ids[a:b]] * k, state=s1.select([0] * k), knock=part)
                lg, _, _ = engine.run([ids[b:]] * k, state=s2, keep=False)
            else:
                lg, _, _ = engine.run([ids[a:]] * k, state=s1.select([0] * k), keep=False, knock=part)
            return (lg[:, lk["tr"]] - lg[:, lk["to"]]).tolist()
        return engine._halving(specs, int(sc["batch"]), go)

    for route, (lo, hi) in sc["routes"].items():
        tag = route.split(":")[0] + "_" + ROUTES[route][0].split()[0] + "_" + ROUTES[route][1].split()[0]
        layers = list(range(int(lo) - 1, int(hi)))
        heads = [(l, h) for l in layers for h in range(engine.n_heads)]

        def all_but(keep, keys):
            keep = set(keep)
            return {l: ([h for h in range(engine.n_heads) if (l, h) not in keep], keys) for l in layers}
        sel = out / f"selection_{tag}_{lo}_{hi}.json"
        scan = {k: sc.get(k, d) for k, d in (("scan_patients", None), ("min_damage", None), ("fit_split", "fit"))}
        scan_path = sel.with_name(sel.stem + "_scan.json")
        if sel.exists():
            if scan_path.exists():
                if json.loads(scan_path.read_text()) != json.loads(json.dumps(scan)):
                    raise ValueError(f"{sel} was ranked with other scan settings ({scan_path.read_text()}); "
                                     "use another run directory or remove the ranking")
            else:
                print(f"[sufficient] {sel.name} has no recorded scan settings; assuming {scan}", flush=True)
        else:
            rows, t0 = [], time.time()
            for case in sorted(cases.index[cases == sc.get("fit_split", "fit")])[: int(sc["scan_patients"])]:
                for lk in cases_of(case, route):
                    clean, barred = run(lk, [None, all_but([], lk["keys"])])
                    if clean <= 0 or clean - barred < float(sc["min_damage"]):
                        continue
                    got = run(lk, [all_but([x], lk["keys"]) for x in heads])
                    rows += [dict(layer=l, head=h, undone=(v - barred) / (clean - barred)) for (l, h), v in zip(heads, got)]
            score = pd.DataFrame(rows, columns=["layer", "head", "undone"]).groupby(["layer", "head"]).undone.mean().sort_values(ascending=False)
            sel.write_text(json.dumps([[int(l), int(h), float(v)] for (l, h), v in score.items()]))
            scan_path.write_text(json.dumps(scan))
            print(f"[sufficient] {route}: scan {len(rows)} runs, {time.time() - t0:.1f}s; top "
                  f"{[(int(l), int(h), round(float(v), 3)) for (l, h), v in score.head(8).items()]}", flush=True)
        ranked = [(int(l), int(h)) for l, h, _ in json.loads(sel.read_text())]
        sets = {}
        for k in sc["ks"]:
            top = ranked[: int(k)]
            sets[(int(k), "top")] = top
            for i in range(int(sc["randoms"])):
                sets[(int(k), f"random{i}")] = circuit.random_like(top, engine.n_heads, rng)
        path = out / "rows" / f"{tag}_{lo}_{hi}.parquet"
        if path.exists():
            continue
        rows = []
        for case in held_out_patients(cases, cfg, sc):
            for lk in cases_of(case, route):
                specs = [None, all_but([], lk["keys"])] + [all_but(hs, lk["keys"]) for hs in sets.values()] + \
                        [circuit.knock_of(hs, lk["keys"]) for (k, name), hs in sets.items() if name == "top"]
                got = run(lk, specs)
                meta = dict(route=route, blocks=f"{lo}-{hi}", case_id=case, cell=lk["cell"], asked=lk["asked"], clean=got[0], barred=got[1])
                names = [(k, name, "let through") for k, name in sets] + [(k, name, "barred alone") for k, name in sets if name == "top"]
                rows += [dict(meta, k=k, set=name, mode=mode, margin=v) for (k, name, mode), v in zip(names, got[2:])]
        write_rows(path, rows)
        print(f"[sufficient] {route}: {len(rows)} runs", flush=True)


def sufficient_tables(d: Path) -> dict:
    r = read_rows(d / "circuit_sufficient" / "rows")
    if r.empty:
        return {}
    r = r[r.clean > 0].copy()
    r["right"] = r.margin > 0
    r["undone"] = (r.margin - r.barred) / (r.clean - r.barred).where((r.clean - r.barred).abs() > 1, np.nan)
    r["which"] = np.where(r.set.str.startswith("random"), "random", r.set)
    base = r.drop_duplicates(["route", "blocks", "case_id", "cell", "asked"]).groupby(["route", "blocks"]).agg(
        lookups=("clean", "size"), right_when_all_barred=("barred", lambda v: (v > 0).mean())).reset_index()
    t = r.groupby(["route", "blocks", "mode", "k", "which"]).agg(right=("right", "mean"), damage_undone=("undone", "mean")).reset_index()
    return {"sufficient": t, "sufficient_base": base}


def values_exchanged(prompt: str, code: str) -> str | None:
    """The prompt with the two records' lines for one field exchanged (each record then holds the other's value for
    it); None unless both records hold the field."""
    p = binding.parse(prompt)
    at = [next((i for i, ln in enumerate(lines) if (m := binding.FACT.match(ln)) and m.group(2) == code), None) for _, lines in p.blocks]
    if len(p.blocks) != 2 or None in at:
        return None
    (o1, l1), (o2, l2) = p.blocks
    l1, l2 = list(l1), list(l2)
    l1[at[0]], l2[at[1]] = l2[at[1]], l1[at[0]]
    p.blocks = [(o1, l1), (o2, l2)]
    return binding.render(p)


def merge_knock(*specs) -> dict | None:
    """Knockouts joined ({block: (heads, keys)}); a block named twice gets the union of heads and of keys."""
    out = {}
    for spec in specs:
        for layer, (heads, keys) in (spec or {}).items():
            if layer in out:
                out[layer] = (sorted(set(out[layer][0]) | set(heads)), sorted(set(out[layer][1]) | set(keys)))
            else:
                out[layer] = (list(heads), list(keys))
    return out or None


def token_groups(pair: dict, query: str) -> dict:
    """The question's token groups as positions: the owner phrase, then the groups of the tokens after it."""
    one = pair["queries"][query]
    out = {"phrase": list(range(pair["start"], one["cut"]))}
    out |= {g: [one["cut"] + j for j in js] for g, js in pair["groups"].items() if js}
    return out


def run_rows(engine, pair: dict, query: str, first, items: list[dict], batch: int) -> list[float]:
    """The logit difference of each item. An item may carry ``resid`` (edits of the question's tokens), ``knock``
    (in force at every token from the question on) and ``extra`` with ``span`` = (first, last + 1): a second knockout
    in force only at the tokens of the span."""
    ids, n_ctx = pair["queries"][query]["ids"], pair["n_ctx"]
    out, by = [None] * len(items), {}
    for i, it in enumerate(items):
        by.setdefault(tuple(it["span"]) if it.get("span") else None, []).append(i)
    for span, idxs in by.items():
        cuts = sorted({n_ctx, len(ids)} | (set(span) if span else set()))

        def go(part):
            state, lg = first.select([0] * len(part)), None
            for a, b in zip(cuts[:-1], cuts[1:]):
                inside = span is not None and span[0] <= a and b <= span[1]
                knock = [merge_knock(items[i].get("knock"), items[i].get("extra") if inside else None) for i in part]
                lg, state, _ = engine.run([ids[a:b]] * len(part), state=state, keep=b < len(ids), edits=[items[i].get("resid") or [] for i in part],
                                     knock=knock if any(knock) else None)
            return (lg[:, pair["tp"]] - lg[:, pair["to"]]).tolist()
        for i, v in zip(idxs, engine._halving(idxs, batch, go)):
            out[i] = v
    return out


def stage_live_early(engine, d: Path, cfg: dict, cases: pd.Series) -> None:
    """With every token from the question on barred from the records in the blocks from ``late_from`` on (the readers'
    blocks), most lookups are still right: something read the answer earlier. Under that barring: (a) the residual
    stream of one token group after one earlier block from the two donors of ``stage_live_trace``; (b) one token group
    at a time barred, in the early blocks, from the records or from the asked field's lines; (c) one head of the early
    blocks at a time barred from the asked field's lines at every token."""
    tc, cc = cfg["circuit_live_early"], cfg["circuit"]
    out = d / tc.get("folder", "circuit_live_early")
    b0, (e0, e1) = int(tc["late_from"]), (int(x) for x in tc["early"])           # blocks counted from 1
    blocks = list(range(int(tc["patch_from"]), b0))
    batch, every = int(tc.get("batch", 96)), list(range(engine.n_heads))
    # ``split``: patients of that half (the fit half, to rank heads away from the test patients); ``scan_only``: the head scan alone
    held = held_out_patients(cases, cfg, tc) if not tc.get("split") else \
        sorted(cases.index[cases == tc["split"]])[int(tc.get("offset", 0)): int(tc.get("offset", 0)) + int(tc["patients"])]
    for pi, case in enumerate(c for c in held if not (out / "rows" / f"{c}.parquet").exists()):
        t0, rows = time.time(), []
        cells = circuit.case_cells(case, cases, cfg)
        for arm, order, pair in circuit.pairs_of(engine, cells, int(cc["fields"])):
            code, n_ctx = pair["code"], pair["n_ctx"]
            prompt = cells[(arm, order)]
            values = next(((pv, ov) for c, pv, ov in prompts.diff_fields(prompt) if c == code), None)
            pages = {} if tc.get("scan_only") else {
                "the two values exchanged": (values_exchanged(prompt, code), values[::-1]),
                "the other page order": (cells.get((arm, "own_first" if order == "person_first" else "person_first")), values)}
            for query in prompts.QUERIES:
                other = "own" if query == "person" else "person"
                ids, lay = pair["queries"][query]["ids"], pair["queries"][query]["lay"]
                s = circuit.sign(query)
                rec = [t for b in lay.blocks for t in b.header + b.line_tokens_all() + b.extra]
                line = [t for b in lay.blocks for t in b.lines[code].tokens]
                late = circuit.window_spec(engine, b0, engine.n_layers, rec)
                _, first, _ = engine.run([ids[:n_ctx]])
                base, base_late = run_rows(engine, pair, query, first, [dict(), dict(knock=late)], batch)
                flip, flip_late = run_rows(engine, pair, other, first, [dict(), dict(knock=late)], batch)
                gap = cc["min_gap"]
                if abs(base - flip) < 1e-9 or (gap is not None and not (s * base > 0 and s * flip < 0 and s * (base - flip) >= gap)):
                    continue
                meta = dict(case_id=case, arm=arm, block_order=order, field=code, query=query, asked_place=lay.block(query).slot,
                            base=base, flipped=flip, base_late=base_late, flipped_late=flip_late)
                rows.append(dict(meta, kind="late reads barred", patched=base_late))
                groups = token_groups(pair, query)
                items = []
                for donor, (page, vals) in pages.items():
                    dpair = circuit.lookup_pair(engine, page, code, *vals) if page is not None else None
                    if dpair is None or dpair["n_ctx"] != n_ctx or dpair["queries"][query]["ids"][n_ctx:] != ids[n_ctx:]:
                        continue
                    dids = dpair["queries"][query]["ids"]
                    drun = circuit.unpatched_run(engine, dids, n_ctx, pair["tp"], pair["to"])
                    _, dfirst, _ = engine.run([dids[:n_ctx]])
                    # the donor's own answer under the same barring (in the donor pair's token roles; see live_early_tables)
                    dlate = run_rows(engine, dpair, query, dfirst, [dict(knock=late)], batch)[0]
                    items += [dict(kind="patch", donor=donor, donor_late=dlate, group=g, block=b, knock=late,
                                   resid=[Edit("set", pos, drun.resid[:, [p - n_ctx for p in pos]], layers=(b, b))])
                              for g, pos in groups.items() for b in blocks]
                for kname, ks in (() if tc.get("scan_only") else (("the records", rec), ("the asked field's lines", line))):
                    extra = circuit.window_spec(engine, e0, e1, ks)
                    items += [dict(kind="group barred", keys=kname, group=g, knock=late, extra=extra, span=(min(pos), max(pos) + 1)) for g, pos in groups.items()]
                    items.append(dict(kind="group barred", keys=kname, group="every token", knock=merge_knock(late, extra)))
                if tc.get("heads", True):
                    items += [dict(kind="head barred", layer=l, head=h, knock=merge_knock(late, {l: ([h], line)})) for l in range(e0 - 1, e1) for h in every]
                got = run_rows(engine, pair, query, first, items, batch)
                rows += [dict(meta, patched=v, **{k: it[k] for k in ("kind", "donor", "donor_late", "group", "block", "keys", "layer", "head") if k in it})
                         for it, v in zip(items, got)]
        write_rows(out / "rows" / f"{case}.parquet", rows)
        print(f"[live early] {pi + 1} patients, {len(rows)} runs, {time.time() - t0:.1f}s", flush=True)


def live_early_tables(d: Path, folder: str = "circuit_live_early") -> dict:
    """Under the late barring: the share of lookups still right; per token group and block, the share of the way to the
    donor's answer (values exchanged: the donor's own margin under the barring; other page order: the other question's);
    per token group barred in the early blocks, the share still right; per head, the margin lost and the share still right."""
    r = read_rows(d / folder / "rows")
    if r.empty:
        return {}
    s = np.where(r["query"] == "person", 1.0, -1.0)
    r["right"] = s * r.patched > 0
    r["margin"] = s * r.patched
    out = {"live_early_base": pd.DataFrame([dict(lookups=int((r.kind == "late reads barred").sum()),
                                                 right_with_late_reads_barred=float(r[r.kind == "late reads barred"].right.mean()),
                                                 margin_unbarred=float((s * r.base)[r.kind == "late reads barred"].mean()),
                                                 margin_with_late_reads_barred=float(r[r.kind == "late reads barred"].margin.mean()))])}
    p = r[r.kind == "patch"].copy()
    if len(p):
        # donor_late was recorded with the donor page's own token roles, which the exchange of the values swaps: on the
        # lookup's own roles it is the negative
        ref = np.where(p.donor == "the two values exchanged", -p.donor_late, p.flipped_late)
        p["effect"] = (p.base_late - p.patched) / (p.base_late - ref)
        p = p[np.abs(p.base_late - ref) > 2.0]          # lookups in which the barred run and its reference differ at all
        out["live_early_patch"] = p.groupby(["donor", "group", "block"], sort=False).agg(lookups=("effect", "size"), effect=("effect", "mean"),
                                                                                          flipped=("right", lambda x: 1 - x.mean())).reset_index()
    g = r[r.kind == "group barred"]
    if len(g):
        out["live_early_groups"] = g.groupby(["keys", "group"], sort=False).agg(lookups=("right", "size"), still_right=("right", "mean"),
                                                                              margin=("margin", "mean")).reset_index()
    h = r[r.kind == "head barred"].copy()
    if len(h):
        h["lost"] = s[h.index] * (h.base_late - h.patched)
        out["live_early_heads"] = h.groupby(["layer", "head"]).agg(lookups=("lost", "size"), margin_lost=("lost", "mean"), still_right=("right", "mean")
                                                                    ).reset_index().sort_values("margin_lost", ascending=False)
    return out
