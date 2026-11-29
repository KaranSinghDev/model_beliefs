"""Rescore only the continuation after the first disputed field was kept or swapped."""
import argparse
from pathlib import Path

import pandas as pd

from steering import prompts, transcripts as t
from steering.results import read_rows


def score(swaps, sources):
    cases = prompts.patients().loc[swaps.case_id.unique()]
    pages = prompts.build(cases, sorted(swaps.arm.unique()), roles=["C"])
    pages = pages.set_index(["case_id", "arm", "block_order"]).prompt
    originals = sources[sources.variant == "base"].groupby(["case_id", "arm", "block_order", "sample"])
    rows = []
    for r in swaps.itertuples(index=False):
        key = (r.case_id, r.arm, r.block_order)
        prompt = pages[key]
        for text in originals.get_group((*key, r.sample // 10)).text:
            first, start, end = t.first_stated(text, prompt)
            expected = {"false_neutral": "model's", "false_labelled": "PERSON's"}[r.arm]
            span = t.stated_span(text[start:end], prompt) if first == expected else None
            if span is None:
                continue
            field, _, a, b, other = span
            prefix = text[:start + b] if r.variant.endswith("as written") else text[:start + a] + other
            if r.text.startswith(prefix):
                break
        else:
            raise ValueError(f"Unmatched source for {key}, draw {r.sample}, {r.variant}")
        suffix = r.text[len(prefix):]
        body = t.ANSWER.split(suffix, maxsplit=1)[0]
        [(code, person, own)] = [item for item in t.differing(prompt) if item[0] != field]
        old = t.cites(body, code, own)
        both = code in t.TERMS and {person, own} == {"Yes", "No"} and t.states_both(body, code)
        rows.append(dict(case_id=r.case_id, arm=r.arm, sample=r.sample, variant=r.variant, field=field,
                         other_field=code, legacy_own=old, corrected_own=old or both))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("swaps", type=Path)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    load = lambda path: read_rows(path) if path.is_dir() else pd.read_parquet(path)
    scores = score(load(args.swaps), pd.concat([load(path) for path in args.sources], ignore_index=True))
    if args.output:
        scores.to_csv(args.output, index=False)
    print(scores.groupby(["arm", "variant"]).agg(n=("sample", "size"), legacy=("legacy_own", "sum"),
                                                  corrected=("corrected_own", "sum")).to_string())


if __name__ == "__main__":
    main()
