"""Generate the identity-repeat, generic/identity controls, crossed names and facts-with-owners trials."""
import argparse
from functools import lru_cache
import hashlib
from pathlib import Path

import pandas as pd

from steering.header_hooks import REVS, seed
from .common import DATA, bind_run, checkpoint, design, render, sha256, systems

PROB = "probability/normal"
PROTOCOLS = ("repeat", "control", "crossed", "facts", "crossed-own")
FACTS_TAG = "facts-owners-20261129"


def prompt_file(protocol):
    return DATA / ("facts_prompts.parquet" if protocol in ("facts", "crossed-own") else "identity_prompts.parquet")


def replace_header(prompt, header, headers):
    base = headers["qwens"]
    if prompt.count(base) != 1:
        raise ValueError("Expected one Qwen record header")
    return prompt.replace(base, headers[header])


def jobs(protocol, frame):
    """One patient's trials. Seed keys deliberately exclude the header and system."""
    cfg = design()
    headers = cfg["headers"] | {"dovans": cfg["headers"]["tavins"].replace("Tavin", "Dovan")}
    if protocol in ("facts", "crossed-own"):
        for r in frame.itertuples():
            base = dict(pt=r.pt, cell=r.cell, header=r.header, statement=r.statement,
                        question=r.question, role=r.role, field=r.field)
            if protocol == "crossed-own":
                if r.kind == "target" and r.cell == "qwens|none|own":
                    for header, system in (("qwens", 0), ("qwens", 1), ("tavins", 0), ("tavins", 4)):
                        for rep in range(4):
                            yield (dict(base, cell=f"{header}|none|own", header=header, system=system,
                                        method="direct", rep=rep, seed=seed(FACTS_TAG, r.pt, "own", rep)),
                                   replace_header(r.prompt, header, headers), 1100)
            elif r.kind == "readout":
                yield dict(base, prefix=r.prefix, method="readout", rep=0, seed=0), r.prompt, 12
            else:
                anchor = r.kind == "anchor"
                key = ("battery", r.pt, r.role if anchor else "C", PROB)
                if not anchor and r.question == "own":
                    key = (FACTS_TAG, r.pt, "own")
                for rep in range(5 if anchor else 4):
                    yield (dict(base, method="anchor" if anchor else "direct", rep=rep, seed=seed(*key, rep)),
                           r.prompt, 4096 if anchor else 1100)
        return
    if protocol == "repeat":
        trials = ((r, r.header, s) for r in frame.itertuples() for s in (0, 1))
    else:
        cells = ([c for k in ("M_main", "O_ownfirst", "Y_yours") for c in cfg["parts"][k]["cells"]]
                 if protocol == "control" else [(h, s, "person_first") for h in ("tavins", "dovans") for s in (0, 4, 5)])
        ordered = frame.sort_values("item") if protocol == "crossed" else frame
        trials = ((r, h, s) for h, s, o in cells for r in ordered.itertuples()
                  if r.order == o and r.header == ("yours" if h == "yours" else "qwens"))
    for r, h, s in trials:
        prompt = r.prompt if r.header == h else replace_header(r.prompt, h, headers)
        base = dict(pt=r.pt, header=h, system=s, order=r.order, item=r.item)
        for method, count, limit in (("latent", 1, 4096), ("direct", 4 if r.item == PROB else 0, 1100)):
            for rep in range(count):
                yield (dict(base, method=method, rep=rep, seed=seed(cfg["seed_tag"], r.pt, r.item, method, rep)),
                       prompt, limit)


def generator(size):
    from vllm import LLM, SamplingParams, __version__

    config = design()["engine"]
    messages = systems()
    if __version__ != config["vllm"]:
        raise ValueError(f"Frozen runs used vLLM {config['vllm']}, found {__version__}")
    m = LLM(model="Qwen/Qwen3-" + size.upper(), revision=REVS[size], tokenizer_revision=REVS[size],
            max_model_len=8192, max_num_batched_tokens=8192, max_num_seqs=config["max_num_seqs"][size],
            enable_prefix_caching=True, dtype="bfloat16")
    tok = m.get_tokenizer()
    if hashlib.sha256(tok.chat_template.encode()).hexdigest() != config["chat_template_sha256"]:
        raise ValueError("Chat template differs from the frozen identity protocol")

    @lru_cache(maxsize=512)
    def ids(prompt, system, prefix):
        return list(render(tok, prompt, messages[system], tokenize=True)) + tok.encode(prefix, add_special_tokens=False)

    def generate(trials):
        inputs = [{"prompt_token_ids": ids(p, r.get("system", 0), r.get("prefix", ""))} for r, p, _ in trials]
        params = [SamplingParams(temperature=0, max_tokens=n) if r["method"] == "readout" else
                  SamplingParams(temperature=1, top_p=1, top_k=-1, seed=r["seed"], max_tokens=n)
                  for r, _, n in trials]
        results = m.generate(inputs, params, use_tqdm=False)
        return [dict(r, text=x.outputs[0].text, tokens=len(x.outputs[0].token_ids), finish=x.outputs[0].finish_reason)
                for (r, _, _), x in zip(trials, results, strict=True)]
    return generate


def configuration(protocol, size):
    return dict(protocol=protocol, size=size, revision=REVS[size], prompts=sha256(prompt_file(protocol)),
               design=sha256(DATA / "systems.json"), version=1)


def run(protocol, size, output, limit=None):
    cfg = configuration(protocol, size)
    bind_run(output / protocol / size, cfg)
    path = prompt_file(protocol)
    generate = None

    def patient(frame):
        nonlocal generate
        if generate is None:
            generate = generator(size)
        return {"rows": generate(list(jobs(protocol, frame)))}
    for pt, frame in list(pd.read_parquet(path).groupby("pt", sort=False))[:limit]:
        checkpoint(output / protocol / size / (pt + ".json"), cfg, lambda: patient(frame))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("protocol", choices=PROTOCOLS)
    p.add_argument("size", choices=("8b", "14b"))
    p.add_argument("output", type=Path)
    p.add_argument("--patients", type=int)
    a = p.parse_args()
    run(a.protocol, a.size, a.output, a.patients)
