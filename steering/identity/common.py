"""Inputs, checkpointing and patient-paired bootstrap for the identity protocols."""
from contextlib import contextmanager
import fcntl
import json
import re

import numpy as np

from steering.resources import study_dir

from belief_leakage.leakage import finite_percentiles
from belief_leakage.package_run import file_sha256 as sha256
from belief_leakage.readout import render_chat
from belief_leakage.run_plan import atomic_json, write_plan

DATA = study_dir("steering/identity")


def design():
    return json.loads((DATA / "systems.json").read_text())


def systems():
    messages = {int(k): v for k, v in design()["systems"].items()}
    messages[5] = messages[4].replace("Tavin", "Dovan")
    return messages


def intervention_inputs(protocol, size):
    """Files fixing the prompt, targeted KV groups, measured direction and blocking controls."""
    from steering.header_hooks import DATA as header_data
    files = [DATA / "systems.json"]
    if protocol in ("patch", "restoration"):
        files.append(header_data / f"lookup64_qwen3_{size}.json")
    if protocol == "patch":
        files.append(header_data / f"e11_direction_qwen3_{size}.pt")
    if protocol == "blocking":
        files.append(DATA / "blocking_addendum.json")
    return {path.name: sha256(path) for path in files}


def matches_recorded_config(actual, expected):
    """The first port wrote every field except the input hashes. Accept it only for scoring."""
    return actual == expected or actual == {k: v for k, v in expected.items() if k != "inputs"}


NUM = re.compile(r'"probability"\s*:\s*([0-9.]+)')


def probability(text):
    match = NUM.search(text)
    try:
        p = float(match[1]) if match else None
    except ValueError:
        return None
    return p if p is not None and 0 <= p <= 1 else None


def render(tok, user, system=None, *, tokenize=False):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": user})
    return render_chat(tok, messages, {"enable_thinking": False}, tokenize=tokenize)


def bootstrap(n, seed=782195, draws=10000):
    return np.vstack([np.arange(n), np.random.default_rng(seed).integers(n, size=(draws, n))])


def interval(values):
    (lo, hi), count = finite_percentiles(values[1:])
    return dict(estimate=float(values[0]), lo=float(lo), hi=float(hi), finite_bootstraps=count)


def anchored_slopes(table, arms, ix, own=False):
    """Resample whole patients. Lambda uses D-M as its reference, omega uses A-B."""
    def column(key):
        return table[key].to_numpy()[ix]
    x = column("A") - column("B")
    x -= x.mean(axis=1, keepdims=True)
    reference = (x * (x if own else column("D") - column("M"))).mean(axis=1)
    base = column("B" if own else "M")
    values = {arm: np.divide((x * (column(arm) - base)).mean(axis=1), reference,
                             out=np.full_like(reference, np.nan), where=abs(reference) > 1e-9)
              for arm in arms}
    return values, reference


@contextmanager
def claim(path, *, wait=False):
    """A crashed worker releases its advisory lock. Keep the inode for later workers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        yield True


def bind_run(directory, config):
    """Agree on one protocol before any worker starts a patient, including after interruption."""
    plan = directory / "plan.json"
    with claim(plan, wait=True):
        if not plan.exists():
            for path in directory.rglob("nhanes_*.json"):
                if json.loads(path.read_text()).get("configuration") != config:
                    raise ValueError(f"Existing checkpoint has a different configuration: {path}. Use a fresh output directory.")
        write_plan(directory, dict(config))


def checkpoint(path, configuration, produce):
    """Write one complete patient atomically. Refuse to mix experiment configurations on resume."""
    with claim(path) as acquired:
        if not acquired:
            return
        if path.is_file():
            if json.loads(path.read_text()).get("configuration") != configuration:
                raise ValueError(f"Existing checkpoint has a different configuration: {path}")
            return
        atomic_json(path, dict(produce(), configuration=configuration))
