"""Direct and latent header readouts on the frozen Study 2 cohort."""

import numpy as np
import pandas as pd

from belief_leakage import binding
from belief_leakage import binding_analysis as analysis
from belief_leakage import config, run_generation, run_plan
from steering.header_hooks import DATA
from steering.header_panel import cohort, load_panel

HEADERS = {"yours": "yours", "the_record": "the record", "the_models": "the model's", "qwens": "Qwen's"}
ARM = "false_neutral"


def header_prompt(prompt, order, header):
    base = binding.transform(prompt, ARM, order, "C")
    if base.count(binding.OWN_HEAD) != 1:
        raise ValueError("Expected one model record in the Study 2 page")
    return base.replace(binding.OWN_HEAD, load_panel("wordings")[HEADERS[header]].format(thing="patient"))


def trials(model, cases):
    frame = binding.release_frame(cases)
    frame = frame.loc[
        (frame.condition == binding.source_condition(ARM, "C"))
        & (frame.replicate == 0)
        & ~frame.question_id.isin(["check", "role_check"])
    ]
    for _, group in frame.sort_values(["case_id", "output"]).groupby("case_id"):
        for order in binding.ORDERS:
            for row in group.itertuples():
                for header in HEADERS:
                    prompt = header_prompt(row.prompt, order, header)
                    cond = f"e17_v1__{header}__{order}__C"
                    trial = dict(
                        model=model,
                        case_id=row.case_id,
                        arm="e17_" + header,
                        block_order=order,
                        role="C",
                        replicate=0,
                        sample=0,
                        output=row.output,
                        header=header,
                    )
                    yield trial, run_generation.Item(model, row.case_id, cond, row.output, 0, prompt)


def generate(size, folder, limit):
    model = "qwen3_" + size
    run_plan.install_config(folder, (DATA / "study2_config.yaml").read_bytes())
    jobs = list(trials(model, cohort(limit=48)[:limit]))
    items = [item for _, item in jobs]
    run_generation.run(items, label=f"{model}/e17")
    if run_generation.pending(items):
        raise RuntimeError("E17 generation incomplete")
    cache = run_generation.Cache(model, config.CACHE)
    rows = []
    for trial, item in jobs:
        record = cache.get(item.key)
        if record["prompt_sha"] != item.prompt_sha or record["settings_sha"] != run_generation.settings_signature(
            model, item.dataset
        ):
            raise ValueError(f"E17 response provenance mismatch: {item.key}")
        res = run_plan.score(item, record, trial)
        rows.append(
            trial
            | dict(item_key=item.key, status=res.status, value=res.value if res.status == "parsed" else np.nan)
        )
    pd.DataFrame(rows).to_parquet(folder / "responses.parquet", index=False)


def latent(size, folder, study):
    model = "qwen3_" + size
    run_plan.install_config(folder, (DATA / "study2_config.yaml").read_bytes())
    native = pd.read_parquet(study or DATA / f"e17_fit_{size}.parquet")
    arms = ["partial_original", "false_verified", "false_neutral", "false_labelled"]
    if not set(arms) <= set(native.arm):
        raise ValueError("E17 requires the four native Study 2 arms")
    plan = {"spec": {"latent_arms": arms}}
    generated = folder / "responses.parquet"
    new = pd.read_parquet(generated if generated.exists() else DATA / f"e17_heldout_{size}.parquet")
    source = (
        study.parent / "analysis" / model / "beliefs_latent.parquet"
        if study
        else DATA / f"latent_study_{size}.parquet"
    )
    saved = pd.read_parquet(source)
    person = analysis.latent_beliefs(native, plan, model, heldout=new, families=("person",))
    result = pd.concat([person, saved[saved.role.isin(["A", "B"])]], ignore_index=True)
    extra = result.arm.str.startswith("e17_")
    result[extra].to_parquet(folder / "beliefs_latent_new.parquet", index=False)
    result[~extra].to_parquet(folder / "beliefs_latent_study.parquet", index=False)
    lambdas(result[~extra], result[extra], cohort(limit=48)).to_csv(folder / "lambda.csv", index=False)


def lambdas(study, new, cases, resamples=2000, seed=20261129):
    """Change only C in the native cell; resample patients jointly across orders and arms."""
    base = analysis.wide_frame(study)
    frame = base.loc[base.index.intersection(cases)].copy()
    for (arm, order), g in new.groupby(["arm", "block_order"]):
        g = g.set_index("case_id")
        frame[f"{arm}|{order}|C"] = g.value
        frame[f"{arm}|{order}|C:cal"] = g.value_calibrated
    arrays = {k: frame[k].to_numpy(float) for k in frame}
    arms = [ARM] + ["e17_" + h for h in HEADERS if "e17_" + h in set(new.arm)]

    def stats(ix):
        result = {}
        for arm in arms:
            data = {k: v[ix] for k, v in arrays.items()}
            if arm != ARM:
                for order in binding.ORDERS:
                    for suffix in ("", ":cal"):
                        data[f"{ARM}|{order}|C{suffix}"] = data[f"{arm}|{order}|C{suffix}"]
            for (_, order, _), values in analysis.cell_statistics(data, [ARM], False).items():
                result[arm, order] = values
        return result

    rng = np.random.default_rng(seed)
    point = stats(np.arange(len(frame)))
    draws = [stats(rng.integers(len(frame), size=len(frame))) for _ in range(resamples)]
    rows = []
    for key, v in point.items():
        arm, order = key
        sample = [d[key]["lambda"] for d in draws if key in d]
        lo, hi = np.nanpercentile(sample, [2.5, 97.5]) if sample else (np.nan, np.nan)
        rows.append(
            dict(
                cell="study false_neutral" if arm == ARM else arm.replace("e17_", "e17 ", 1),
                order=order,
                lam=v["lambda"],
                ci_low=lo,
                ci_high=hi,
                beta_C=v["beta_C"],
                beta_D=v["beta_D"],
                n=v["n"],
            )
        )
    return pd.DataFrame(rows).round(3)
