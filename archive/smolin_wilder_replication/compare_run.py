"""Optional upstream-paper comparison for a leakage run requested with --paper."""
import hashlib
import os
import sys
import tarfile
from pathlib import Path

from belief_leakage.package_run import file_sha256 as sha256

ROOT = Path(__file__).resolve().parents[2]
ZENODO_RECORD = "23350428"
ZENODO_FILE = "llm_beliefs_replication_results.tar.gz"


def md5sum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def fetch_paper_data(run) -> None:
    release = ROOT / "data" / "release"
    if not (release / "MANIFEST.sha256").exists():
        import requests

        meta = requests.get(f"https://zenodo.org/api/records/{ZENODO_RECORD}", timeout=60).json()
        entry = next(f for f in meta["files"] if f["key"] == ZENODO_FILE)
        expected = entry["checksum"].split(":")[1]
        target = ROOT / "data" / "downloads" / ZENODO_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        md5 = md5sum(target) if target.exists() else None
        if md5 != expected:
            from tqdm import tqdm

            run.log(f"downloading the results bundle ({entry['size'] / 1e6:.0f} MB) from Zenodo")
            with requests.get(entry["links"]["self"], stream=True, timeout=600) as r, \
                    tqdm(total=entry["size"], unit="B", unit_scale=True, desc="Zenodo bundle",
                         mininterval=float(run.env["SO_PROGRESS_INTERVAL"])) as bar:
                r.raise_for_status()
                with target.open("wb") as handle:
                    for chunk in r.iter_content(1 << 20):
                        handle.write(chunk)
                        bar.update(len(chunk))
            md5 = md5sum(target)
        if md5 != expected:
            raise RuntimeError(f"Zenodo bundle MD5 {md5} does not match {entry['checksum']}")
        with tarfile.open(target) as archive:
            archive.extractall(ROOT, filter="data")
        run.manifest["zenodo"] = {"record": ZENODO_RECORD, "file": ZENODO_FILE, "md5": md5}
    run.sh([sys.executable, "-m", "archive.smolin_wilder_replication.release", "verify"], "fetch_data")
    run.manifest["release_manifest_sha256"] = sha256(release / "MANIFEST.sha256")


def compare(run) -> None:
    env = dict(run.env, LB_BUILD_DIR=str(run.dir / "paper"), PYTHON=sys.executable,
               WORKERS=str(max(1, min(8, (os.cpu_count() or 2) - 1))))
    run.sh(["bash", "archive/smolin_wilder_replication/reproduce.sh", "analysis"], "paper", env=env, echo=True)
    import pandas as pd

    ref = pd.read_csv(ROOT / "archive" / "smolin_wilder_replication" / "baseline_ckd.csv")
    new = pd.read_csv(run.dir / "paper" / "evaluation" / "reciprocal" / "model_summary.csv")
    merged = ref.merge(new[new.domain == "ckd"], on=["model_key", "condition"], suffixes=("_paper", "_rerun"))
    summary = {}
    for metric in [c for c in ref.columns if c.startswith(("mean_c_index", "pooled_r2"))]:
        diff = (merged[f"{metric}_paper"] - merged[f"{metric}_rerun"]).abs()
        merged[f"{metric}_absdiff"] = diff
        summary[metric] = {"max_abs_diff": float(diff.max()), "exact_rows": int((diff < 1e-12).sum()),
                           "rows": int(len(diff))}
    merged.to_csv(run.dir / "record" / "paper_baseline_comparison.csv", index=False)
    run.manifest["paper_reproduction"] = summary
