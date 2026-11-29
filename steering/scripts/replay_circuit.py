"""Replay a local circuit archive and compare its tables with the accompanying manifest."""
import argparse
import hashlib
import json
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

from steering import analysis, routes, run
from steering.resources import study_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path, default=study_dir("circuit") / "circuit_rows.tar.xz")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        with tarfile.open(args.archive) as archived:
            archived.extractall(root, filter="data")
        reference = json.loads((root / "manifest.json").read_text())
        count = 0
        for path, expected in reference.items():
            folder = root / path
            for name, n in expected["inputs"].items():
                if len(pd.read_parquet(folder / name)) != n:
                    raise ValueError(f"{path}/{name} has a different row count")
            if expected["stage"] == "circuit_closed":
                # These reference intervals use ten bootstrap draws for a quick regression check.
                tables = routes.closed_tables(folder, run.DEFAULTS, draws=10)
            else:
                tables = analysis.other_module_tables(folder, run.DEFAULTS)
            hashes = {name: hashlib.sha256(frame.to_csv(index=False, float_format="%.9g", lineterminator="\n").encode()).hexdigest()
                      for name, frame in tables.items()}
            if hashes != expected["tables"]:
                raise ValueError(f"{path} differs from its archived analysis")
            print(f"{path}: {sum(expected['inputs'].values())} input rows, {len(tables)} tables")
            count += len(tables)
        print(f"{len(reference)} archive comparisons passed ({count} tables).")


if __name__ == "__main__":
    main()
