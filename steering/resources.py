"""Locate study inputs in a checkout or in externally supplied data directories.

Each study input folder resolves on its own, so the inputs can follow any layout. For a folder such as
``steering/headers`` the first of these that is set wins:

1. ``MODEL_BELIEFS_DATA_STEERING_HEADERS``: the folder's own environment variable (the name in upper case,
   with ``/`` and ``-`` as ``_``).
2. A layout file mapping folder names to paths: ``MODEL_BELIEFS_LAYOUT``, or ``layout.yaml`` in
   ``MODEL_BELIEFS_DATA``. Relative paths are taken from the layout file's directory.
3. ``MODEL_BELIEFS_DATA/<name>``.
4. ``datasets/<name>`` in the checkout.

``python -m steering.resources`` prints where each folder resolves and whether it exists. Example layout::

    circuit: /mnt/archive/circuit_inputs
    steering/headers: headers
    steering/identity: ~/identity_release
"""
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STUDIES = {
    "circuit": "reader tables, calibration and saved circuit rows",
    "steering/headers": "header directions, ranked heads, panels and header replay tables",
    "steering/identity": "identity prompts, systems, plans and replay observations",
    "steering/replay": "behavioral replay tables (order, swaps, E22 review)",
}


def env_name(name: str) -> str:
    return "MODEL_BELIEFS_DATA_" + name.upper().replace("/", "_").replace("-", "_")


def layout_file() -> Path | None:
    explicit = os.environ.get("MODEL_BELIEFS_LAYOUT")
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"MODEL_BELIEFS_LAYOUT points to a missing file: {path}")
        return path
    root = os.environ.get("MODEL_BELIEFS_DATA")
    path = Path(root).expanduser() / "layout.yaml" if root else None
    return path if path is not None and path.is_file() else None


def layout() -> dict[str, Path]:
    """The layout file's folders, resolved against its directory. Unknown names are refused."""
    path = layout_file()
    if path is None:
        return {}
    entries = yaml.safe_load(path.read_text()) or {}
    if not isinstance(entries, dict):
        raise ValueError(f"{path} must map study folder names to paths")
    unknown = sorted(set(entries) - set(STUDIES))
    if unknown:
        raise ValueError(f"{path} names unknown study folders {unknown}; expected some of {sorted(STUDIES)}")
    return {name: path.parent / Path(str(value)).expanduser() for name, value in entries.items()}


def resolve(name: str) -> tuple[Path, str]:
    """The folder for study input ``name`` and which setting chose it."""
    if name not in STUDIES:
        raise KeyError(f"Unknown study folder {name!r}; expected one of {sorted(STUDIES)}")
    own = os.environ.get(env_name(name))
    if own:
        return Path(own).expanduser(), env_name(name)
    mapped = layout()
    if name in mapped:
        return mapped[name], str(layout_file())
    root = os.environ.get("MODEL_BELIEFS_DATA")
    if root:
        return Path(root).expanduser() / name, "MODEL_BELIEFS_DATA"
    return ROOT / "datasets" / name, "checkout default"


def study_dir(name: str) -> Path:
    return resolve(name)[0]


def main() -> None:
    for name, about in STUDIES.items():
        path, source = resolve(name)
        state = "found" if path.is_dir() else "missing"
        print(f"{name:18} {state:7} {path}  ({source}; {about})")


if __name__ == "__main__":
    main()
