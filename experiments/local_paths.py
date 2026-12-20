"""Machine-specific paths that must not appear in this public repo.

Each path is read from an environment variable, or else from `<DATA_ROOT>/paths.env`
(gitignored, one `NAME=/path` per line). Names used:

- INPAINT_RETRIEVAL_DIR: the baselines author's inpaint-retrieval project (manifests, results, `ipr/`)
- H50K_TEST_DIR: the Hotels-50K test set (`unoccluded/`, `{low,medium,high}_occlusions/`)
- IPR_OUTPUTS_DIR: the baselines author's generated query conditions (`queries/<condition>/<level>/`)
- H50K_DATA_DIR: the full Hotels-50K dataset (`input/dataset/*.csv`, `images/train/`)
- COCO_DIR: a COCO 2017 folder (`val2017/`, `annotations/instances_val2017.json`), for the stage-0 README figures
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_ROOT = Path(
    os.environ.get(
        "OCCLUDED_RETRIEVAL_DATA", Path(__file__).resolve().parents[1] / "data"
    )
)
PATHS_FILE = DATA_ROOT / "paths.env"


def local_path(name: str) -> Path:
    if name in os.environ:
        return Path(os.environ[name])
    if PATHS_FILE.exists():
        for line in PATHS_FILE.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == name and value.strip():
                return Path(value.strip())
    raise SystemExit(f"Set {name} in the environment or in {PATHS_FILE}")
