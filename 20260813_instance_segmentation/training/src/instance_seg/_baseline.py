"""
Read-only reuse of build_model/get_criterion/etc. from the existing semantic
pipeline (20260716_pipeline/training/src/segmentation/{train,evaluation}.py).

Loaded by absolute file path rather than via sys.path package import, so this
folder's own `instance_seg` package name never collides with the old
pipeline's `segmentation`/`datasets` packages (both define modules of the
same name, which would otherwise shadow each other on sys.path).
"""

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
OLD_TRAINING_SRC = REPO_ROOT / "20260716_pipeline" / "training" / "src"


def _load(module_name, rel_path):
    path = OLD_TRAINING_SRC / rel_path
    if not path.is_file():
        raise FileNotFoundError(
            f"Expected to reuse {rel_path} from the existing semantic "
            f"pipeline at {path}, but it was not found."
        )
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


baseline_train = _load("baseline_train", "segmentation/train.py")
baseline_evaluation = _load("baseline_evaluation", "segmentation/evaluation.py")
