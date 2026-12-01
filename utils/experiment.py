"""Record the code, inputs and environment used by one non-overwriting run."""
import hashlib
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import torch

from losses import resolve_fft_device


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_output_directory(directory):
    """Reserve a new/empty directory; an existing run is never overwritten."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new run path: " + str(directory))
    # Exclusive creation also protects simultaneous launches targeting this path.
    with (directory / ".run.lock").open("x"):
        pass
    return directory


def write_run_metadata(cfg, root, directory):
    root, directory = Path(root), Path(directory)
    git = ["git"]
    if (root / ".git-local" / "HEAD").is_file():
        git += ["--git-dir=" + str(root / ".git-local"), "--work-tree=" + str(root)]

    def query(*args):
        try:
            return subprocess.check_output(git + list(args), cwd=str(root), stderr=subprocess.DEVNULL,
                                           universal_newlines=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = query("status", "--porcelain")
    code_paths = list(root.glob("*.py"))
    for package in ("config", "configs", "datasets", "losses", "model", "processor", "solver", "tools", "utils"):
        base = root / package
        if base.exists():
            code_paths += list(base.rglob("*.py")) + list(base.rglob("*.yml"))
    code_paths += list(root.glob("requirements*.txt"))
    metadata = {
        "started_at": datetime.now(timezone(timedelta(hours=8))).isoformat(),
        "git_commit": query("rev-parse", "HEAD"),
        "git_branch": query("branch", "--show-current"),
        "git_dirty": None if status is None else bool(status),
        "git_status": status,
        "code_sha256": {str(p.relative_to(root)): file_sha256(p) for p in sorted(set(code_paths))},
        "input_sha256": {name: {"path": str(path), "sha256": file_sha256(path)} for name, path in (
            ("source_checkpoint", cfg.MODEL.PRETRAIN_PATH),
            ("saliency_manifest", cfg.DATASETS.ROOT_TRAIN_DIR),
            ("image_manifest", cfg.DATASETS.ROOT_TRAIN_DIR2),
        )},
        "seed": cfg.SOLVER.SEED,
        "phase_weight": cfg.FREQUENCY.PHASE_WEIGHT,
        "phase_fft_device": str(resolve_fft_device("cuda" if torch.cuda.is_available() else "cpu",
                                                   cfg.FREQUENCY.FFT_DEVICE))
                            if cfg.FREQUENCY.PHASE_WEIGHT > 0 else "disabled",
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }
    (directory / "run.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
