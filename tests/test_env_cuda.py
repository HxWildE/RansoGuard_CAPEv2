"""Checkpoint 0 environment, dependency, and CUDA GPU safety verification tests."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest


def test_python_version() -> None:
    """Ensure Python >= 3.10 for modern type hints and wheel compatibility."""
    assert sys.version_info >= (3, 10), f"Expected Python >= 3.10, got {sys.version}"


def test_core_packages_importable() -> None:
    """Verify all required ML and data packages import cleanly."""
    import numpy
    import orjson
    import pandas
    import pyarrow
    import sklearn
    import torch
    import xgboost
    import yaml

    assert numpy.__version__
    assert pandas.__version__
    assert pyarrow.__version__
    assert sklearn.__version__
    assert xgboost.__version__
    assert torch.__version__
    assert yaml.__version__
    assert orjson.__version__


def test_cuda_available_and_safe_matmul() -> None:
    """Verify RTX CUDA GPU detection, small tensor compute, and VRAM headroom."""
    import torch

    assert torch.cuda.is_available(), (
        f"CUDA is NOT available (torch={torch.__version__}, cuda={torch.version.cuda}). "
        "Activate .venv built with torch cu121."
    )
    assert torch.cuda.device_count() >= 1

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    total_vram_gb = props.total_memory / (1024**3)
    assert total_vram_gb >= 3.5, f"Unexpectedly low VRAM: {total_vram_gb:.2f} GB"

    # Tiny deterministic GPU sanity computation (well under 50 MB VRAM)
    torch.manual_seed(42)
    a = torch.randn(256, 256, device=device, dtype=torch.float16)
    b = torch.randn(256, 256, device=device, dtype=torch.float16)
    c = a @ b
    torch.cuda.synchronize()
    assert torch.isfinite(c).all(), "Non-finite output from CUDA matmul!"

    peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    assert peak_mb < 512.0, f"Unexpectedly high peak VRAM for tiny test: {peak_mb:.1f} MB"
    torch.cuda.empty_cache()


def test_disk_headroom() -> None:
    """Ensure workspace drive retains safe free space (WinMET raw archives stay on Kaggle)."""
    repo_root = Path(__file__).resolve().parent.parent
    usage = shutil.disk_usage(repo_root)
    free_gb = usage.free / (1024**3)
    assert free_gb >= 15.0, (
        f"Low free disk space: {free_gb:.2f} GB. Never download raw WinMET .7z locally!"
    )


def test_repo_scaffold_and_configs_valid() -> None:
    """Verify required directories and YAML configuration files parse cleanly."""
    import yaml

    repo_root = Path(__file__).resolve().parent.parent
    for rel in [
        "configs/prototype_malbehavd.yaml",
        "configs/winmet_ransoguard.yaml",
        "data/raw",
        "data/processed",
        "data/sample",
        "docs/tutorials",
        "findings",
        "kaggle_etl",
        "src/data",
        "src/models",
        "src/eval",
        "tests",
    ]:
        assert (repo_root / rel).exists(), f"Missing scaffold path: {rel}"

    for cfg_name in ["prototype_malbehavd.yaml", "winmet_ransoguard.yaml"]:
        cfg = yaml.safe_load((repo_root / "configs" / cfg_name).read_text(encoding="utf-8"))
        assert cfg["project"]["seed"] == 42
        assert "data" in cfg and "model" in cfg and "training" in cfg
