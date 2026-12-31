"""Static checks for the distributed PLM-EDGE repository."""

from __future__ import annotations

import json
from pathlib import Path

import nbformat
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def test_in_house_dataset_shape_and_copy() -> None:
    """Confirm that both distributed In-house dataset paths are identical."""
    source = pd.read_csv(ROOT / "main_dataset/DisTGranD/Gold_Dataset/Labeled_Tweet.csv")
    cleaned = pd.read_csv(ROOT / "main_dataset/DisTGranD/clean_gold_distgrand.csv")

    assert source.shape == (2901, 8)
    assert source.equals(cleaned)
    assert {"tweet_id", "tweet_text", "disaster_type", "Event type"}.issubset(source.columns)


def test_expected_notebooks_are_valid_json() -> None:
    """Confirm that all ten preserved notebooks can be parsed by nbformat."""
    notebooks = [
        ROOT / "PLM_EDGE.ipynb",
        ROOT / "baselines.ipynb",
        ROOT / "BERT.ipynb",
        ROOT / "BERT_GAT.ipynb",
        ROOT / "W2V_GAT.ipynb",
        ROOT / "GCN.ipynb",
        ROOT / "legacy_combined_experiments.ipynb",
        ROOT / "advanced_baselines/HISEvent.ipynb",
        ROOT / "advanced_baselines/HCRC.ipynb",
        ROOT / "advanced_baselines/UCLSED.ipynb",
    ]

    assert len(notebooks) == 10
    for path in notebooks:
        assert path.is_file(), path
        notebook = nbformat.read(path, as_version=4)
        assert notebook.cells


def test_logic_verification_report() -> None:
    """Confirm that the recorded comparison reports exact logic preservation."""
    report = json.loads((ROOT / "LOGIC_VERIFICATION.json").read_text(encoding="utf-8"))
    assert report["all_exact_matches"] is True
    assert report["total_executable_statements_compared"] == 1682
    assert len(report["notebooks"]) == 10
    assert all(item["exact_match"] for item in report["notebooks"])


def test_main_notebook_is_identified() -> None:
    """Confirm that the expansion implementation is the root main notebook."""
    assert (ROOT / "PLM_EDGE.ipynb").is_file()
