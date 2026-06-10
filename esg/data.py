"""
ESG disclosure dataset loader (FinanceMTEB/ESG).

Source: https://huggingface.co/datasets/FinanceMTEB/ESG
Local copy lives under ``data/`` (CSV + a HuggingFace arrow snapshot). We read the
CSV by default so the package has no ``datasets`` dependency on the core path.

Schema:  text (str) | label (int) | label_text (str in {environmental, social,
governance, non-esg}).

The pillar/label_text is the natural **group** for Mondrian (per-pillar) risk
control — see ``GroupwiseSelectiveRiskController``.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

# Resolve data/ relative to the repo root (…/selective_decision/selective_decision/esg/data.py)
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir)
)
_DATA_DIR = os.path.join(_REPO_ROOT, "data")


@dataclass
class ESGData:
    texts: List[str]
    labels: np.ndarray            # (n,) int class indices
    pillars: np.ndarray           # (n,) str label_text (the group)
    label_names: List[str]        # index -> canonical name
    split: str

    def __len__(self) -> int:
        return len(self.texts)


def _read_csv(path: str) -> Tuple[List[str], List[int], List[str]]:
    texts, labels, pillars = [], [], []
    with open(path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            texts.append(row["text"])
            labels.append(int(row["label"]))
            pillars.append(row.get("label_text", str(row["label"])))
    return texts, labels, pillars


def load_esg(split: str = "train", data_dir: Optional[str] = None) -> ESGData:
    """Load an ESG split from the local CSV snapshot.

    Parameters
    ----------
    split : "train" | "test"
    data_dir : override the default ``<repo>/data`` location.
    """
    data_dir = data_dir or _DATA_DIR
    path = os.path.join(data_dir, f"{split}.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"ESG split not found at {path}. Expected the FinanceMTEB/ESG CSV "
            f"snapshot under {data_dir}/."
        )
    texts, labels, pillars = _read_csv(path)

    # Build a stable index -> name map from the (label, label_text) pairs.
    label_names = _label_name_map(labels, pillars)
    return ESGData(
        texts=texts,
        labels=np.asarray(labels, dtype=int),
        pillars=np.asarray(pillars, dtype=object),
        label_names=label_names,
        split=split,
    )


def _label_name_map(labels: List[int], pillars: List[str]) -> List[str]:
    pairs: Dict[int, str] = {}
    for lab, name in zip(labels, pillars):
        pairs.setdefault(int(lab), name)
    k = (max(pairs) + 1) if pairs else 0
    return [pairs.get(i, str(i)) for i in range(k)]


def calib_test_split(
    data: ESGData, calib_frac: float = 0.5, seed: int = 0
) -> Tuple[ESGData, ESGData]:
    """Split a loaded set into (calibration, evaluation) — calibration is what the
    risk controller certifies on; evaluation is the held-out routing target.

    Stratified by pillar so every pillar is represented in both halves (important
    for the Mondrian per-pillar guarantee).
    """
    rng = np.random.default_rng(seed)
    idx = np.arange(len(data))
    calib_idx, test_idx = [], []
    for g in np.unique(data.pillars):
        g_idx = idx[data.pillars == g]
        rng.shuffle(g_idx)
        cut = int(round(calib_frac * len(g_idx)))
        calib_idx.extend(g_idx[:cut].tolist())
        test_idx.extend(g_idx[cut:].tolist())
    calib_idx = np.array(sorted(calib_idx))
    test_idx = np.array(sorted(test_idx))

    def _subset(ix: np.ndarray, split: str) -> ESGData:
        return ESGData(
            texts=[data.texts[i] for i in ix],
            labels=data.labels[ix],
            pillars=data.pillars[ix],
            label_names=data.label_names,
            split=split,
        )

    return _subset(calib_idx, "calib"), _subset(test_idx, "eval")
