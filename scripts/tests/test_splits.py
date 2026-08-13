"""Invariants the Stage 1 dataset pipeline must never violate.

These guard the two properties that silently inflate reported accuracy if they
break: group leakage across splits, and a class going missing from a subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

from dataset_common import PROJECT_ROOT, SPLITS_DIR, load_characters

KNOWN_SPLITS = ("known_train", "known_validation", "known_test")
OOD_SPLITS = ("ood_validation", "ood_test")


def _load(name: str) -> pd.DataFrame:
    path = SPLITS_DIR / f"{name}.csv"
    if not path.exists():
        pytest.skip(f"{path} missing -- run the Stage 1 pipeline first")
    return pd.read_csv(path)


def test_characters_json_is_a_valid_frozen_class_list():
    characters = load_characters()
    assert len(characters) == 15
    assert [c.class_index for c in characters] == list(range(15))
    assert len({c.slug for c in characters}) == 15


def test_no_image_appears_in_two_known_splits():
    seen: dict[str, str] = {}
    for name in KNOWN_SPLITS:
        for path in _load(name)["processed_path"]:
            assert path not in seen, f"{path} is in both {seen[path]} and {name}"
            seen[path] = name


def test_no_near_duplicate_group_straddles_known_splits():
    owner: dict[str, str] = {}
    for name in KNOWN_SPLITS:
        for group_id in _load(name)["group_id"].unique():
            assert group_id not in owner, (
                f"group {group_id} spans {owner[group_id]} and {name} -- this leaks "
                f"near-identical images across the split boundary"
            )
            owner[group_id] = name


def test_every_class_is_present_in_every_known_split():
    expected = {c.slug for c in load_characters()}
    for name in KNOWN_SPLITS:
        assert set(_load(name)["class_slug"]) == expected, f"{name} is missing classes"


def test_no_ood_subject_straddles_validation_and_test():
    validation = set(_load("ood_validation")["group_id"])
    test = set(_load("ood_test")["group_id"])
    assert not (validation & test), (
        f"OOD subjects in both sets: {sorted(validation & test)} -- the rejection "
        f"threshold would be selected on the same subjects it is evaluated on"
    )


def test_ood_is_never_mixed_into_training_data():
    train_paths = set(_load("known_train")["processed_path"])
    for name in OOD_SPLITS:
        assert not (train_paths & set(_load(name)["processed_path"]))


def test_split_proportions_are_roughly_as_configured():
    frames = {name: _load(name) for name in KNOWN_SPLITS}
    total = sum(len(f) for f in frames.values())
    assert abs(len(frames["known_train"]) / total - 0.70) < 0.05
    assert abs(len(frames["known_validation"]) / total - 0.15) < 0.05
    assert abs(len(frames["known_test"]) / total - 0.15) < 0.05


def test_every_referenced_processed_file_exists():
    for name in KNOWN_SPLITS + OOD_SPLITS:
        for path in _load(name)["processed_path"]:
            assert (PROJECT_ROOT / path).is_file(), f"{path} referenced but missing on disk"
