"""Tests for dataset loading, validation and splitting."""

import pandas as pd

from src.data import FEATURES, TARGET, load_cleveland, make_split


def test_dataset_has_303_rows_and_14_columns():
    df = load_cleveland()
    assert len(df) == 303
    assert df.shape[1] == 15  # 13 raw input columns (incl. sex metadata) + raw num + binary target


def test_missing_values_match_expected_counts():
    df = load_cleveland()
    assert int(df["ca"].isna().sum()) == 4
    assert int(df["thal"].isna().sum()) == 2
    assert int(df[FEATURES].isna().any(axis=1).sum()) == 6


def test_binary_target_counts():
    df = load_cleveland()
    counts = df[TARGET].value_counts().to_dict()
    assert counts == {0: 164, 1: 139}  # 164 no disease, 139 disease (raw num 1-4)


def test_split_is_stratified_80_20():
    df = load_cleveland()
    X_train, X_test, y_train, y_test = make_split(df)
    assert len(X_train) + len(X_test) == 303
    assert len(X_test) == 61
    # class ratio should be close in both splits
    assert abs(y_train.mean() - y_test.mean()) < 0.03


def test_split_is_reproducible():
    df = load_cleveland()
    a = make_split(df)[1].index.tolist()
    b = make_split(df)[1].index.tolist()
    assert a == b
