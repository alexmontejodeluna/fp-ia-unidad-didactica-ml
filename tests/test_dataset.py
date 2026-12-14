"""Pruebas unitarias sobre el dataset sintético determinista."""

from __future__ import annotations

import numpy as np

from fp_ud_ml.dataset import LEAKY_POST_EVENT_FEATURE, TARGET_COL, TIME_COL, generate_synthetic_sme_dataset
from fp_ud_ml.labs import make_temporal_splits


def test_dataset_is_deterministic_and_well_formed() -> None:
    df1 = generate_synthetic_sme_dataset(seed=2026)
    df2 = generate_synthetic_sme_dataset(seed=2026)
    assert df1.equals(df2)
    assert len(df1) == 2400
    assert df1[TARGET_COL].isna().sum() == 0
    assert set(df1[TARGET_COL].unique()) == {0, 1}
    assert LEAKY_POST_EVENT_FEATURE in df1.columns
    assert int(df1[TIME_COL].min()) == 1 and int(df1[TIME_COL].max()) == 24


def test_temporal_splits_have_zero_overlap() -> None:
    df = generate_synthetic_sme_dataset(seed=2026)
    splits = make_temporal_splits(df)
    assert len(splits.train) + len(splits.val) + len(splits.test) == len(df)
    assert int(splits.train[TIME_COL].max()) == 14
    assert int(splits.val[TIME_COL].min()) == 15 and int(splits.val[TIME_COL].max()) == 18
    assert int(splits.test[TIME_COL].min()) == 19
    assert np.isfinite(splits.test[TARGET_COL].mean())
