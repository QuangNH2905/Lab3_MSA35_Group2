"""Unit tests for feature engineering (Lab 02 column names)."""
import pandas as pd
import pytest

from src.features import add_features


@pytest.fixture
def sample_row():
    return {
        "sepal length (cm)": 5.0,
        "sepal width (cm)": 3.0,
        "petal length (cm)": 1.5,
        "petal width (cm)": 0.2,
    }


def test_add_features_creates_columns(sample_row):
    out = add_features(pd.DataFrame([sample_row]))
    assert "petal_area" in out.columns
    assert "sepal_petal_ratio" in out.columns


def test_add_features_computes_correct_values(sample_row):
    out = add_features(pd.DataFrame([sample_row]))
    assert out.loc[0, "petal_area"] == 1.5 * 0.2
    assert out.loc[0, "sepal_petal_ratio"] == 5.0 / (1.5 + 1e-6)


def test_add_features_does_not_mutate_input(sample_row):
    df = pd.DataFrame([sample_row])
    add_features(df)
    assert "petal_area" not in df.columns


def test_add_features_preserves_row_count(sample_row):
    df = pd.DataFrame([sample_row, sample_row, sample_row])
    out = add_features(df)
    assert len(out) == 3
    assert "petal_area" in out.columns
