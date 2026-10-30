import numpy as np
import pandas as pd
import pytest

from fraud import data
from fraud.features import FEATURES, FeatureBuilder, engineer


def test_synthetic_has_real_schema(synthetic):
    assert list(synthetic.columns) == [*data.RAW_COLUMNS, data.TARGET]
    assert synthetic["Time"].is_monotonic_increasing
    assert 0.005 < synthetic[data.TARGET].mean() < 0.02
    data.validate(synthetic)


@pytest.mark.parametrize(
    ("mutate", "msg"),
    [
        (lambda d: d.drop(columns=["V3"]), "missing"),
        (lambda d: d.assign(Amount=-1.0), "Negative"),
        (lambda d: d.assign(Class=2), "0/1"),
        (lambda d: d.assign(V1=np.nan), "nulls"),
    ],
)
def test_validate_rejects_bad_data(synthetic, mutate, msg):
    with pytest.raises(ValueError, match=msg):
        data.validate(mutate(synthetic.head(100).copy()))


def test_chronological_split_never_trains_on_the_future(synthetic):
    split = data.chronological_split(synthetic.sample(frac=1, random_state=0))
    assert split.train["Time"].max() <= split.val["Time"].min()
    assert split.val["Time"].max() <= split.test["Time"].min()
    assert len(split.train) + len(split.val) + len(split.test) == len(synthetic)
    assert len(split.train) == int(len(synthetic) * 0.6)


def test_split_requires_frauds_in_every_period(synthetic):
    no_late_fraud = synthetic.copy()
    no_late_fraud.loc[no_late_fraud.index >= int(len(synthetic) * 0.8), data.TARGET] = 0
    with pytest.raises(ValueError, match="test split has no fraud"):
        data.chronological_split(no_late_fraud)


def test_load_reads_csv_and_strips_quoted_labels(tmp_path, synthetic):
    path = tmp_path / "cc.csv"
    synthetic.head(50).assign(Class=lambda d: "'" + d.Class.astype(str) + "'").to_csv(path, index=False)
    df = data.load(path)
    assert df[data.TARGET].dtype.kind == "i"


def test_hour_encoding_is_cyclic():
    df = pd.DataFrame({"Time": [0.0, 86_400.0, 43_200.0], "Amount": [1.0, 1.0, 1.0],
                       **{c: [0.0] * 3 for c in data.V_COLS}})
    f = engineer(df)
    assert list(f.columns) == FEATURES
    np.testing.assert_allclose(f.iloc[0][["hour_sin", "hour_cos"]], f.iloc[1][["hour_sin", "hour_cos"]],
                               atol=1e-9)
    assert f.iloc[2]["hour_cos"] == pytest.approx(-1.0)


def test_scaler_is_fitted_on_normal_transactions_only(synthetic):
    y = synthetic[data.TARGET].to_numpy()
    X = FeatureBuilder().fit(synthetic, y).transform(synthetic)
    assert X.dtype == np.float32 and X.shape == (len(synthetic), len(FEATURES))
    np.testing.assert_allclose(X[y == 0].mean(axis=0), 0, atol=1e-3)
    assert abs(X[y == 1].mean(axis=0)).max() > 1  # frauds sit far from normal behaviour
