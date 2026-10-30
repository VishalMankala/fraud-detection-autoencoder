import dataclasses

import pytest

from fraud import data, train
from fraud.config import Settings


@pytest.fixture(scope="session")
def synthetic():
    return data.make_synthetic(30_000, fraud_rate=0.01, seed=1)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, synthetic):
    """Train once for the whole session (small + fast); reused by bundle and API tests."""
    root = tmp_path_factory.mktemp("run")
    settings = dataclasses.replace(
        Settings(), model_dir=root / "model", reports_dir=root / "reports", ae_epochs=4,
    )
    summary = train.run(synthetic, settings, n_boot=20, data_source="synthetic", log_mlflow=False)
    return settings, summary
