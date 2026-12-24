import numpy as np
import pandas as pd
import pytest

from credit_monitor import config, data


@pytest.fixture(scope="session")
def raw() -> pd.DataFrame:
    """Dados sintéticos no formato da planilha da UCI. Só os testes usam isto."""
    rng = np.random.default_rng(0)
    size = 4_000
    risk = rng.normal(size=size)
    frame = {
        "ID": np.arange(1, size + 1),
        "LIMIT_BAL": (np.clip(18 - 5 * risk + rng.normal(0, 5, size), 1, 80) * 10_000).astype(int),
        "SEX": rng.integers(1, 3, size),
        "EDUCATION": rng.integers(0, 7, size),
        "MARRIAGE": rng.integers(0, 4, size),
        "AGE": rng.integers(21, 70, size),
    }
    for name in ["PAY_0", *config.PAY_COLUMNS[1:]]:
        frame[name] = np.clip(np.round(risk + rng.normal(0, 0.7, size)) - 1, -2, 8).astype(int)
    for name in config.BILL_COLUMNS:
        frame[name] = rng.normal(50_000, 30_000, size).astype(int)
    for name in config.PAID_COLUMNS:
        frame[name] = rng.exponential(5_000 * np.exp(-risk / 2)).astype(int)
    frame["default payment next month"] = (
        rng.random(size) < 1 / (1 + np.exp(1.6 - 1.4 * risk))
    ).astype(int)
    return pd.DataFrame(frame)


@pytest.fixture(scope="session")
def clean(raw) -> pd.DataFrame:
    return data.clean(raw)
