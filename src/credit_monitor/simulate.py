"""Etapa 2: simulações de produção. Lotes com drift e um lote corrompido."""

import numpy as np
import pandas as pd

from . import config

SHOCKED_COLUMNS = ["PAY_1", "LIMIT_BAL", "PAY_AMT1"]


def perturb_inputs(
    df: pd.DataFrame,
    intensity: float,
    columns: list[str] = SHOCKED_COLUMNS,
    seed: int = config.SEED,
) -> pd.DataFrame:
    """Perturba três variáveis de entrada, com intensidade de 0 a 1, e mantém o rótulo.

    - PAY_1: até 45% dos clientes acumulam mais um ou dois meses de atraso.
    - LIMIT_BAL: o banco corta até 50% do limite.
    - PAY_AMT1: o último pagamento cai até 60%.

    A distribuição das entradas, P(X), muda. Como cada cliente conserva o rótulo que
    já tinha, a relação P(Y|X) também muda: um bom pagador passa a exibir atraso. Por
    isso, não é data drift puro. Para esse caso, ver `covariate_shift`.
    """
    if intensity == 0:
        return df.copy()
    rng = np.random.default_rng(seed)
    shocked = df.copy()
    late = rng.random(len(df)) < 0.45 * intensity
    extra = rng.integers(1, 3, len(df))
    # Quem estava em dia (códigos -2 a 0) passa a contar atraso a partir de zero.
    delayed = np.clip(np.maximum(df["PAY_1"], 0) + extra, None, 8)
    shocked["PAY_1"] = np.where(late, delayed, df["PAY_1"]).astype("int64")
    limit = df["LIMIT_BAL"] * (1 - 0.5 * intensity * rng.uniform(0.8, 1.0, len(df)))
    shocked["LIMIT_BAL"] = (np.maximum(limit, 10_000) // 10_000 * 10_000).astype("int64")
    paid = df["PAY_AMT1"] * (1 - 0.6 * intensity * rng.uniform(0.8, 1.0, len(df)))
    shocked["PAY_AMT1"] = paid.astype("int64")
    untouched = [c for c in SHOCKED_COLUMNS if c not in columns]
    shocked[untouched] = df[untouched]
    return shocked


def covariate_shift(
    df: pd.DataFrame, like: pd.DataFrame, column: str = "PAY_1", seed: int = config.SEED
) -> pd.DataFrame:
    """Data drift puro: `column` passa a ter a distribuição que tem em `like`.

    Sorteia linhas inteiras com reposição, sem editar nenhuma. Muda P(X) e preserva
    P(Y|X), porque cada perfil de cliente mantém o próprio comportamento.
    """
    wanted = like[column].value_counts(normalize=True)
    current = df[column].value_counts(normalize=True)
    weights = df[column].map(wanted / current).fillna(0)
    return df.sample(len(df), replace=True, weights=weights, random_state=seed, ignore_index=True)


def concept_drift(df: pd.DataFrame, intensity: float, seed: int = config.SEED) -> pd.DataFrame:
    """Muda a relação entre entradas e alvo, P(Y|X), sem tocar nas entradas.

    Até 20% dos bons pagadores sem atraso passam a ficar inadimplentes: a crise
    atinge quem o modelo aprendeu a considerar seguro.
    """
    rng = np.random.default_rng(seed + 1)
    changed = df.copy()
    safe = (df[config.TARGET] == 0) & (df["PAY_1"] <= 0)
    flip = safe & (rng.random(len(df)) < 0.20 * intensity)
    changed.loc[flip, config.TARGET] = 1
    return changed


def production_batch(df: pd.DataFrame, intensity: float, seed: int = config.SEED) -> pd.DataFrame:
    """Lote de produção com entradas perturbadas e concept drift, na mesma intensidade."""
    return perturb_inputs(concept_drift(df, intensity, seed), intensity, seed=seed)


def corrupt(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Injeta erros típicos de integração para demonstrar o bloqueio do lote."""
    rng = np.random.default_rng(seed)
    bad = df.copy()
    rows = rng.permutation(len(df))
    size = max(len(df) // 50, 1)
    pick = [rows[i * size : (i + 1) * size] for i in range(5)]
    bad.loc[pick[0], "AGE"] = -1
    bad.loc[pick[1], "PAY_1"] = 99
    bad.loc[pick[2], "EDUCATION"] = 7
    bad.loc[pick[3], "PAY_AMT1"] = -500
    bad["LIMIT_BAL"] = bad["LIMIT_BAL"].astype("float64")
    bad.loc[pick[4], "LIMIT_BAL"] = np.nan
    return pd.concat([bad, bad.iloc[rows[-size:]]], ignore_index=True)
