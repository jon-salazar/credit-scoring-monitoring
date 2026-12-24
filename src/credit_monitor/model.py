"""Classificador base e decisão de crédito."""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import brier_score_loss, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import config


def build() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=15,
        min_samples_leaf=50,
        l2_regularization=1.0,
        random_state=config.SEED,
    )


def train(
    df: pd.DataFrame, features: list[str] = config.FEATURES
) -> HistGradientBoostingClassifier:
    return build().fit(df[features], df[config.TARGET])


def _decide(df: pd.DataFrame, probability) -> pd.DataFrame:
    scored = df.assign(PD=probability)
    scored["APPROVED"] = (scored["PD"] < config.DECISION_THRESHOLD).astype(int)
    return scored


def score_reference(df: pd.DataFrame, features: list[str] = config.FEATURES) -> pd.DataFrame:
    """Escora a Referência com validação cruzada.

    A Referência treinou o modelo. Se ele a escorasse direto, a linha de base sairia
    otimista e todo lote de produção pareceria degradado.
    """
    folds = StratifiedKFold(5, shuffle=True, random_state=config.SEED)
    probability = cross_val_predict(
        build(), df[features], df[config.TARGET], cv=folds, method="predict_proba"
    )[:, 1]
    return _decide(df, probability)


def score(model: HistGradientBoostingClassifier, df: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta a probabilidade de inadimplência e a decisão (1 = aprovado)."""
    return _decide(df, model.predict_proba(df[list(model.feature_names_in_)])[:, 1])


def performance(scored: pd.DataFrame) -> dict[str, float]:
    refused = 1 - scored["APPROVED"]
    bad = scored[config.TARGET] == 1
    cost = config.COST_FALSE_NEGATIVE * (bad & (refused == 0)) + config.COST_FALSE_POSITIVE * (
        ~bad & (refused == 1)
    )
    # Com uma classe só, o AUC não existe. NaN faz o monitor avisar que não mediu.
    both_classes = scored[config.TARGET].nunique() == 2
    auc = roc_auc_score(scored[config.TARGET], scored["PD"]) if both_classes else float("nan")
    return {
        "auc": float(auc),
        "brier": float(brier_score_loss(scored[config.TARGET], scored["PD"])),
        "recall_inadimplentes": float(recall_score(scored[config.TARGET], refused)),
        "taxa_aprovacao": float(scored["APPROVED"].mean()),
        "pd_media": float(scored["PD"].mean()),
        "inadimplencia_real": float(bad.mean()),
        "inadimplencia_aprovados": float(bad[refused == 0].mean()),
        "custo_medio": float(cost.mean()),
    }


def feature_importance(model: HistGradientBoostingClassifier, df: pd.DataFrame) -> pd.Series:
    """Queda média de AUC ao embaralhar cada variável."""
    result = permutation_importance(
        model,
        df[config.FEATURES],
        df[config.TARGET],
        scoring="roc_auc",
        n_repeats=5,
        random_state=config.SEED,
    )
    return pd.Series(result.importances_mean, index=config.FEATURES).sort_values(ascending=False)
