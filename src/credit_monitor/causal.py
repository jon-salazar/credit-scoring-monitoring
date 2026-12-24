"""Análise causal da degradação.

Na simulação, somos nós que intervimos nos dados. Com as mesmas linhas e uma única
mudança por cenário, a diferença entre cenários é efeito daquela mudança, na intensidade
escolhida. Nada aqui estima efeitos na economia real.
"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import simulate
from .model import performance, score

PURE_SHIFT = "data drift puro (PAY_1)"


def interventions(production: pd.DataFrame) -> dict[str, pd.DataFrame]:
    concept = simulate.concept_drift(production, 1.0)
    scenarios = {"sem intervenção": production}
    for column in simulate.SHOCKED_COLUMNS:
        scenarios[f"só {column}"] = simulate.perturb_inputs(production, 1.0, [column])
    scenarios["as três entradas"] = simulate.perturb_inputs(production, 1.0)
    scenarios["concept drift"] = concept
    scenarios["entradas + concept drift"] = simulate.perturb_inputs(concept, 1.0)
    return scenarios


def effects(model: HistGradientBoostingClassifier, production: pd.DataFrame) -> pd.DataFrame:
    scenarios = interventions(production)
    # Mesma distribuição de PAY_1 do cenário "só PAY_1", mas sem quebrar P(Y|X).
    scenarios[PURE_SHIFT] = simulate.covariate_shift(production, scenarios["só PAY_1"])
    rows = {name: performance(score(model, data)) for name, data in scenarios.items()}
    columns = [
        "auc",
        "pd_media",
        "inadimplencia_real",
        "taxa_aprovacao",
        "inadimplencia_aprovados",
        "custo_medio",
    ]
    table = pd.DataFrame(rows).T[columns]
    table["efeito_auc"] = table["auc"] - table["auc"].iloc[0]
    table["efeito_custo"] = table["custo_medio"] - table["custo_medio"].iloc[0]
    return table.rename_axis("cenario")
