"""Análise causal da degradação.

Na simulação, somos nós que intervimos nos dados. Com as mesmas linhas e uma única
mudança por cenário, a diferença entre cenários é efeito daquela mudança.
"""

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from . import simulate
from .model import performance, score


def interventions(production: pd.DataFrame) -> dict[str, pd.DataFrame]:
    concept = simulate.concept_drift(production, 1.0)
    scenarios = {"sem intervenção": production}
    for column in simulate.SHOCKED_COLUMNS:
        scenarios[f"só {column}"] = simulate.data_drift(production, 1.0, [column])
    scenarios["data drift (as três)"] = simulate.data_drift(production, 1.0)
    scenarios["concept drift"] = concept
    scenarios["data drift + concept drift"] = simulate.data_drift(concept, 1.0)
    return scenarios


def effects(model: HistGradientBoostingClassifier, production: pd.DataFrame) -> pd.DataFrame:
    rows = {
        name: performance(score(model, data)) for name, data in interventions(production).items()
    }
    columns = ["auc", "taxa_aprovacao", "inadimplencia_aprovados", "custo_medio"]
    table = pd.DataFrame(rows).T[columns]
    table["efeito_auc"] = table["auc"] - table["auc"].iloc[0]
    table["efeito_custo"] = table["custo_medio"] - table["custo_medio"].iloc[0]
    return table.rename_axis("cenario")
