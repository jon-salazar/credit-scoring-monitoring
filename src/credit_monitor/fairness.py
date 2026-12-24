"""Auditoria de vieses: compara grupos que o modelo não enxerga."""

import pandas as pd

from . import config

GROUPS = {
    "SEX": {1: "homens", 2: "mulheres"},
    "EDUCATION": {1: "pós-graduação", 2: "graduação", 3: "ensino médio", 4: "outros"},
    "MARRIAGE": {1: "casados", 2: "solteiros", 3: "outros"},
}
MIN_GROUP_SIZE = 100


def audit(scored: pd.DataFrame) -> pd.DataFrame:
    """Taxa de aprovação por grupo, no total e entre os bons pagadores."""
    labels = {name: scored[name].map(codes) for name, codes in GROUPS.items()}
    labels["AGE"] = pd.cut(
        scored["AGE"], [17, 25, 40, 60, 120], labels=["18-25", "26-40", "41-60", "61+"]
    ).astype(str)
    rows = []
    for attribute, group_labels in labels.items():
        for group, part in scored.groupby(group_labels):
            # Grupos pequenos produzem taxas instáveis e facilitam a reidentificação.
            if len(part) < MIN_GROUP_SIZE:
                continue
            good = part[part[config.TARGET] == 0]
            rows.append(
                {
                    "atributo": attribute,
                    "grupo": group,
                    "clientes": len(part),
                    "inadimplencia_real": part[config.TARGET].mean(),
                    "taxa_aprovacao": part["APPROVED"].mean(),
                    "aprovacao_bons_pagadores": good["APPROVED"].mean(),
                }
            )
    return pd.DataFrame(rows)


def disparate_impact(table: pd.DataFrame) -> pd.Series:
    """Menor taxa de aprovação dividida pela maior, por atributo (1 = paridade)."""
    rates = table.groupby("atributo")["taxa_aprovacao"]
    return rates.min() / rates.max()
