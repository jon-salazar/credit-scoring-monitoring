"""Etapa 2: comparação entre produção e referência com o Evidently."""

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import ValueDrift
from evidently.presets import ClassificationPreset, DataDriftPreset

from . import config

MONITORED = [*config.FEATURES, "PD"]


def _dataset(scored: pd.DataFrame, with_performance: bool = False) -> Dataset:
    columns = [*MONITORED, config.TARGET, "PREDICTED"] if with_performance else MONITORED
    frame = scored.assign(PREDICTED=1 - scored["APPROVED"])[columns]
    if with_performance:
        definition = DataDefinition(
            numerical_columns=MONITORED,
            categorical_columns=[config.TARGET, "PREDICTED"],
            classification=[
                BinaryClassification(
                    target=config.TARGET, prediction_labels="PREDICTED", pos_label=1
                )
            ],
        )
    else:
        definition = DataDefinition(numerical_columns=MONITORED)
    return Dataset.from_pandas(frame, data_definition=definition)


def compare(reference: pd.DataFrame, current: pd.DataFrame) -> pd.DataFrame:
    """Calcula PSI e KS por variável e classifica cada uma.

    O PSI decide o que é drift, porque mede o tamanho da mudança. O KS cobre um ponto
    cego: em valores muito assimétricos, como PAY_AMT1, quase todos os clientes caem na
    mesma faixa do histograma e o PSI mal se move. KS significativo com PSI baixo vira
    "atenção", com o alfa dividido pelo número de variáveis testadas.
    """
    metrics, keys = [], []
    for column in MONITORED:
        for method, threshold in (("psi", config.PSI_DRIFT), ("ks", config.KS_ALPHA)):
            metrics.append(ValueDrift(column=column, method=method, threshold=threshold))
            keys.append((column, method))
    snapshot = Report(metrics).run(_dataset(current), _dataset(reference))
    values = [float(item["value"]) for item in snapshot.dict()["metrics"]]
    if len(values) != len(keys):
        raise RuntimeError("o Evidently devolveu um número inesperado de métricas")
    table = pd.Series(values, index=pd.MultiIndex.from_tuples(keys)).unstack()
    table = table.rename(columns={"psi": "psi", "ks": "ks_p_valor"}).loc[MONITORED]
    table["status"] = pd.cut(
        table["psi"],
        [-float("inf"), config.PSI_WARNING, config.PSI_DRIFT, float("inf")],
        labels=["estável", "atenção", "drift"],
        right=False,
    ).astype(str)
    table["ks_significativo"] = table["ks_p_valor"] < config.KS_ALPHA / len(MONITORED)
    table.loc[table["ks_significativo"] & (table["status"] == "estável"), "status"] = "atenção"
    return table[["psi", "ks_p_valor", "ks_significativo", "status"]].sort_values(
        "psi", ascending=False
    )


def html_report(reference: pd.DataFrame, current: pd.DataFrame, path) -> None:
    """Relatório navegável do Evidently, com drift (PSI) e desempenho."""
    report = Report(
        [
            DataDriftPreset(
                columns=MONITORED,
                method="psi",
                threshold=config.PSI_DRIFT,
                drift_share=config.DATASET_DRIFT_SHARE,
            ),
            ClassificationPreset(),
        ]
    )
    snapshot = report.run(
        _dataset(current, with_performance=True), _dataset(reference, with_performance=True)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(path))
