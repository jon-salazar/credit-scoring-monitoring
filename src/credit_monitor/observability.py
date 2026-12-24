"""Etapa 3: logs estruturados, regras de saúde e alertas."""

import json
import logging
import math
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import psutil

from . import config

LEVELS = ("OK", "ALERTA", "CRÍTICO")


class PipelineLogger:
    """Grava um evento JSON por linha. O trace_id liga todos os eventos de uma execução.

    Os eventos trazem só contagens e métricas, nunca dados de clientes.
    """

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.trace_id = uuid.uuid4().hex
        self.console = logging.getLogger("credit_monitor")

    def event(self, name: str, level: str = "INFO", **fields) -> None:
        record = {
            "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": level,
            "event": name,
            "trace_id": self.trace_id,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
        details = " ".join(f"{k}={v}" for k, v in fields.items())
        self.console.log(getattr(logging, level), "%s %s", name, details)

    @contextmanager
    def task(self, name: str, **fields):
        """Mede uma tarefa do pipeline e registra sucesso ou falha, com latência."""
        measures = {"span_id": uuid.uuid4().hex[:16], "task": name, **fields}
        start = time.perf_counter()
        try:
            yield measures
        except Exception as error:
            measures["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
            self.event("task_failed", "ERROR", error=str(error), **measures)
            raise
        measures["latency_ms"] = round((time.perf_counter() - start) * 1000, 1)
        self.event("task_succeeded", **measures)


def infrastructure() -> dict[str, float]:
    process = psutil.Process()
    return {
        "memoria_mb": round(process.memory_info().rss / 1024**2, 1),
        "cpu_segundos": round(sum(process.cpu_times()[:2]), 1),
    }


def _level(value: float, limits: tuple[float, float], lower_is_worse: bool = False) -> str:
    warning, critical = limits
    if lower_is_worse:
        value, warning, critical = -value, -warning, -critical
    return LEVELS[(value >= warning) + (value >= critical)]


def evaluate_health(
    metrics: dict, baseline: dict, drifted: list[str], watched: list[str] = ()
) -> list[dict]:
    """Aplica os limites de saúde e devolve um alerta por limite violado.

    Métrica que não pôde ser calculada também gera alerta: não medido não é OK.
    """
    checks = [
        ("queda_auc", baseline["auc"] - metrics["auc"], config.AUC_DROP_LIMITS, False),
        ("psi_score", metrics["psi_score"], config.SCORE_PSI_LIMITS, False),
        (
            "variacao_aprovacao",
            abs(metrics["taxa_aprovacao"] - baseline["taxa_aprovacao"]),
            config.APPROVAL_CHANGE_LIMITS,
            False,
        ),
        ("impacto_desigual", metrics["impacto_desigual"], config.DISPARATE_IMPACT_LIMITS, True),
        ("latencia_ms", metrics["latencia_ms"], config.LATENCY_LIMITS_MS, False),
        ("memoria_mb", metrics["memoria_mb"], config.MEMORY_LIMITS_MB, False),
    ]
    alerts = []
    for name, value, limits, lower_is_worse in checks:
        if math.isnan(value):
            alerts.append(
                {"metrica": name, "nivel": "ALERTA", "valor": None, "detalhe": "não avaliado"}
            )
            continue
        level = _level(value, limits, lower_is_worse)
        if level != "OK":
            alerts.append({"metrica": name, "nivel": level, "valor": round(float(value), 4)})
    for name, level, columns in (
        ("variaveis_com_drift", "CRÍTICO", drifted),
        ("variaveis_em_atencao", "ALERTA", watched),
    ):
        if columns:
            alerts.append(
                {
                    "metrica": name,
                    "nivel": level,
                    "valor": len(columns),
                    "detalhe": ", ".join(columns),
                }
            )
    return alerts


def overall_status(alerts: list[dict]) -> str:
    return max((a["nivel"] for a in alerts), key=LEVELS.index, default="OK")
