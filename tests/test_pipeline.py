import json

import pytest

from credit_monitor import data, pipeline
from credit_monitor.observability import PipelineLogger, evaluate_health, overall_status

HEALTHY = {
    "auc": 0.77,
    "psi_score": 0.01,
    "taxa_aprovacao": 0.70,
    "impacto_desigual": 0.95,
    "latencia_ms": 20,
    "memoria_mb": 400,
}


def test_healthy_batch_has_no_alerts():
    assert evaluate_health(HEALTHY, HEALTHY, []) == []
    assert overall_status([]) == "OK"


@pytest.mark.parametrize(
    ("change", "level"),
    [
        ({"auc": 0.735}, "ALERTA"),
        ({"auc": 0.70}, "CRÍTICO"),
        ({"psi_score": 0.15}, "ALERTA"),
        ({"taxa_aprovacao": 0.55}, "CRÍTICO"),
        ({"impacto_desigual": 0.85}, "ALERTA"),
        ({"impacto_desigual": 0.75}, "CRÍTICO"),
    ],
)
def test_each_limit_raises_its_level(change, level):
    alerts = evaluate_health(HEALTHY | change, HEALTHY, [])
    assert [a["nivel"] for a in alerts] == [level]
    assert overall_status(alerts) == level


def test_failed_task_is_logged_and_raised(tmp_path):
    log = PipelineLogger(tmp_path / "log.jsonl")
    with pytest.raises(ValueError), log.task("quebra"):
        raise ValueError("falhou")
    event = json.loads(log.path.read_text(encoding="utf-8"))
    assert (event["event"], event["level"]) == ("task_failed", "ERROR")


def test_pseudonym_depends_on_the_secret(raw, monkeypatch):
    monkeypatch.setenv("CREDIT_MONITOR_HMAC_KEY", "a")
    first = data.pseudonymize(raw["ID"])
    monkeypatch.setenv("CREDIT_MONITOR_HMAC_KEY", "b")
    assert first.is_unique
    assert not first.equals(data.pseudonymize(raw["ID"]))


def test_full_pipeline(raw, tmp_path, monkeypatch):
    scored = []
    original = pipeline.model.score
    monkeypatch.setattr(
        pipeline.model, "score", lambda m, df: scored.append(len(df)) or original(m, df)
    )
    result = pipeline.run(raw, tmp_path)

    blocked = result["bloqueado"]
    assert blocked["situacao"] == "BLOQUEADO"
    assert blocked["linhas_escoradas"] == 0
    assert blocked["linhas_recebidas"] not in scored

    first, last = result["meses"][0], result["meses"][-1]
    assert last["metricas"]["auc"] < first["metricas"]["auc"]
    assert last["status"] == "CRÍTICO"

    for name in ("painel.html", "evidently_mes_1.html", "evidently_mes_6.html", "resumo.json"):
        assert (tmp_path / "reports" / name).stat().st_size > 0
    events = [json.loads(x) for x in (tmp_path / "logs/pipeline.jsonl").open(encoding="utf-8")]
    assert {"batch_blocked", "alert", "pipeline_finished"} <= {e["event"] for e in events}
