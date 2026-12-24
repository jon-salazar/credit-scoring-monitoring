import json

import mlflow
import pytest

from credit_monitor import config, data, fairness, model, pipeline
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


def test_unmeasured_metric_is_not_ok():
    alerts = evaluate_health(HEALTHY | {"auc": float("nan")}, HEALTHY, [])
    assert [(a["metrica"], a["nivel"]) for a in alerts] == [("queda_auc", "ALERTA")]
    assert alerts[0]["detalhe"] == "não avaliado"


@pytest.fixture(scope="module")
def process(clean, tmp_path_factory):
    """Processa um lote avulso com o modelo treinado, fora do pipeline completo."""
    root = tmp_path_factory.mktemp("lote")
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("casos-limite")
    reference, production = data.split(clean)
    classifier, scored = model.train(reference), model.score_reference(reference)
    baseline = model.performance(scored)
    impact = fairness.disparate_impact(fairness.audit(scored))
    baseline["impacto_desigual"] = float(impact.min())
    log = PipelineLogger(root / "log.jsonl")
    return production, lambda batch: pipeline.process_batch(
        "caso", batch.reset_index(drop=True), classifier, scored, baseline, log
    )


@pytest.mark.parametrize("label", [0, 1])
def test_single_class_batch_reports_missing_auc(process, label):
    production, run = process
    result = run(production[production[config.TARGET] == label])
    alerts = {a["metrica"]: a.get("detalhe") for a in result["alertas"]}
    assert alerts["queda_auc"] == "não avaliado"


def test_small_batch_reports_groups_not_evaluated(process):
    production, run = process
    result = run(production.head(50))
    alerts = {a["metrica"]: a.get("detalhe") for a in result["alertas"]}
    assert alerts["impacto_desigual"] == "não avaliado"
    assert "SEX: homens" in result["grupos_nao_avaliados"]


def test_batch_without_approvals_reports_missing_bias_check(process, monkeypatch):
    production, run = process
    monkeypatch.setattr(config, "DECISION_THRESHOLD", 0.0)
    alerts = {a["metrica"]: a.get("detalhe") for a in run(production)["alertas"]}
    assert alerts["impacto_desigual"] == "não avaliado"


def test_empty_batch_never_reaches_the_model(process):
    production, run = process
    result = run(production.head(0))
    assert (result["situacao"], result["linhas_escoradas"]) == ("BLOQUEADO", 0)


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

    assert all("grupos_nao_avaliados" in month for month in result["meses"])

    for name in ("painel.html", "evidently_mes_1.html", "evidently_mes_6.html", "resumo.json"):
        assert (tmp_path / "reports" / name).stat().st_size > 0
    events = [json.loads(x) for x in (tmp_path / "logs/pipeline.jsonl").open(encoding="utf-8")]
    assert {"batch_blocked", "alert", "pipeline_finished"} <= {e["event"] for e in events}
