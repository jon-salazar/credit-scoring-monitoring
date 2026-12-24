"""Orquestra as etapas: dados, contrato, treino, lotes de produção, drift e painel."""

import argparse
import json
import logging
import os
import warnings
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
warnings.filterwarnings("ignore", category=SyntaxWarning)

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402
from mlflow.models import infer_signature  # noqa: E402

from . import causal, config, contract, dashboard, drift, fairness, model, simulate  # noqa: E402
from . import data as data_module  # noqa: E402
from .observability import (  # noqa: E402
    PipelineLogger,
    evaluate_health,
    infrastructure,
    overall_status,
)


def _save(table: pd.DataFrame, path: Path, index: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=index, float_format="%.4f", encoding="utf-8")


def _train(reference: pd.DataFrame, reports: Path, log: PipelineLogger):
    """Treina o modelo base, mede a linha de base e registra tudo no MLflow."""
    with mlflow.start_run(run_name="treino"):
        with log.task("treino", linhas=len(reference)):
            classifier = model.train(reference)
        with log.task("linha_de_base", linhas=len(reference)):
            scored = model.score_reference(reference)
            baseline = model.performance(scored)
            groups = fairness.audit(scored)
            baseline["impacto_desigual"] = float(fairness.disparate_impact(groups).min())
            importance = model.feature_importance(classifier, reference)
        with log.task("teste_de_vies", linhas=len(reference)):
            bias = _bias_comparison(reference, scored)
        _save(groups, reports / "vieses_por_grupo.csv", index=False)
        _save(bias, reports / "mitigacao_de_vies.csv")
        _save(importance.rename("queda_auc").rename_axis("variavel"), reports / "importancia.csv")
        mlflow.log_params(
            {k: v for k, v in classifier.get_params().items() if v is not None}
            | {"corte_decisao": config.DECISION_THRESHOLD, "variaveis": len(config.FEATURES)}
        )
        mlflow.log_metrics(baseline)
        for name in ("vieses_por_grupo.csv", "mitigacao_de_vies.csv", "importancia.csv"):
            mlflow.log_artifact(str(reports / name))
        example = reference[config.FEATURES].head(5).astype("float64")
        mlflow.sklearn.log_model(
            classifier,
            name="modelo",
            registered_model_name=config.MODEL_NAME,
            signature=infer_signature(example, classifier.predict(example)),
            serialization_format="cloudpickle",
        )
    log.event(
        "model_trained", modelo=config.MODEL_NAME, **{k: round(v, 4) for k, v in baseline.items()}
    )
    return classifier, scored, baseline


def _bias_comparison(reference: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Compara o modelo do projeto com um que usa os atributos pessoais."""
    with_personal = model.score_reference(reference, [*config.FEATURES, *config.AUDIT_COLUMNS])
    rows = {}
    for name, result in (
        ("sem atributos pessoais (adotado)", scored),
        ("com atributos pessoais", with_personal),
    ):
        impact = fairness.disparate_impact(fairness.audit(result))
        rows[name] = {"auc": model.performance(result)["auc"], **impact.to_dict()}
    return pd.DataFrame(rows).T.rename_axis("modelo")


def process_batch(name, batch, classifier, reference_scored, baseline, log: PipelineLogger) -> dict:
    """Caminho de um lote em produção. O contrato vem antes de qualquer predição."""
    with mlflow.start_run(run_name=name):
        mlflow.set_tag("tipo", "lote")
        summary = {"lote": name, "linhas_recebidas": len(batch), "linhas_escoradas": 0}
        try:
            with log.task("validacao", lote=name, linhas=len(batch)):
                contract.enforce(batch, name)
        except contract.BatchRejectedError as error:
            failures = error.result.summary()
            alert = {
                "metrica": "contrato_de_dados",
                "nivel": "CRÍTICO",
                "valor": error.result.invalid_rows,
                "detalhe": str(error),
            }
            summary |= {
                "situacao": "BLOQUEADO",
                "status": "CRÍTICO",
                "alertas": [alert],
                "linhas_invalidas": error.result.invalid_rows,
                "violacoes": failures.to_dict("records"),
            }
            log.event("batch_blocked", "CRITICAL", lote=name, **alert)
            mlflow.set_tags({"situacao": "BLOQUEADO", "status": "CRÍTICO"})
            mlflow.log_metrics(
                {"linhas_recebidas": len(batch), "linhas_invalidas": error.result.invalid_rows}
            )
            mlflow.end_run("FAILED")
            return summary

        with log.task("escoragem", lote=name, linhas=len(batch)) as scoring:
            scored = model.score(classifier, batch)
        with log.task("drift", lote=name, linhas=len(batch)):
            table = drift.compare(reference_scored, scored)
        with log.task("desempenho", lote=name, linhas=len(batch)):
            metrics = model.performance(scored)
            impact = fairness.disparate_impact(fairness.audit(scored))
            omitted = fairness.not_evaluated(scored)
        features = table.drop(index="PD")["status"]
        drifted = features.index[features == "drift"].tolist()
        watched = features.index[features == "atenção"].tolist()
        metrics |= {
            "psi_score": float(table.loc["PD", "psi"]),
            "impacto_desigual": float(impact.min()),
            "latencia_ms": scoring["latency_ms"],
            **infrastructure(),
        }
        alerts = evaluate_health(metrics, baseline, drifted, watched)
        status = overall_status(alerts)
        for alert in alerts:
            level = "CRITICAL" if alert["nivel"] == "CRÍTICO" else "WARNING"
            log.event("alert", level, lote=name, **alert)
        if omitted:
            log.event("groups_not_evaluated", lote=name, grupos=omitted)
        log.event("batch_processed", lote=name, status=status, alertas=len(alerts))
        mlflow.set_tags(
            {
                "situacao": "PROCESSADO",
                "status": status,
                "variaveis_com_drift": ", ".join(drifted) or "nenhuma",
                "variaveis_em_atencao": ", ".join(watched) or "nenhuma",
                "grupos_nao_avaliados": ", ".join(omitted) or "nenhum",
            }
        )
        mlflow.log_metrics(metrics | {"alertas": len(alerts), "linhas_escoradas": len(batch)})
        mlflow.log_metrics({f"psi.{column}": float(v) for column, v in table["psi"].items()})
        return summary | {
            "situacao": "PROCESSADO",
            "status": status,
            "linhas_escoradas": len(batch),
            "linhas_invalidas": 0,
            "alertas": alerts,
            "grupos_nao_avaliados": omitted,
            "metricas": metrics,
            "psi": table["psi"].round(4).to_dict(),
        }


def run(raw: pd.DataFrame, root: Path = config.ROOT) -> dict:
    """Executa o pipeline inteiro e grava logs, MLflow e relatórios em `root`."""
    reports = root / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    log = PipelineLogger(root / "logs" / "pipeline.jsonl")
    mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
    if mlflow.get_experiment_by_name(config.MLFLOW_EXPERIMENT) is None:
        mlflow.create_experiment(
            config.MLFLOW_EXPERIMENT, artifact_location=(root / "mlartifacts").as_uri()
        )
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)
    log.event("pipeline_started", linhas=len(raw))

    with log.task("limpeza", linhas=len(raw)):
        clean = data_module.clean(raw)
        reference, production = data_module.split(clean)
    with log.task("validacao", lote="referência", linhas=len(reference)):
        contract.enforce(reference, "referência")
    classifier, reference_scored, baseline = _train(reference, reports, log)

    batches = data_module.monthly_batches(production)
    corrupted = simulate.corrupt(batches[0])
    process = lambda name, frame: process_batch(  # noqa: E731
        name, frame, classifier, reference_scored, baseline, log
    )
    blocked = process("lote corrompido", corrupted)
    _save(pd.DataFrame(blocked["violacoes"]), reports / "violacoes_do_contrato.csv", index=False)

    months = [
        simulate.production_batch(batch, intensity, seed=config.SEED + i)
        for i, (batch, intensity) in enumerate(zip(batches, config.BATCH_INTENSITIES, strict=True))
    ]
    summaries = [process(f"mês {i}", batch) for i, batch in enumerate(months, start=1)]

    with log.task("relatorios_evidently", linhas=len(production)):
        for number in (1, len(months)):
            scored = model.score(classifier, months[number - 1])
            table = drift.compare(reference_scored, scored)
            _save(table.rename_axis("variavel"), reports / f"drift_mes_{number}.csv")
            path = reports / f"evidently_mes_{number}.html"
            drift.html_report(reference_scored, scored, path)
            log.event("report_saved", arquivo=path.name)
    with log.task("analise_causal", linhas=len(production)):
        effects = causal.effects(classifier, production)
        _save(effects, reports / "analise_causal.csv")

    result = {
        "trace_id": log.trace_id,
        "linhas_referencia": len(reference),
        "linhas_producao": len(production),
        "linha_de_base": baseline,
        "bloqueado": blocked,
        "meses": summaries,
        "analise_causal": effects.reset_index().to_dict("records"),
    }
    log.event("pipeline_finished", lotes=len(summaries), bloqueados=1)
    events = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    result["tarefas"] = [
        e for e in events if e["trace_id"] == log.trace_id and e["event"].startswith("task_")
    ]
    (reports / "resumo.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    dashboard.write(result, reports / "painel.html")
    with mlflow.start_run(run_name="relatórios"):
        mlflow.log_artifacts(str(reports), "relatorios")
        mlflow.log_artifact(str(log.path), "logs")
    return result


def main() -> None:
    argparse.ArgumentParser(
        prog="credit-monitor",
        description="Baixa os dados, treina o modelo e gera todos os relatórios.",
    ).parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)-8s %(message)s")
    logging.getLogger("credit_monitor").setLevel(logging.INFO)
    data_module.download_raw()
    result = run(data_module.load_raw())
    print("\nLote            Situação     Status    AUC     PSI do score")
    for item in [result["bloqueado"], *result["meses"]]:
        metrics = item.get("metricas")
        numbers = f"{metrics['auc']:.3f}   {metrics['psi_score']:.3f}" if metrics else "-"
        print(f"{item['lote']:<16}{item['situacao']:<13}{item['status']:<10}{numbers}")
    print(f"\nPainel: {config.ROOT / 'reports' / 'painel.html'}")


if __name__ == "__main__":
    main()
