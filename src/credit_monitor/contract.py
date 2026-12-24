"""Etapa 1: contrato de dados. Um lote que viola qualquer regra não chega ao modelo."""

from dataclasses import dataclass

import pandas as pd
import pandera.pandas as pa

from . import config


def _amount(minimum: int | None, maximum: int) -> pa.Column:
    checks = [pa.Check.le(maximum, error=f"valor acima de {maximum}")]
    if minimum is not None:
        checks.append(pa.Check.ge(minimum, error=f"valor abaixo de {minimum}"))
    return pa.Column("int64", checks, nullable=False)


def build_contract(with_target: bool = True) -> pa.DataFrameSchema:
    columns = {
        config.ID_COLUMN: pa.Column(
            str, unique=True, nullable=False, report_duplicates="exclude_first"
        ),
        "LIMIT_BAL": _amount(1, 5_000_000),
        "SEX": pa.Column("int64", pa.Check.isin([1, 2], error="código fora do domínio")),
        "EDUCATION": pa.Column(
            "int64", pa.Check.isin([1, 2, 3, 4], error="código fora do domínio")
        ),
        "MARRIAGE": pa.Column("int64", pa.Check.isin([1, 2, 3], error="código fora do domínio")),
        "AGE": pa.Column("int64", pa.Check.in_range(18, 100, error="idade fora de 18 a 100")),
    }
    columns |= {
        name: pa.Column("int64", pa.Check.in_range(-2, 9, error="atraso fora de -2 a 9"))
        for name in config.PAY_COLUMNS
    }
    # Fatura negativa é crédito do cliente, logo só há limite superior.
    columns |= {name: _amount(None, 10_000_000) for name in config.BILL_COLUMNS}
    columns |= {name: _amount(0, 10_000_000) for name in config.PAID_COLUMNS}
    if with_target:
        columns[config.TARGET] = pa.Column("int64", pa.Check.isin([0, 1]))
    # strict: coluna a mais também quebra o contrato.
    return pa.DataFrameSchema(columns, strict=True)


@dataclass
class ValidationResult:
    batch: str
    rows: int
    invalid_rows: int
    failures: pd.DataFrame

    @property
    def approved(self) -> bool:
        return self.failures.empty

    def summary(self) -> pd.DataFrame:
        """Conta as violações por coluna e regra, sem expor o valor de cada cliente."""
        if self.approved:
            return pd.DataFrame(columns=["coluna", "regra", "violacoes"])
        return (
            self.failures.fillna({"column": "(lote)"})
            .groupby(["column", "check"], sort=False)
            .size()
            .rename_axis(["coluna", "regra"])
            .reset_index(name="violacoes")
        )


class BatchRejectedError(Exception):
    def __init__(self, result: ValidationResult):
        self.result = result
        super().__init__(
            f"lote '{result.batch}' bloqueado: {len(result.summary())} regras violadas, "
            f"{result.invalid_rows} de {result.rows} linhas com erro"
        )


def validate(df: pd.DataFrame, batch: str, with_target: bool = True) -> ValidationResult:
    """Avalia todas as regras de uma vez, para o relatório listar tudo que está errado."""
    if df.empty:
        # Sem linhas, nenhuma regra por coluna é violada, e o lote passaria.
        failure = pd.DataFrame({"column": [None], "check": ["lote vazio"], "index": [None]})
        return ValidationResult(batch, 0, 0, failure)
    try:
        build_contract(with_target).validate(df, lazy=True)
    except pa.errors.SchemaErrors as error:
        cases = error.failure_cases.replace(
            {"check": {"field_uniqueness": "cliente duplicado", "not_nullable": "valor nulo"}}
        )
        return ValidationResult(batch, len(df), cases["index"].dropna().nunique(), cases)
    return ValidationResult(batch, len(df), 0, pd.DataFrame())


def enforce(df: pd.DataFrame, batch: str, with_target: bool = True) -> ValidationResult:
    result = validate(df, batch, with_target)
    if not result.approved:
        raise BatchRejectedError(result)
    return result
