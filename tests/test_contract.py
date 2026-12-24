import pandas as pd
import pytest

from credit_monitor import contract, simulate


def test_clean_data_passes(clean):
    assert contract.validate(clean, "limpo").approved


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("AGE", 17),
        ("AGE", 101),
        ("LIMIT_BAL", 0),
        ("PAY_1", 10),
        ("EDUCATION", 5),
        ("PAY_AMT1", -1),
        ("DEFAULT", 2),
    ],
)
def test_value_out_of_range_is_caught(clean, column, value):
    bad = clean.head(50).copy()
    bad.loc[3, column] = value
    result = contract.validate(bad, "ruim")
    assert result.invalid_rows == 1
    assert result.summary()["coluna"].tolist() == [column]


def test_null_limit_is_caught(clean):
    bad = clean.head(50).astype({"LIMIT_BAL": "float64"})
    bad.loc[3, "LIMIT_BAL"] = None
    assert "valor nulo" in contract.validate(bad, "ruim").summary()["regra"].tolist()


def test_repeated_client_is_caught(clean):
    bad = pd.concat([clean.head(50), clean.head(1)], ignore_index=True)
    result = contract.validate(bad, "ruim")
    assert result.summary()["regra"].tolist() == ["cliente duplicado"]
    assert result.invalid_rows == 1


def test_missing_and_extra_columns_are_caught(clean):
    assert not contract.validate(clean.drop(columns="AGE"), "falta").approved
    assert not contract.validate(clean.assign(CPF="0"), "sobra").approved


def test_corrupted_batch_is_blocked(clean):
    with pytest.raises(contract.BatchRejectedError) as caught:
        contract.enforce(simulate.corrupt(clean.head(500)), "corrompido")
    broken = set(caught.value.result.summary()["coluna"])
    assert {"AGE", "PAY_1", "EDUCATION", "PAY_AMT1", "LIMIT_BAL", "CLIENT_KEY"} <= broken


def test_summary_does_not_expose_client_values(clean):
    summary = contract.validate(simulate.corrupt(clean.head(500)), "corrompido").summary()
    assert list(summary.columns) == ["coluna", "regra", "violacoes"]


def test_empty_batch_is_blocked(clean):
    result = contract.validate(clean.head(0), "vazio")
    assert not result.approved
    assert result.summary()["regra"].tolist() == ["lote vazio"]
