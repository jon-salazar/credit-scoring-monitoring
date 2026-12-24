import pandas as pd
import pytest

from credit_monitor import causal, config, contract, data, drift, model, simulate


@pytest.fixture(scope="module")
def trained(clean):
    reference, production = data.split(clean)
    return model.train(reference), model.score_reference(reference), production


def test_split_keeps_reference_and_production_apart(clean):
    reference, production = data.split(clean)
    assert not set(reference[config.ID_COLUMN]) & set(production[config.ID_COLUMN])
    assert len(reference) + len(production) == len(clean)


def test_only_the_three_columns_change(clean):
    shocked = simulate.perturb_inputs(clean, 1.0)
    changed = [c for c in clean.columns if not shocked[c].equals(clean[c])]
    assert sorted(changed) == sorted(simulate.SHOCKED_COLUMNS)


def test_concept_drift_changes_only_the_target(clean):
    changed = simulate.concept_drift(clean, 1.0)
    assert changed.drop(columns=config.TARGET).equals(clean.drop(columns=config.TARGET))
    assert changed[config.TARGET].mean() > clean[config.TARGET].mean()


def test_drifted_batch_still_respects_the_contract(clean):
    # O contrato pega erro de dado; mudança de distribuição é trabalho do monitor de drift.
    assert contract.validate(simulate.production_batch(clean, 1.0), "drift").approved


def test_zero_intensity_changes_nothing(clean):
    assert simulate.production_batch(clean, 0.0).equals(clean)


def test_monitor_flags_the_shocked_columns_and_not_the_others(trained):
    classifier, reference, production = trained
    calm = drift.compare(reference, model.score(classifier, production))
    assert (calm["status"] != "drift").all()
    shocked = simulate.perturb_inputs(production, 1.0)
    table = drift.compare(reference, model.score(classifier, shocked))
    flagged = set(table.index[table["status"] == "drift"]) - {"PD"}
    assert flagged
    assert flagged <= set(simulate.SHOCKED_COLUMNS)


def test_audit_columns_never_reach_the_model(trained):
    classifier, _, _ = trained
    assert not set(classifier.feature_names_in_) & {*config.AUDIT_COLUMNS, config.ID_COLUMN}


def test_causal_scenarios_use_the_same_clients(clean):
    keys = clean[config.ID_COLUMN]
    for scenario in causal.interventions(clean).values():
        pd.testing.assert_series_equal(scenario[config.ID_COLUMN], keys)


def test_pure_shift_moves_inputs_and_keeps_behaviour(clean):
    shocked = simulate.perturb_inputs(clean, 1.0, ["PAY_1"])
    shifted = simulate.covariate_shift(clean, shocked)
    share = lambda df: (df["PAY_1"] > 0).mean()  # noqa: E731
    assert share(shifted) == pytest.approx(share(shocked), abs=0.03)
    # Nenhuma linha é editada: todas existem na base original, com o mesmo rótulo.
    original = clean.set_index(config.ID_COLUMN)
    pd.testing.assert_frame_equal(
        shifted.set_index(config.ID_COLUMN), original.loc[shifted[config.ID_COLUMN]]
    )
    # A perturbação com rótulo fixo, ao contrário, muda o risco de quem exibe atraso.
    risk = lambda df: df.loc[df["PAY_1"] > 0, config.TARGET].mean()  # noqa: E731
    assert risk(shocked) < risk(clean) - 0.05
