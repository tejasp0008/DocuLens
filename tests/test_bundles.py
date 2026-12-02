"""Labelled bundle generation: determinism, labels and the split."""

from __future__ import annotations

import dataclasses
import hashlib
from pathlib import Path

import pytest

from doculens.data.bundles import (
    MANIFEST_COLUMNS,
    BundleError,
    available_scenarios,
    build_bundle,
    claim_number_history,
    derive_bundle_seed,
    generate_bundles,
    load_bundle,
)
from doculens.rules.engine import RuleEngine
from doculens.rules.models import Decision


def _relocated(config, root: Path):
    """Return the config with every data path moved under ``root``."""
    paths = dataclasses.replace(
        config.paths,
        # root moves too: generated paths are recorded relative to it.
        root=root,
        data_dir=root / "data",
        clean_dir=root / "data" / "clean",
        degraded_dir=root / "data" / "degraded",
        outputs_dir=root / "outputs",
        stages_dir=root / "outputs" / "stages",
        results_dir=root / "results",
    )
    return dataclasses.replace(config, paths=paths)


@pytest.fixture(scope="module")
def generated(config, tmp_path_factory):
    """Generate one bundle per scenario into a temporary tree."""
    root = tmp_path_factory.mktemp("bundles")
    local = _relocated(config, root)
    manifest = generate_bundles(local, n_bundles=len(available_scenarios()), show_progress=False)
    return local, manifest


def _digest(directory: Path) -> str:
    """Return a hash over every generated file in a bundle tree."""
    sha = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_file():
            sha.update(path.relative_to(directory).as_posix().encode("utf-8"))
            sha.update(path.read_bytes())
    return sha.hexdigest()


# ------------------------------------------------------------- determinism


def test_generation_is_deterministic(config, tmp_path):
    first_root, second_root = tmp_path / "a", tmp_path / "b"
    count = len(available_scenarios())
    one = generate_bundles(_relocated(config, first_root), n_bundles=count, show_progress=False)
    two = generate_bundles(_relocated(config, second_root), n_bundles=count, show_progress=False)

    assert one.equals(two)
    assert _digest(first_root / "data" / "bundles") == _digest(second_root / "data" / "bundles")


def test_bundle_seed_depends_only_on_the_identifier():
    assert derive_bundle_seed(42, "bundle_001") == derive_bundle_seed(42, "bundle_001")
    assert derive_bundle_seed(42, "bundle_001") != derive_bundle_seed(42, "bundle_002")
    assert derive_bundle_seed(42, "bundle_001") != derive_bundle_seed(43, "bundle_001")


def test_a_bundle_does_not_depend_on_how_many_came_before(config):
    one = build_bundle("bundle_005", "clean", config)
    two = build_bundle("bundle_005", "clean", config)
    assert one.bundle.model_dump(mode="json") == two.bundle.model_dump(mode="json")


# ------------------------------------------------------------------ labels


def test_the_engine_agrees_with_every_constructed_label(generated):
    """The central check of this session.

    Labels come from how each bundle was built, never from the engine, so a
    disagreement means the generator or the rules are wrong.
    """
    local, manifest = generated
    engine = RuleEngine.from_path(local.rules_path)
    mismatches = []
    for row in manifest.itertuples(index=False):
        bundle, expected, expected_ids, scenario = load_bundle(local.paths.root / row.directory)
        verdict = engine.evaluate(
            bundle, seen_claim_numbers=claim_number_history(manifest, row.bundle_id)
        )
        if verdict.decision is not expected or verdict.cited_rule_ids != tuple(expected_ids):
            mismatches.append(
                f"{scenario}: expected {expected.value}{list(expected_ids)}, "
                f"got {verdict.decision.value}{list(verdict.cited_rule_ids)}"
            )
    assert mismatches == []


def test_every_scenario_is_generated(generated):
    _, manifest = generated
    assert set(manifest["scenario"]) == set(available_scenarios())


def test_every_decision_is_represented(generated):
    _, manifest = generated
    assert set(manifest["expected_decision"]) == {d.value for d in Decision}


def test_accepting_scenarios_cite_no_rule(generated):
    _, manifest = generated
    accepted = manifest[manifest["expected_decision"] == "ACCEPT"]
    assert not accepted.empty
    assert accepted["expected_rule_ids"].fillna("").eq("").all()


def test_non_accepting_scenarios_cite_a_rule(generated):
    _, manifest = generated
    decided = manifest[manifest["expected_decision"] != "ACCEPT"]
    assert not decided.empty
    assert decided["expected_rule_ids"].fillna("").ne("").all()


def test_boundary_scenarios_are_accepted(generated):
    """The near misses must not fire a rule.

    These are what catch a rule written slightly too eagerly: an amount exactly
    at the limit, a loss on the last day of cover, paperwork dated on the first
    day of cover, and a name differing only by word order.
    """
    _, manifest = generated
    boundaries = ("limit_exact", "expiry_same_day", "invoice_on_start_date", "name_reordered")
    rows = manifest[manifest["scenario"].isin(boundaries)]
    assert len(rows) == len(boundaries)
    assert (rows["expected_decision"] == "ACCEPT").all()


# -------------------------------------------------------- manifest and split


def test_manifest_has_the_declared_schema(generated):
    _, manifest = generated
    assert tuple(manifest.columns) == MANIFEST_COLUMNS
    assert manifest["bundle_id"].is_unique
    assert (manifest["n_docs"] >= 2).all()


def test_every_document_is_written_to_disk(generated):
    local, manifest = generated
    for row in manifest.itertuples(index=False):
        directory = local.paths.root / row.directory
        bundle, _, _, _ = load_bundle(directory)
        for document in bundle.documents:
            assert (directory / f"{document.doc_id}.png").is_file()
            assert (directory / f"{document.doc_id}.txt").is_file()
            assert (directory / f"{document.doc_id}.json").is_file()


def test_every_document_is_marked_synthetic(generated):
    local, manifest = generated
    for row in manifest.itertuples(index=False):
        bundle, _, _, _ = load_bundle(local.paths.root / row.directory)
        assert all(document.synthetic is True for document in bundle.documents)


def test_each_bundle_is_in_exactly_one_split(generated):
    _, manifest = generated
    assert manifest["split"].isin({"train", "val", "test"}).all()
    assert len(manifest) == manifest["bundle_id"].nunique()


def test_every_scenario_appears_in_every_split(config, tmp_path):
    """Stratification is the point of the split, not an accident of shuffling.

    A scenario absent from the test split is a rule nobody is measuring.
    """
    local = _relocated(config, tmp_path)
    manifest = generate_bundles(local, n_bundles=60, show_progress=False)
    coverage = manifest.groupby("scenario")["split"].nunique()
    assert (coverage == 3).all(), coverage[coverage != 3].to_dict()


def test_degraded_share_is_respected(config, tmp_path):
    local = _relocated(config, tmp_path)
    manifest = generate_bundles(local, n_bundles=60, show_progress=False)
    degraded = (manifest["degradation"] != "none").sum()
    # The unreadable scenario always degrades, so the floor is the configured
    # share and the ceiling allows for it plus sampling noise.
    assert degraded >= config.bundles.degraded_share * len(manifest) * 0.5
    assert degraded <= config.bundles.degraded_share * len(manifest) + 10


def test_too_few_bundles_is_refused(config, tmp_path):
    local = _relocated(config, tmp_path)
    with pytest.raises(BundleError, match="at least"):
        generate_bundles(local, n_bundles=3, show_progress=False)


def test_unknown_scenario_is_refused(config):
    with pytest.raises(BundleError, match="unknown scenario"):
        build_bundle("bundle_001", "no_such_scenario", config)


def test_claim_number_history_stops_at_the_bundle(generated):
    _, manifest = generated
    second = manifest.iloc[1]["bundle_id"]
    history = claim_number_history(manifest, second)
    assert len(history) == 1
    assert history[0] == manifest.iloc[0]["claim_number"]
