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
    """The central check of the bundle generator.

    Labels come from how each bundle was built, never from the engine, so a
    disagreement means the generator or the rules are wrong.
    """
    local, manifest = generated
    engine = RuleEngine.from_path(local.rules_path)
    mismatches = []
    for row in manifest.itertuples(index=False):
        loaded = load_bundle(local.paths.root / row.directory)
        verdict = engine.evaluate(
            loaded.bundle, seen_claim_numbers=claim_number_history(manifest, row.bundle_id)
        )
        if (
            verdict.decision is not loaded.expected_decision
            or verdict.cited_rule_ids != loaded.expected_deciding_rule_ids
            or verdict.all_rule_ids != loaded.expected_rule_ids
        ):
            mismatches.append(
                f"{loaded.scenario}: expected {loaded.expected_decision.value} "
                f"deciding={list(loaded.expected_deciding_rule_ids)} "
                f"all={list(loaded.expected_rule_ids)}, got {verdict.decision.value} "
                f"deciding={list(verdict.cited_rule_ids)} all={list(verdict.all_rule_ids)}"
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
        for document in load_bundle(directory).bundle.documents:
            assert (directory / f"{document.doc_id}.png").is_file()
            assert (directory / f"{document.doc_id}.txt").is_file()
            assert (directory / f"{document.doc_id}.json").is_file()


def test_every_document_is_marked_synthetic(generated):
    local, manifest = generated
    for row in manifest.itertuples(index=False):
        loaded = load_bundle(local.paths.root / row.directory)
        assert all(document.synthetic is True for document in loaded.bundle.documents)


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


# ---------------------------------------------------------------- 1b: scale


def test_accept_share_stays_in_the_required_band(generated):
    """ACCEPT must stay between 25% and 40% of the corpus.

    Too few and the engine is never asked to let anything through; too many and
    the rule-firing cases are under-represented.
    """
    _, manifest = generated
    share = (manifest["expected_decision"] == "ACCEPT").mean()
    assert 0.25 <= share <= 0.40, f"ACCEPT share is {share:.1%}"


def test_scenarios_stay_equally_represented(generated):
    """Round-robin assignment keeps every scenario within one bundle."""
    _, manifest = generated
    counts = manifest["scenario"].value_counts()
    assert counts.max() - counts.min() <= 1


def test_the_default_bundle_count_is_the_configured_scale(config):
    assert config.bundles.n_bundles == 300


# ------------------------------------------------------------ 1b: multi-rule


def test_multi_rule_bundles_are_generated(generated):
    _, manifest = generated
    multi = manifest[manifest["n_rules"] > 1]
    assert not multi.empty
    assert set(multi["scenario"]) == {
        "expired_and_name_mismatch",
        "above_limit_and_duplicate",
        "unreadable_and_expired",
        "expired_and_invoice_before_start",
    }


def test_multi_rule_labels_record_every_firing_rule(generated):
    _, manifest = generated
    for row in manifest[manifest["n_rules"] > 1].itertuples(index=False):
        firing = row.expected_rule_ids.split(";")
        deciding = row.expected_deciding_rule_ids.split(";")
        assert len(firing) == row.n_rules >= 2
        assert set(deciding) <= set(firing)


def test_escalating_multi_rule_bundles_cite_only_the_escalation(generated):
    """The deciding subset is narrower than the firing set where severities mix."""
    _, manifest = generated
    rows = manifest[
        manifest["scenario"].isin(
            ["expired_and_name_mismatch", "above_limit_and_duplicate", "unreadable_and_expired"]
        )
    ]
    assert not rows.empty
    for row in rows.itertuples(index=False):
        assert row.expected_decision == "ESCALATE"
        assert len(row.expected_deciding_rule_ids.split(";")) == 1
        assert row.n_rules == 2


def test_equal_severity_multi_rule_bundles_cite_both(generated):
    """Two rejections both justify the rejection, so both are cited."""
    _, manifest = generated
    rows = manifest[manifest["scenario"] == "expired_and_invoice_before_start"]
    assert not rows.empty
    for row in rows.itertuples(index=False):
        assert row.expected_decision == "REJECT"
        assert sorted(row.expected_deciding_rule_ids.split(";")) == ["POL-008", "POL-011"]


@pytest.mark.skipif(
    not Path("data/manifest_bundles.csv").is_file(),
    reason="bundles have not been generated in this checkout",
)
def test_the_generated_corpus_meets_the_scale_requirements(config):
    """Check the corpus actually on disk, at its configured 300-bundle scale.

    The fixtures above generate a small tree for speed; this reads the real
    manifest so the scale requirement is verified at scale without a second
    300-bundle render.
    """
    import pandas as pd

    manifest = pd.read_csv("data/manifest_bundles.csv")
    assert len(manifest) == config.bundles.n_bundles
    share = (manifest["expected_decision"] == "ACCEPT").mean()
    assert 0.25 <= share <= 0.40, f"ACCEPT share is {share:.1%}"
    coverage = manifest.groupby("scenario")["split"].nunique()
    assert (coverage == 3).all(), coverage[coverage != 3].to_dict()
    assert (manifest["n_rules"] > 1).sum() > 0


# ------------------------------------------------- indexing bundle documents


def test_the_document_manifest_indexes_every_page_of_every_bundle(generated):
    """One row per document, not per bundle."""
    from doculens.data.bundles import document_manifest

    config, manifest = generated
    documents = document_manifest(config)
    assert len(documents) == int(manifest["n_docs"].sum())
    assert set(documents["bundle_id"]) == set(manifest["bundle_id"])


def test_the_document_manifest_has_the_columns_the_ocr_harness_needs(generated):
    """It is consumed by the same resumable comparison as the corpus manifest."""
    from doculens.data.bundles import document_manifest

    config, _ = generated
    documents = document_manifest(config)
    required = {
        "doc_id",
        "doc_type",
        "split",
        "degradation",
        "level",
        "image",
        "txt",
        "json",
        "bundle_id",
    }
    assert required <= set(documents.columns)


def test_every_indexed_path_exists_and_is_repository_relative(generated):
    """A path that does not resolve would fail deep inside the OCR loop."""
    from doculens.data.bundles import document_manifest

    config, _ = generated
    documents = document_manifest(config)
    for row in documents.itertuples(index=False):
        for column in ("image", "txt", "json"):
            value = Path(getattr(row, column))
            assert not value.is_absolute(), f"{column} should be relative: {value}"
            assert (config.paths.root / value).is_file(), f"missing {value}"


def test_the_condition_comes_from_the_bundle_not_the_filename(generated):
    """Bundle pages are named plainly; only the manifest knows the condition."""
    from doculens.data.bundles import document_manifest

    config, manifest = generated
    documents = document_manifest(config)
    expected = manifest.set_index("bundle_id")[["degradation", "level"]]
    for row in documents.itertuples(index=False):
        assert row.degradation == expected.loc[row.bundle_id, "degradation"]
        assert int(row.level) == int(expected.loc[row.bundle_id, "level"])


def test_filtering_by_split_keeps_only_that_split(generated):
    from doculens.data.bundles import document_manifest

    config, manifest = generated
    present = sorted(manifest["split"].unique())
    assert present, "the fixture generated no bundles"
    for split in present:
        documents = document_manifest(config, split)
        assert set(documents["split"]) == {split}


def test_a_split_with_no_bundles_is_an_error_not_an_empty_frame(generated):
    """Loud beats silent: an empty frame would score zero documents and pass.

    The whole point of a held-out run is that it reports a number from data
    the extractor has not seen. A run that quietly evaluated nothing would
    report a perfect-looking table over no rows.
    """
    from doculens.data.bundles import document_manifest

    config, _ = generated
    with pytest.raises(FileNotFoundError, match="no bundle documents found"):
        document_manifest(config, "no_such_split")


def test_the_indexed_doc_types_carry_the_identity_layouts(generated):
    """The reason this index exists: these layouts are bundle-only."""
    from doculens.data.bundles import document_manifest

    config, _ = generated
    documents = document_manifest(config)
    assert {"claim_form"} <= set(documents["doc_type"])
    identity = {"pan_card", "driving_licence"} & set(documents["doc_type"])
    assert identity, "no identity document was indexed; KYC bundles need one"


def test_a_missing_bundle_manifest_is_an_explicit_error(config, tmp_path):
    """Better than an empty frame that silently scores nothing."""
    import dataclasses

    from doculens.data.bundles import document_manifest

    relocated = _relocated(config, tmp_path)
    with pytest.raises(FileNotFoundError, match="generate-bundles"):
        document_manifest(relocated)
    del dataclasses
