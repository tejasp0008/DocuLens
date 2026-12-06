"""Data-integrity hashing, and the check that catches drift.

The data and corpus found the working tree's corpus had silently drifted from the
committed results. These tests are what makes that loud instead of silent.
They are deliberately fast: hashing a handful of temporary files, not the
corpus, except for one check that verifies the real manifest when it exists.
"""

from __future__ import annotations

import dataclasses

import pytest

from doculens.data.integrity import (
    MANIFEST_COLUMNS,
    IntegrityError,
    build_hash_manifest,
    document_index,
    file_sha256,
    verify,
    write_hash_manifest,
)

EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


def _tiny_tree(config, root):
    """Return a config pointing at a two-file generated tree under ``root``."""
    clean = root / "data" / "clean"
    clean.mkdir(parents=True)
    (clean / "doc_001.txt").write_text("hello\n", encoding="utf-8")
    (clean / "doc_001.png").write_bytes(b"\x89PNG not really")
    # Every root `tracked_roots` looks at must move, or the real project tree
    # leaks into the temporary one and nothing is isolated. `bundles_dir` and
    # the manifests are properties of `data_dir`, so they follow.
    paths = dataclasses.replace(
        config.paths,
        root=root,
        data_dir=root / "data",
        clean_dir=clean,
        degraded_dir=root / "data" / "degraded",
    )
    return dataclasses.replace(config, paths=paths)


def test_file_sha256_matches_the_known_empty_digest(tmp_path):
    path = tmp_path / "empty"
    path.write_bytes(b"")
    assert file_sha256(path) == EMPTY_SHA256


def test_manifest_has_the_declared_schema(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    manifest = build_hash_manifest(local)
    assert tuple(manifest.columns) == MANIFEST_COLUMNS
    assert len(manifest) == 2
    assert manifest["path"].tolist() == ["data/clean/doc_001.png", "data/clean/doc_001.txt"]
    assert (manifest["n_bytes"] > 0).all()


def test_verify_passes_on_untouched_data(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    write_hash_manifest(local)
    report = verify(local, check_generator=False)
    assert report.ok
    assert report.checked == 2
    assert "OK" in report.describe()


def test_verify_detects_a_changed_file(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    write_hash_manifest(local)
    (local.paths.clean_dir / "doc_001.txt").write_text("tampered\n", encoding="utf-8")

    report = verify(local, check_generator=False)
    assert not report.ok
    assert report.changed == ("data/clean/doc_001.txt",)
    message = report.describe()
    assert "FAILED" in message
    assert "data/clean/doc_001.txt" in message
    # The message must say what to do about it, not just that it is wrong.
    assert "doculens hash-data" in message


def test_verify_detects_a_missing_file(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    write_hash_manifest(local)
    (local.paths.clean_dir / "doc_001.png").unlink()

    report = verify(local, check_generator=False)
    assert not report.ok
    assert report.missing == ("data/clean/doc_001.png",)
    assert "missing" in report.describe()


def test_verify_detects_an_unexpected_file(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    write_hash_manifest(local)
    (local.paths.clean_dir / "doc_002.txt").write_text("extra\n", encoding="utf-8")

    report = verify(local, check_generator=False)
    assert not report.ok
    assert report.unexpected == ("data/clean/doc_002.txt",)
    assert "unexpected" in report.describe()


def test_verify_without_a_manifest_says_how_to_make_one(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    with pytest.raises(IntegrityError, match="doculens hash-data"):
        verify(local, check_generator=False)


def test_generator_drift_is_reported_separately(config, tmp_path):
    """Hashes matching is not the same as the generator still reproducing.

    Here the file on disk and the manifest agree with each other, and both are
    wrong: regenerating would produce different text. Only the generator check
    can see this.
    """
    local = _tiny_tree(config, tmp_path)
    manifest_csv = local.paths.manifest_clean
    manifest_csv.write_text(
        "doc_id,doc_type,split,png,txt\n"
        "doc_001,claim_form,train,data/clean/doc_001.png,data/clean/doc_001.txt\n",
        encoding="utf-8",
    )
    write_hash_manifest(local)

    clean = verify(local, check_generator=False)
    assert clean.ok, "the hashes themselves are consistent"

    drifted = verify(local, check_generator=True)
    assert not drifted.ok
    assert drifted.generator_mismatches == ("data/clean/doc_001.txt",)
    assert "regenerating today would not reproduce" in drifted.describe()


# ------------------------------------------- the scope of the generator probe


@pytest.mark.parametrize(
    ("doc_id", "expected"),
    [("doc_001", 0), ("doc_002", 1), ("doc_007", 6), ("doc_060", 59), ("doc_100", 99)],
)
def test_the_generation_index_comes_from_the_document_id(doc_id, expected):
    """The seed and layout of a document are part of its identity.

    `generate_corpus` seeds document n with `seed + n` and picks its layout
    with `doc_types[n % len(doc_types)]`, so the index has to be recovered from
    the id. This module used to take it from a row's *position* in a sliced
    manifest, which is correct only while the manifest is in generation order.
    """
    assert document_index(doc_id) == expected


def test_an_id_without_a_number_is_refused():
    with pytest.raises(ValueError, match="generation index"):
        document_index("doc_final")


def test_the_probe_compares_the_right_document_when_rows_are_reordered(config, tmp_path):
    """Regression: position-based indexing compared the wrong document.

    Two real documents, written to disk correctly, with the manifest rows in
    reverse order. Indexing by position would regenerate doc_002's content for
    doc_001's row and report both as drifted; indexing by identity reports
    neither.
    """
    from doculens.data.generator import generate_document

    clean = tmp_path / "data" / "clean"
    clean.mkdir(parents=True)
    rows = []
    for index, doc_type in enumerate(config.data.doc_types):
        doc_id = f"doc_{index + 1:03d}"
        document = generate_document(doc_id, doc_type, config.seed + index, config.data)
        (clean / f"{doc_id}.txt").write_text(document.text, encoding="utf-8")
        (clean / f"{doc_id}.png").write_bytes(b"\x89PNG placeholder")
        rows.append(f"{doc_id},{doc_type},train,data/clean/{doc_id}.png,data/clean/{doc_id}.txt")

    paths = dataclasses.replace(
        config.paths,
        root=tmp_path,
        data_dir=tmp_path / "data",
        clean_dir=clean,
        degraded_dir=tmp_path / "data" / "degraded",
    )
    local = dataclasses.replace(config, paths=paths)
    # Reversed on purpose: generation order and manifest order now disagree.
    local.paths.manifest_clean.write_text(
        "doc_id,doc_type,split,png,txt\n" + "\n".join(reversed(rows)) + "\n",
        encoding="utf-8",
    )
    write_hash_manifest(local)

    report = verify(local, check_generator=True)
    assert report.generator_mismatches == (), (
        "the probe compared a document against another document's regenerated text"
    )
    assert report.sampled == len(rows)


def test_the_probe_covers_every_document_not_a_sample(config, tmp_path):
    """A probe that under-states its scope is how the drift read as five files.

    The wall-clock defect moved all sixty v1 documents. The probe sampled five,
    named five, and so looked like a five-file problem for several development stages.
    """
    local = _tiny_tree(config, tmp_path)
    local.paths.manifest_clean.write_text(
        "doc_id,doc_type,split,png,txt\n"
        "doc_001,claim_form,train,data/clean/doc_001.png,data/clean/doc_001.txt\n",
        encoding="utf-8",
    )
    write_hash_manifest(local)
    assert verify(local, check_generator=True).sampled == 1

    from doculens.data import integrity

    assert integrity.GENERATOR_SAMPLE is None, "the probe must not be capped again"


# ------------------------------------------------- the repository's own data


@pytest.mark.skipif(
    not (
        __import__("pathlib").Path("data/hashes.csv").is_file()
        and __import__("pathlib").Path("data/clean").is_dir()
    ),
    reason="generated data is not present in this checkout",
)
def test_the_checked_in_hash_manifest_still_holds(config):
    """Guard the real corpus, when a checkout has one.

    Skipped on a fresh clone, where `data/` has not been generated yet.
    """
    report = verify(config, check_generator=True)
    assert report.ok, report.describe()


def test_absence_alone_does_not_count_as_corruption(config, tmp_path):
    """A fresh clone has data it has not generated yet, which is not a failure.

    `make all` runs this check, and a v1-only user who never generates bundles
    must not have their run fail because the bundles are absent.
    """
    local = _tiny_tree(config, tmp_path)
    write_hash_manifest(local)
    (local.paths.clean_dir / "doc_001.png").unlink()

    report = verify(local, check_generator=False)
    assert not report.ok
    assert not report.corrupt
    assert "incomplete" in report.describe()
    assert "not generated yet" in report.describe()


def test_a_changed_file_does_count_as_corruption(config, tmp_path):
    local = _tiny_tree(config, tmp_path)
    write_hash_manifest(local)
    (local.paths.clean_dir / "doc_001.txt").write_text("tampered\n", encoding="utf-8")

    report = verify(local, check_generator=False)
    assert report.corrupt
    assert "FAILED" in report.describe()
