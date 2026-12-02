"""The layout classifier: protocol, determinism, marker masking, metrics.

Kept fast by using a tiny fixture corpus rather than the real one: what is
under test is the contract and the harness, not whether a ResNet converges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from doculens.data.generator import SPECIMEN_MARK, generate_document, marker_band, mask_marker
from doculens.vision.base import ClassifierError, DocumentClassifier, Prediction
from doculens.vision.baseline import FEATURE_COUNT, BaselineClassifier, features
from doculens.vision.dataset import assign_split, conditions, derive_sample_seed
from doculens.vision.evaluate import (
    MARKER_MASKED,
    MARKER_PRESENT,
    RESULT_COLUMNS,
    accuracy,
    by_condition,
    confusion,
    macro_f1,
    marker_gap,
)
from doculens.vision.registry import CLASSIFIERS, build_classifier

TYPES = ("claim_form", "invoice", "pan_card")


@pytest.fixture(scope="module")
def pages(config):
    """Two rendered pages per layout, enough to fit a tiny model."""
    return {
        doc_type: [
            generate_document(f"{doc_type}_{i}", doc_type, seed=100 + i, data=config.data).image
            for i in range(2)
        ]
        for doc_type in TYPES
    }


@pytest.fixture(scope="module")
def trained(config, pages):
    images = [img for imgs in pages.values() for img in imgs]
    labels = [t for t, imgs in pages.items() for _ in imgs]
    model = BaselineClassifier(seed=config.seed)
    model.fit(images, labels)
    return model


# ----------------------------------------------------------------- contract


def test_the_baseline_satisfies_the_protocol(trained):
    assert isinstance(trained, DocumentClassifier)


def test_prediction_is_a_validated_model(trained, pages):
    prediction = trained.predict(pages["invoice"][0])
    assert isinstance(prediction, Prediction)
    assert 0.0 <= prediction.confidence <= 1.0
    assert prediction.doc_type in TYPES
    assert pytest.approx(sum(prediction.scores.values()), abs=1e-6) == 1.0


def test_predictions_are_labelled_with_model_and_version(trained, pages):
    prediction = trained.predict(pages["invoice"][0])
    assert prediction.model == "baseline_layout"
    assert "sklearn" in prediction.model_version


def test_an_untrained_classifier_refuses_to_predict(config, pages):
    with pytest.raises(ClassifierError, match="not trained"):
        BaselineClassifier(seed=config.seed).predict(pages["invoice"][0])


def test_one_class_is_refused(config, pages):
    with pytest.raises(ClassifierError, match="at least two classes"):
        BaselineClassifier(seed=config.seed).fit(pages["invoice"], ["invoice", "invoice"])


def test_an_unknown_classifier_is_refused(config):
    with pytest.raises(ClassifierError, match="unknown classifier"):
        build_classifier(config, "telepathy")


def test_the_registry_builds_both_implementations(config):
    assert set(CLASSIFIERS) == {"baseline", "cnn"}
    assert build_classifier(config, "baseline").name == "baseline_layout"


# -------------------------------------------------------------- determinism


def test_training_is_seeded_and_reproducible(config, pages):
    images = [img for imgs in pages.values() for img in imgs]
    labels = [t for t, imgs in pages.items() for _ in imgs]
    first, second = BaselineClassifier(seed=42), BaselineClassifier(seed=42)
    first.fit(images, labels)
    second.fit(images, labels)

    probe = pages["pan_card"][0]
    assert first.predict(probe).scores == second.predict(probe).scores


def test_prediction_is_stable_across_calls(trained, pages):
    probe = pages["claim_form"][1]
    assert trained.predict(probe).scores == trained.predict(probe).scores


def test_sample_seeds_depend_only_on_type_and_index():
    assert derive_sample_seed(42, "invoice", 3) == derive_sample_seed(42, "invoice", 3)
    assert derive_sample_seed(42, "invoice", 3) != derive_sample_seed(42, "invoice", 4)
    assert derive_sample_seed(42, "invoice", 3) != derive_sample_seed(42, "pan_card", 3)


def test_save_and_load_round_trip(trained, pages, tmp_path):
    path = tmp_path / "model.pkl"
    trained.save(path)
    restored = BaselineClassifier()
    restored.load(path)
    probe = pages["invoice"][1]
    assert restored.predict(probe).scores == trained.predict(probe).scores


def test_loading_a_missing_model_is_refused(tmp_path):
    with pytest.raises(ClassifierError, match="no trained baseline"):
        BaselineClassifier().load(tmp_path / "absent.pkl")


# ------------------------------------------------------------------ features


def test_features_have_the_declared_width(config, pages):
    vector = features(pages["invoice"][0])
    assert vector.shape == (FEATURE_COUNT,)
    assert vector.dtype == np.float32


def test_features_are_normalised_against_page_size(config, pages):
    """Scale-invariance: a resized page must not become a different document."""
    import cv2

    page = pages["invoice"][0]
    half = cv2.resize(page, (page.shape[1] // 2, page.shape[0] // 2))
    assert np.allclose(features(page), features(half), atol=0.05)


def test_a_blank_page_yields_finite_features():
    blank = np.full((400, 300), 255, dtype=np.uint8)
    vector = features(blank)
    assert np.all(np.isfinite(vector))


# ------------------------------------------------------------ marker masking


@pytest.mark.parametrize("doc_type", ("pan_card", "driving_licence"))
def test_identity_layouts_carry_the_marker(config, doc_type):
    document = generate_document("d", doc_type, seed=1, data=config.data)
    assert SPECIMEN_MARK in document.text


def test_masking_removes_the_marker_pixels(config):
    document = generate_document("d", "pan_card", seed=1, data=config.data)
    top, bottom = marker_band(config.data)
    masked = mask_marker(document.image, config.data)

    assert (document.image[top:bottom] < 200).any(), "the band should contain the marker"
    assert (masked[top:bottom] == config.data.canvas.background).all()


def test_masking_leaves_the_rest_of_the_page_untouched(config):
    document = generate_document("d", "pan_card", seed=1, data=config.data)
    top, bottom = marker_band(config.data)
    masked = mask_marker(document.image, config.data)

    assert np.array_equal(masked[:top], document.image[:top])
    assert np.array_equal(masked[bottom:], document.image[bottom:])


def test_masking_does_not_mutate_the_input(config):
    document = generate_document("d", "pan_card", seed=1, data=config.data)
    before = document.image.copy()
    mask_marker(document.image, config.data)
    assert np.array_equal(document.image, before)


@pytest.mark.parametrize("doc_type", ("claim_form", "invoice", "repair_estimate"))
def test_masking_is_a_no_op_on_layouts_without_a_marker(config, doc_type):
    """On non-identity layouts the marker band falls on blank paper.

    Those layouts put a spacer where the identity layouts put the marker, so
    the band holds no ink and masking returns a byte-identical page. This is
    why the ablation's "other layouts" gap is exactly 0.000: the two arms are
    the *same images*, not a model proving robustness. Asserting it here stops
    that control being mistaken for a result.
    """
    document = generate_document("d", doc_type, seed=1, data=config.data)
    top, bottom = marker_band(config.data)

    assert (document.image[top:bottom] >= 200).all(), "band should be blank on this layout"
    assert np.array_equal(mask_marker(document.image, config.data), document.image)


# -------------------------------------------------------------------- splits


def test_split_assignment_covers_all_three(config):
    assigned = [assign_split(i, 10, config.classifier.data) for i in range(10)]
    assert set(assigned) == {"train", "val", "test"}


def test_split_assignment_is_deterministic(config):
    first = [assign_split(i, 7, config.classifier.data) for i in range(7)]
    second = [assign_split(i, 7, config.classifier.data) for i in range(7)]
    assert first == second


def test_conditions_include_the_clean_page_first(config):
    pairs = conditions(config)
    assert pairs[0] == ("none", 0)
    assert len(pairs) == 1 + sum(len(d.levels) for d in config.degradations.values())


# ------------------------------------------------------------------ metrics


@pytest.fixture
def toy_results():
    rows = []
    for marker, correct_identity in ((MARKER_PRESENT, 1), (MARKER_MASKED, 0)):
        for true_type in ("pan_card", "invoice"):
            correct = correct_identity if true_type == "pan_card" else 1
            rows.append(
                {
                    "doc_id": f"{true_type}_1",
                    "true_type": true_type,
                    "predicted_type": true_type if correct else "invoice",
                    "correct": correct,
                    "confidence": 0.9,
                    "degradation": "none",
                    "level": 0,
                    "marker": marker,
                    "model": "toy",
                    "model_version": "0",
                }
            )
    return pd.DataFrame(rows, columns=list(RESULT_COLUMNS))


def test_accuracy_and_macro_f1(toy_results):
    present = toy_results[toy_results["marker"] == MARKER_PRESENT]
    assert accuracy(present) == 1.0
    assert macro_f1(present, ("pan_card", "invoice")) == 1.0


def test_confusion_matrix_includes_every_class(toy_results):
    matrix = confusion(toy_results, ("pan_card", "invoice", "claim_form"))
    assert list(matrix.index) == ["pan_card", "invoice", "claim_form"]
    assert matrix.loc["claim_form"].sum() == 0


def test_marker_gap_separates_identity_from_the_rest(toy_results):
    gap = marker_gap(toy_results).set_index("scope")
    assert gap.loc["identity layouts only", "gap"] == 1.0
    # The control: masking must not change classes that never had a marker.
    assert gap.loc["other layouts", "gap"] == 0.0


def test_by_condition_reports_sample_counts(toy_results):
    table = by_condition(toy_results)
    assert set(table.columns) == {"degradation", "level", "accuracy", "n"}
    assert table["n"].sum() == len(toy_results)


def test_empty_results_report_nan_not_zero():
    """An unmeasured metric must not read as a measured zero."""
    empty = pd.DataFrame(columns=list(RESULT_COLUMNS))
    assert np.isnan(accuracy(empty))
    assert np.isnan(macro_f1(empty, TYPES))


# ------------------------------------------------------------------- the CNN

timm = pytest.importorskip("timm", reason="the CNN needs the ml extra")


def test_the_cnn_satisfies_the_protocol(config):
    from doculens.vision.cnn import CNNClassifier

    assert isinstance(CNNClassifier(classes=TYPES), DocumentClassifier)


def test_cnn_preprocessing_shape_and_normalisation(config, pages):
    from doculens.vision.cnn import preprocess

    tensor = preprocess(pages["invoice"][0], 64)
    assert tensor.shape == (3, 64, 64)
    assert tensor.dtype == np.float32
    assert -5.0 < float(tensor.mean()) < 5.0


def test_cnn_device_resolution_never_invents_hardware(config):
    from doculens.vision.cnn import resolve_device

    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") in {"cpu", "mps", "cuda"}


def test_an_untrained_cnn_refuses_to_predict(config, pages):
    from doculens.vision.cnn import CNNClassifier

    with pytest.raises(ClassifierError, match="not trained"):
        CNNClassifier(classes=TYPES).predict(pages["invoice"][0])


def test_an_untrained_cnn_refuses_to_save(config, tmp_path):
    from doculens.vision.cnn import CNNClassifier

    with pytest.raises(ClassifierError, match="nothing to save"):
        CNNClassifier(classes=TYPES).save(tmp_path / "m.pt")
