"""Training provenance: the sidecar, the seed label and the per-run merge."""

from __future__ import annotations

import json

import numpy as np

from doculens.vision.base import Prediction
from doculens.vision.provenance import (
    SEED_UNRECORDED,
    seed_of,
    sha256_file,
    sidecar_path,
    validation_scorer,
    write_sidecar,
)


class Fixed:
    """A classifier that always says ``a`` with a known probability."""

    def predict(self, image):
        return Prediction(doc_type="a", confidence=0.8, scores={"a": 0.8, "b": 0.2})


def test_validation_scorer_returns_accuracy_and_mean_nll():
    score = validation_scorer(Fixed(), [np.zeros((2, 2))] * 2, ["a", "b"])
    accuracy, loss = score()
    assert accuracy == 0.5
    assert abs(loss - (-np.log(0.8) - np.log(0.2)) / 2) < 1e-9


def test_sidecar_round_trip_and_unrecorded_default(tmp_path):
    weights = tmp_path / "w.pt"
    weights.write_bytes(b"x")
    assert seed_of(weights) == SEED_UNRECORDED
    out = write_sidecar(weights, {"seed": 7, "final_val_accuracy": 1.0})
    assert out == sidecar_path(weights)
    record = json.loads(out.read_text())
    assert record["seed"] == 7 and "timestamp_utc" in record
    assert seed_of(weights) == "7"
    assert sha256_file(tmp_path / "missing") == "absent"
