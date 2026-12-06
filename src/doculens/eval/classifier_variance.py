"""Variance of the CNN document classifier across training seeds.

One trained network is one draw. These functions turn the per-seed result
files into the summary the model card quotes: mean, spread, per-condition
ranges, marker dependence per seed, a document-level bootstrap against the
baseline, and an ablation on DIP-enhanced pages. The selection rule (best
validation accuracy, ties by lower validation loss) reads sidecars only.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from doculens.config import Config
from doculens.vision.evaluate import macro_f1

logger = logging.getLogger(__name__)

SEEDS = tuple(str(i) for i in range(1, 11))
IDENTITY = ("pan_card", "driving_licence")
CNN = "cnn_resnet18"
CLASSES = ("claim_form", "driving_licence", "invoice", "pan_card", "repair_estimate")


def load_runs(config: Config) -> pd.DataFrame:
    """Load every per-run result file into one frame with a string ``seed``.

    Args:
        config: Validated configuration.

    Returns:
        Long-format rows for the baseline, the unrecorded run and all seeds.
    """
    folder = config.paths.results_dir / "classifier_runs"
    frames = [pd.read_csv(f, dtype={"seed": str}) for f in sorted(folder.glob("*.csv"))]
    return pd.concat(frames, ignore_index=True)


def select_seed(seeds_dir: Path, seeds: tuple[str, ...] = SEEDS) -> tuple[str, pd.DataFrame]:
    """Apply the selection rule using validation figures only.

    Args:
        seeds_dir: Folder of ``classifier_cnn_seedN.json`` sidecars.
        seeds: Seeds to consider.

    Returns:
        ``(chosen_seed, table)`` with validation accuracy and loss per seed.
    """
    rows = []
    for seed in seeds:
        record = json.loads((seeds_dir / f"classifier_cnn_seed{seed}.json").read_text("utf-8"))
        rows.append(
            {
                "seed": seed,
                "val_accuracy": record["final_val_accuracy"],
                "val_loss": record["final_val_loss"],
            }
        )
    table = pd.DataFrame(rows)
    best = table.sort_values(["val_accuracy", "val_loss"], ascending=[False, True]).iloc[0]
    return str(best["seed"]), table


def _present(runs: pd.DataFrame, model: str = CNN) -> pd.DataFrame:
    return runs[(runs["model"] == model) & (runs["marker"] == "present")]


def per_seed(runs: pd.DataFrame) -> pd.DataFrame:
    """Test accuracy and macro-F1 per CNN seed, marker present.

    Args:
        runs: Output of :func:`load_runs`.

    Returns:
        One row per seed in :data:`SEEDS`.
    """
    present = _present(runs)
    rows = [
        {
            "seed": seed,
            "accuracy": float(g["correct"].mean()),
            "macro_f1": macro_f1(g, CLASSES),
        }
        for seed, g in present[present["seed"].isin(SEEDS)].groupby("seed")
    ]
    return (
        pd.DataFrame(rows).sort_values("seed", key=lambda s: s.astype(int)).reset_index(drop=True)
    )


def spread(
    table: pd.DataFrame, columns: tuple[str, ...] = ("accuracy", "macro_f1")
) -> pd.DataFrame:
    """Mean, sample standard deviation, min and max of each column.

    Args:
        table: Per-seed table.
        columns: Columns to summarise.

    Returns:
        One row per column.
    """
    return pd.DataFrame(
        [
            {
                "metric": c,
                "mean": table[c].mean(),
                "std": table[c].std(ddof=1),
                "min": table[c].min(),
                "max": table[c].max(),
                "n_seeds": len(table),
            }
            for c in columns
        ]
    )


def per_condition(runs: pd.DataFrame, model: str = CNN) -> pd.DataFrame:
    """Accuracy per capture condition: mean, min, max across the ten seeds.

    Args:
        runs: Output of :func:`load_runs`.
        model: Model name.

    Returns:
        One row per (degradation, level).
    """
    present = _present(runs, model)
    present = present[present["seed"].isin(SEEDS)] if model == CNN else present
    by = present.groupby(["seed", "degradation", "level"])["correct"].mean().reset_index()
    return by.groupby(["degradation", "level"])["correct"].agg(["mean", "min", "max"]).reset_index()


def marker_gap_identity(runs: pd.DataFrame) -> pd.DataFrame:
    """Marker-present minus marker-masked accuracy on the identity layouts, per seed.

    Args:
        runs: Output of :func:`load_runs`.

    Returns:
        One row per seed with the gap in points of accuracy.
    """
    cnn = runs[(runs["model"] == CNN) & runs["seed"].isin(SEEDS)]
    cnn = cnn[cnn["true_type"].isin(IDENTITY)]
    acc = cnn.groupby(["seed", "marker"])["correct"].mean().unstack()
    acc["gap"] = acc["present"] - acc["masked"]
    return acc.reset_index().sort_values("seed", key=lambda s: s.astype(int))


def bootstrap_difference(
    runs: pd.DataFrame, n_resamples: int = 10000, seed: int = 42
) -> dict[str, float]:
    """Document-level bootstrap of CNN minus baseline accuracy.

    The unit is the test *document*, not the page-condition: the 560
    page-conditions are 35 documents degraded 16 ways. Each document's score
    is its accuracy over the 16 conditions; the CNN's is also averaged over the
    ten seeds.

    Args:
        runs: Output of :func:`load_runs`.
        n_resamples: Bootstrap resamples.
        seed: Resampling seed.

    Returns:
        Point estimates and 95% percentile intervals.
    """
    cnn = _present(runs)
    cnn = cnn[cnn["seed"].isin(SEEDS)].groupby("doc_id")["correct"].mean()
    base = _present(runs, "baseline_layout").groupby("doc_id")["correct"].mean()
    docs = cnn.index.intersection(base.index)
    c, b = cnn.loc[docs].to_numpy(), base.loc[docs].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(docs), size=(n_resamples, len(docs)))
    diff = (c[idx] - b[idx]).mean(axis=1)
    cnn_only = c[idx].mean(axis=1)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    clo, chi = np.percentile(cnn_only, [2.5, 97.5])
    return {
        "n_documents": float(len(docs)),
        "cnn_mean_accuracy": float(c.mean()),
        "cnn_ci_low": float(clo),
        "cnn_ci_high": float(chi),
        "baseline_accuracy": float(b.mean()),
        "difference": float((c - b).mean()),
        "diff_ci_low": float(lo),
        "diff_ci_high": float(hi),
    }


def confusion(runs: pd.DataFrame, seed: str) -> pd.DataFrame:
    """Confusion matrix for one seed, marker present.

    Args:
        runs: Output of :func:`load_runs`.
        seed: Seed label.

    Returns:
        Rows true, columns predicted.
    """
    g = _present(runs)
    g = g[g["seed"] == seed]
    return pd.crosstab(g["true_type"], g["predicted_type"]).reindex(
        index=CLASSES, columns=CLASSES, fill_value=0
    )


# ------------------------------------------------------------------ ablation


def enhancement_pipeline():
    """CLAHE then deskew, from the project's registered stages."""
    from doculens.dip.registry import build_pipeline

    return build_pipeline(
        "classifier_enhance",
        [
            {"stage": "grayscale"},
            {"stage": "clahe", "params": {"clip_limit": 2.0, "tile_grid_size": [8, 8]}},
            {"stage": "deskew", "params": {"max_abs_angle_deg": 15.0, "border_value": 255}},
        ],
    )


def cache_enhanced(config: Config, cache_dir: Path) -> int:
    """Write every test page's enhanced version once.

    Args:
        config: Validated configuration.
        cache_dir: Output folder.

    Returns:
        Number of images written (existing ones are kept).
    """
    import cv2

    from doculens.vision.dataset import conditions, degrade, load_image, load_manifest, samples

    pipeline = enhancement_pipeline()
    cache_dir.mkdir(parents=True, exist_ok=True)
    written = 0
    for sample in samples(load_manifest(config), "test"):
        clean = load_image(config, sample)
        for degradation, level in conditions(config):
            target = cache_dir / f"{sample.doc_id}__{degradation}{level}.png"
            if target.is_file():
                continue
            page = degrade(config, clean, sample.doc_id, degradation, level)
            cv2.imwrite(str(target), pipeline(page))
            written += 1
    return written


def evaluate_enhanced(config: Config, seeds_dir: Path, cache_dir: Path) -> pd.DataFrame:
    """Classify the cached enhanced pages with every seed's weights.

    Args:
        config: Validated configuration.
        seeds_dir: Folder with ``classifier_cnn_seedN.pt``.
        cache_dir: Folder written by :func:`cache_enhanced`.

    Returns:
        Long-format rows (marker present only) with ``seed`` and ``source``.
    """
    import cv2

    from doculens.vision.dataset import conditions, load_manifest, samples
    from doculens.vision.registry import build_classifier

    samples = samples(load_manifest(config), "test")
    pairs = conditions(config)
    rows = []
    for seed in SEEDS:
        classifier = build_classifier(config, "cnn")
        classifier.load(seeds_dir / f"classifier_cnn_seed{seed}.pt")
        for sample in samples:
            for degradation, level in pairs:
                page = cv2.imread(str(cache_dir / f"{sample.doc_id}__{degradation}{level}.png"))
                prediction = classifier.predict(page)
                rows.append(
                    {
                        "seed": seed,
                        "doc_id": sample.doc_id,
                        "true_type": sample.doc_type,
                        "predicted_type": prediction.doc_type,
                        "correct": int(prediction.doc_type == sample.doc_type),
                        "degradation": degradation,
                        "level": level,
                    }
                )
    return pd.DataFrame(rows)


def ablation_table(runs: pd.DataFrame, enhanced: pd.DataFrame) -> pd.DataFrame:
    """Raw against enhanced accuracy per condition, mean and range over seeds.

    Args:
        runs: Output of :func:`load_runs`.
        enhanced: Output of :func:`evaluate_enhanced`.

    Returns:
        One row per condition with both arms, the change in the mean, and
        whether the two seed ranges are disjoint (a change larger than the
        seed spread, by the strictest reading).
    """
    raw = per_condition(runs).rename(
        columns={"mean": "raw_mean", "min": "raw_min", "max": "raw_max"}
    )
    eh = enhanced.groupby(["seed", "degradation", "level"])["correct"].mean().reset_index()
    eh = (
        eh.groupby(["degradation", "level"])["correct"]
        .agg(enh_mean="mean", enh_min="min", enh_max="max")
        .reset_index()
    )
    table = raw.merge(eh, on=["degradation", "level"])
    present = _present(runs)
    present = present[present["seed"].isin(SEEDS)]
    sd = (
        present.groupby(["seed", "degradation", "level"])["correct"]
        .mean()
        .reset_index()
        .groupby(["degradation", "level"])["correct"]
        .std(ddof=1)
        .rename("raw_seed_std")
        .reset_index()
    )
    table = table.merge(sd, on=["degradation", "level"])
    table["delta_mean"] = table["enh_mean"] - table["raw_mean"]
    table["delta_exceeds_raw_seed_std"] = table["delta_mean"].abs() > table["raw_seed_std"]
    table["ranges_disjoint"] = (table["enh_min"] > table["raw_max"]) | (
        table["enh_max"] < table["raw_min"]
    )
    return table
