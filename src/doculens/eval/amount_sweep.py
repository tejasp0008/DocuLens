"""Choose the raw-versus-pipeline amount tolerance on the val split.

Uses only the stored ``eval-ocr`` transcripts and the supervision JSON: no OCR,
no API. For each val page, the rules extractor reads every amount field from
the raw and the pipeline transcript. A pair where both reads parse counts as

* **raw wrong** if the raw value differs from the printed one -- the case the
  cross-check exists to catch (``catch rate`` = share of these it flags), or
* **raw right** -- a page the cross-check should leave alone (``false-flag
  rate`` = share of these it flags, which is pure over-escalation).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from doculens.agent import AMOUNT_FIELDS, amounts_disagree
from doculens.agent import parse_amount as _parse
from doculens.config import Config
from doculens.eval.ocr_compare import transcript_path
from doculens.extraction.base import ExtractionRequest
from doculens.extraction.registry import build_extractor


def parse_amount(value: object) -> float | None:
    """Parse an amount, treating NaN and other non-strings as unreadable."""
    return _parse(value) if isinstance(value, str) else None


TOLERANCES = (0.0005, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5)


def amount_pairs(config: Config, label: str = "val_tesseract") -> pd.DataFrame:
    """Read every amount twice from the stored transcripts.

    Args:
        config: Validated configuration.
        label: Which transcript store to read.

    Returns:
        One row per (page, amount field) with the raw value, the pipeline
        value and the printed value.
    """
    rows = [
        json.loads(x) for x in transcript_path(config, label).read_text("utf-8").splitlines() if x
    ]
    frame = pd.DataFrame(rows)
    frame = frame[frame["status"] == "ok"]
    extractor = build_extractor(config, "rules")
    out: list[dict] = []
    for (doc_id, deg, lvl), group in frame.groupby(["doc_id", "degradation", "level"]):
        by_method = dict(zip(group["method"], group["text"], strict=True))
        raw, piped = by_method.get("tesseract_raw"), by_method.get("tesseract_pipeline_full")
        truth_path = config.paths.clean_dir / f"{doc_id.replace('doc_', 'doc_')}.json"
        if raw is None or piped is None or not truth_path.is_file():
            continue
        record = json.loads(truth_path.read_text("utf-8"))
        kind = record["doc_type"]
        if kind not in AMOUNT_FIELDS:
            continue

        def read(text: str, kind=kind, doc_id=doc_id) -> dict[str, str | None]:
            result = extractor.extract(
                ExtractionRequest(doc_id=doc_id, doc_type=kind, text=text, ocr_source="sweep")
            )
            return {f.key: f.value for f in result.fields}

        a, b = read(raw), read(piped)
        for key in AMOUNT_FIELDS[kind]:
            out.append(
                {
                    "doc_id": doc_id,
                    "degradation": deg,
                    "level": int(lvl),
                    "field": key,
                    "raw": a.get(key),
                    "pipeline": b.get(key),
                    "truth": record["fields"].get(key),
                }
            )
    return pd.DataFrame(out)


def sweep(pairs: pd.DataFrame, tolerances: Sequence[float] = TOLERANCES) -> pd.DataFrame:
    """Score every tolerance on the pairs where both reads parse.

    Args:
        pairs: Output of :func:`amount_pairs`.
        tolerances: Relative tolerances to try.

    Returns:
        One row per tolerance: counts, catch rate, false-flag rate and their
        difference.
    """
    both = pairs[
        pairs["raw"].map(parse_amount).notna()
        & pairs["pipeline"].map(parse_amount).notna()
        & pairs["truth"].map(parse_amount).notna()
    ].copy()
    both["raw_wrong"] = both.apply(
        lambda r: parse_amount(r["raw"]) != parse_amount(r["truth"]), axis=1
    )
    rows = []
    for tol in tolerances:
        flagged = both.apply(lambda r, t=tol: amounts_disagree(r["raw"], r["pipeline"], t), axis=1)
        wrong, right = both["raw_wrong"], ~both["raw_wrong"]
        rows.append(
            {
                "tolerance": tol,
                "n_pairs": len(both),
                "n_raw_wrong": int(wrong.sum()),
                "n_raw_right": int(right.sum()),
                "catch_rate": float(flagged[wrong].mean()) if wrong.any() else float("nan"),
                "false_flag_rate": float(flagged[right].mean()) if right.any() else float("nan"),
            }
        )
    table = pd.DataFrame(rows)
    table["catch_minus_false_flag"] = table["catch_rate"] - table["false_flag_rate"]
    return table


def choose(table: pd.DataFrame) -> float:
    """Pick the tolerance maximising catch rate minus false-flag rate.

    Args:
        table: Output of :func:`sweep`.

    Returns:
        The tolerance; the smaller one wins a tie, being the safer direction.
    """
    best = table["catch_minus_false_flag"].max()
    return float(table[table["catch_minus_false_flag"] == best]["tolerance"].min())


def run(config: Config, out_dir: Path | None = None) -> pd.DataFrame:
    """Run the sweep and write ``results/amount_tolerance_sweep_val.csv``.

    Args:
        config: Validated configuration.
        out_dir: Output directory; ``results`` when omitted.

    Returns:
        The sweep table.
    """
    table = sweep(amount_pairs(config))
    target = (out_dir or config.paths.results_dir) / "amount_tolerance_sweep_val.csv"
    target.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(target, index=False)
    return table
