"""An OCR cache keyed by (image sha256, engine, mode), seeded from stored transcripts.

Evaluation must never re-run OCR: ``eval-ocr`` already stored what each engine
read. A cache keyed by the image's *content* hash cannot serve a transcript
for a different page, and seeding from the stored transcripts means the first
agent run over a bundle that was already scored costs no OCR at all.

Seeding matches a stored transcript to an image by the document identity the
transcript store carries (doc id, degradation, level), then keys it by the
hash of the image file the agent is about to read. That attributes the
transcript to the file by identity, not by a hash recorded at OCR time -- the
store never recorded one -- and the cache says so in each record's ``source``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

MODES = {"raw": "tesseract_raw", "pipeline_full": "tesseract_pipeline_full"}
"""Cache mode -> the ``eval-ocr`` method name holding the same read."""


def image_sha256(path: Path) -> str:
    """Hash an image file's bytes.

    Args:
        path: Image file.

    Returns:
        Hex digest.
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


class OcrCache:
    """Persistent OCR results, append-only JSONL, newest record wins."""

    def __init__(self, path: Path, transcript_files: Iterable[Path] = ()) -> None:
        """Load the cache and note the stored transcripts it may seed from.

        Args:
            path: Cache JSONL.
            transcript_files: ``eval-ocr`` transcript stores to seed from.
        """
        self.path = path
        self._records: dict[str, dict] = {}
        self._transcripts = tuple(transcript_files)
        self._frame: pd.DataFrame | None = None
        self.hits = 0
        self.misses = 0
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._records[record["key"]] = record

    @staticmethod
    def key(sha: str, engine: str, mode: str) -> str:
        """Join the three key parts."""
        return f"{sha}|{engine}|{mode}"

    def _stored(self) -> pd.DataFrame:
        """Load the stored transcripts once."""
        if self._frame is None:
            frames = []
            for file in self._transcripts:
                if file.is_file():
                    rows = [json.loads(x) for x in file.read_text("utf-8").splitlines() if x]
                    frames.append(pd.DataFrame(rows))
            self._frame = pd.concat(frames) if frames else pd.DataFrame()
        return self._frame

    def _put(self, key: str, value: dict, source: str) -> None:
        """Remember and persist one result."""
        record = {"key": key, "source": source, **value}
        self._records[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def get(
        self, image: Path, engine: str, mode: str, identity: tuple[str, str, int] | None = None
    ) -> dict | None:
        """Look a read up, seeding from a stored transcript on a miss.

        Args:
            image: Image file about to be read.
            engine: Engine name.
            mode: ``raw`` or ``pipeline_full``.
            identity: ``(doc_id, degradation, level)`` for seeding.

        Returns:
            The cached ``run_ocr`` output, or ``None``.
        """
        key = self.key(image_sha256(image), engine, mode)
        if key not in self._records and identity and mode in MODES:
            frame = self._stored()
            if not frame.empty:
                doc_id, degradation, level = identity
                hit = frame[
                    (frame["doc_id"] == doc_id)
                    & (frame["degradation"] == degradation)
                    & (frame["level"] == level)
                    & (frame["method"] == MODES[mode])
                    & (frame["engine"] == engine)
                    & (frame["status"] == "ok")
                ]
                if len(hit):
                    row = hit.iloc[-1]
                    self._put(
                        key,
                        {
                            "text": str(row["text"] or ""),
                            "mean_confidence": float(row["mean_confidence"]),
                            "n_words": int(row["n_words"]),
                            "granularity": str(row["granularity"]),
                            "engine": str(row["engine"]),
                            "engine_version": str(row["engine_version"]),
                            "preprocessing": "raw" if mode == "raw" else mode,
                        },
                        "stored_transcript",
                    )
        record = self._records.get(key)
        if record is None:
            self.misses += 1
            return None
        self.hits += 1
        return {k: v for k, v in record.items() if k not in ("key", "source")}

    def put(self, image: Path, engine: str, mode: str, value: dict) -> None:
        """Store a freshly computed read.

        Args:
            image: Image that was read.
            engine: Engine name.
            mode: ``raw`` or ``pipeline_full``.
            value: The ``run_ocr`` output.
        """
        self._put(self.key(image_sha256(image), engine, mode), value, "live")
