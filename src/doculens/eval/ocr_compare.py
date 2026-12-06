"""Comparing OCR engines on the same images, in the same long format.

The question this answers is the one ``docs/EXTENDING.md`` has been asserting
since v1: Tesseract is a classical recogniser that wants a clean binarised
page, while PaddleOCR was trained on photographs, so the preprocessing that
rescues one may damage the other. That is a 2x2 -- two engines, raw and
preprocessed -- and until now it was a prediction rather than a measurement.

Results are written to ``results/ocr_long.csv`` rather than into v1's
``results_long.csv``. Same schema, same ``groupby`` shape, extra columns for
engine and version; a separate file because ``results_long.csv`` is a committed
artefact that ``make all`` must keep reproducing byte for byte, and appending
rows from a different engine to it would make that claim untestable.

**Runtime is the reason this is resumable rather than fast.** PaddleOCR takes
about 7 s per page on this machine against Tesseract's 2.4 s, and it already
saturates every core, so thread parallelism buys nothing. The whole test split
across four methods is over an hour of wall clock, which is long enough that a
laptop lid, a signal or a crash will eventually land in the middle of one. So
every call's result is appended to a checkpoint the moment it is computed, and
a restart skips what is already there. The checkpoint key includes the engine
*version*, so upgrading an engine re-runs its rows instead of silently mixing
two engines' numbers in one table.

Nothing here downsamples an image to go faster. A CER measured on a smaller
page is a CER for a job nobody is going to run.
"""

from __future__ import annotations

import csv
import json
import logging
import signal
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from doculens.config import Config
from doculens.data.corpus import read_image
from doculens.eval.metrics import normalise_text, score
from doculens.ocr.base import OCREngine, OCRError

logger = logging.getLogger(__name__)

RESULT_COLUMNS = (
    "doc_id",
    "doc_type",
    "split",
    "degradation",
    "level",
    "method",
    "engine",
    "engine_version",
    "preprocessing",
    "cer",
    "wer",
    "field_accuracy",
    "n_fields",
    "n_fields_found",
    "mean_confidence",
    "runtime_ms",
    "preprocess_ms",
    "ocr_ms",
    "status",
)
"""Column order of the OCR comparison table."""

KEY_COLUMNS = ("doc_id", "degradation", "level", "method", "engine_version")
"""Identity of one evaluated call, and the resume key.

``engine_version`` is part of the identity on purpose. Two numbers produced by
different builds of the same engine are not interchangeable, and a checkpoint
that treated them as the same row would let an upgrade pass unnoticed in the
middle of a table.
"""

RAW = "raw"
"""Value of the ``preprocessing`` column when no pipeline was applied."""

STATUS_OK = "ok"
STATUS_TIMEOUT = "timeout"
STATUS_ERROR = "error"
"""Outcome of one OCR call.

A call that timed out or failed is written to the results as a row with a
status and no metrics, never dropped. A missing row would quietly shrink the
sample and move every mean in the table without saying so.
"""

V1_METHOD_EQUIVALENTS: Mapping[str, str] = {
    "tesseract_raw": "baseline_raw",
    "tesseract_pipeline_full": "pipeline_full",
}
"""Which comparison method is the same measurement as which v1 method.

``tesseract_raw`` is Tesseract on the untouched image, which is exactly what v1
called ``baseline_raw``; ``tesseract_pipeline_full`` is v1's headline method.
These two pairs must agree, cell for cell, or the comparison harness is
measuring something v1 was not.
"""

V1_TOLERANCE = 1e-9
"""How far a tesseract CER may sit from v1's committed value and still agree.

The same tolerance the OCR engines used when it verified the widened interface, so
the two checks are making the same claim.
"""

CONFIDENCE_RHO_INFORMATIVE = -0.5
"""Spearman rho at or below which confidence is taken to track CER.

Negative because confidence should *fall* as error rises. A chosen default,
not a measured constant; recorded as such in docs/DESIGN_DECISIONS.md.
"""

CONFIDENCE_RANGE_INFORMATIVE = 5.0
"""Points of mean-confidence spread, on 0-100, below which confidence is flat.

A monotone but tiny relationship cannot drive an escalation rule: if the worst
capture condition in the corpus moves mean confidence by two points, no
threshold separates a readable page from an unreadable one.
"""


class OcrCallTimeout(OCRError):
    """Raised when a single OCR call exceeds its per-call time budget."""


@dataclass(frozen=True)
class OcrMethod:
    """One engine-and-preprocessing combination to evaluate.

    Attributes:
        name: Method name as recorded in the results.
        engine: The OCR engine to read with.
        pipeline_name: Name of the DIP pipeline, or ``raw`` for none.
    """

    name: str
    engine: OCREngine
    pipeline_name: str = RAW


@contextmanager
def call_timeout(seconds: float | None) -> Iterator[None]:
    """Abort the enclosed block if it runs longer than ``seconds``.

    Implemented with ``SIGALRM`` rather than a worker thread. A thread cannot
    be cancelled, so a thread-based timeout leaves the stuck call running in
    the background, where it goes on competing for the cores the rest of the
    run needs -- on a job whose whole problem is that it already saturates the
    CPU, that trades a stall for a slow leak.

    **The limit is not a hard kill.** Tesseract runs as a subprocess, so the
    signal interrupts the wait and the call aborts promptly. PaddleOCR runs
    in-process, and a signal handler can only raise at a Python bytecode
    boundary, so a call sitting inside a single long native operation overruns
    the budget until it next returns to the interpreter. This is a guard
    against a wedged run, not a precise deadline, and it is reported that way.

    Args:
        seconds: The budget, or ``None`` or a non-positive number to disable.

    Yields:
        None.

    Raises:
        OcrCallTimeout: If the budget is exceeded.
    """
    wanted = bool(seconds) and float(seconds or 0) > 0
    usable = (
        wanted
        and hasattr(signal, "SIGALRM")
        and threading.current_thread() is threading.main_thread()
    )
    if not usable:
        if wanted:
            logger.warning("per-call timeout needs SIGALRM on the main thread; running without one")
        yield
        return

    budget = float(seconds or 0)

    def _expire(signum: int, frame: object) -> None:
        raise OcrCallTimeout(f"OCR call exceeded its {budget:.0f}s budget")

    previous = signal.signal(signal.SIGALRM, _expire)
    signal.setitimer(signal.ITIMER_REAL, budget)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def parse_conditions(values: Sequence[str] | None) -> tuple[tuple[str, int | None], ...]:
    """Parse ``--conditions`` selectors into (degradation, level) pairs.

    Accepts a bare degradation name, meaning every severity of it, or
    ``name:level`` for one severity. ``none`` is the undegraded condition and
    its only level is 0.

    Args:
        values: Selectors such as ``("none", "blur:1", "blur:3")``, or ``None``
            for every condition.

    Returns:
        The parsed selectors, empty when ``values`` is ``None``.

    Raises:
        ValueError: If a selector is malformed.
    """
    if not values:
        return ()
    parsed: list[tuple[str, int | None]] = []
    for value in values:
        name, _, level = str(value).partition(":")
        if not name:
            raise ValueError(f"malformed condition {value!r}: expected 'name' or 'name:level'")
        if not level:
            parsed.append((name, None))
            continue
        try:
            parsed.append((name, int(level)))
        except ValueError as exc:
            raise ValueError(
                f"malformed condition {value!r}: severity {level!r} is not an integer"
            ) from exc
    return tuple(parsed)


def filter_conditions(
    manifest: pd.DataFrame, conditions: Sequence[tuple[str, int | None]]
) -> pd.DataFrame:
    """Keep only the manifest rows matching the requested conditions.

    Args:
        manifest: Degraded-corpus manifest rows.
        conditions: Parsed selectors; empty means keep everything.

    Returns:
        The matching rows, in manifest order.

    Raises:
        ValueError: If the selectors match no rows at all. Returning an empty
            frame would produce a results table with no rows and a summary full
            of NaN, which reads like a finding rather than a typo.
    """
    if not conditions:
        return manifest
    mask = pd.Series(False, index=manifest.index)
    for name, level in conditions:
        this = manifest["degradation"].astype(str) == name
        if level is not None:
            this &= manifest["level"].astype(int) == level
        mask |= this
    selected = manifest[mask]
    if selected.empty:
        pairs = manifest[["degradation", "level"]].drop_duplicates()
        available = sorted(f"{d}:{int(level)}" for d, level in pairs.itertuples(index=False))
        raise ValueError(
            f"no manifest rows match conditions {list(conditions)}; available: {available}"
        )
    return selected


def field_accuracy(fields: dict[str, str], transcript: str, normalisation) -> tuple[int, int]:
    """Count how many ground-truth field values survive into the transcript.

    This is **not** extraction accuracy, and must not be reported as if it
    were. It asks a narrower question with no extractor in the way: of the
    values printed on the page, how many can still be found in what the engine
    read? A value that is not in the transcript cannot be extracted by anything
    downstream, so this is an upper bound on what the field extraction can achieve, and a
    fairer engine comparison than CER alone -- CER counts every character
    equally, while a claim stands or falls on a handful of identifiers.

    Matching is substring containment after the same normalisation the CER
    metric uses. That is deliberately generous: it credits an engine that
    recovered the value even if it mangled the surrounding layout.

    Args:
        fields: Ground-truth ``key -> value`` pairs for the document.
        transcript: What the engine read.
        normalisation: The configured text-normalisation settings.

    Returns:
        ``(found, total)`` over the non-empty ground-truth values.
    """
    haystack = normalise_text(transcript, normalisation)
    values = [value for value in fields.values() if value and value.strip()]
    found = sum(1 for value in values if normalise_text(value, normalisation) in haystack)
    return found, len(values)


def select_documents(manifest: pd.DataFrame, split: str, limit: int | None) -> list[str]:
    """Choose which documents to evaluate, deterministically.

    Args:
        manifest: The clean-corpus manifest.
        split: Split to draw from, normally ``test``.
        limit: Maximum documents, or ``None`` for all of them.

    Returns:
        Sorted document ids. Sorted rather than sampled so that re-running with
        the same limit evaluates the same documents.
    """
    ids = sorted(manifest.loc[manifest["split"] == split, "doc_id"].astype(str).unique())
    return ids if limit is None else ids[: max(1, int(limit))]


def row_key(row: Mapping[str, object]) -> tuple[str, str, int, str, str]:
    """Return the resume key of a result row.

    Args:
        row: A result row carrying at least :data:`KEY_COLUMNS`.

    Returns:
        ``(doc_id, degradation, level, method, engine_version)``.
    """
    return (
        str(row["doc_id"]),
        str(row["degradation"]),
        int(row["level"]),
        str(row["method"]),
        str(row["engine_version"]),
    )


class CheckpointStore:
    """An append-only record of completed OCR calls, so a run can resume.

    One row is written and flushed per call, which is the only granularity that
    helps: a checkpoint saved every N images loses up to N images, and on a job
    where one call costs seven seconds that is the difference between resuming
    and starting over.

    The file lives under ``outputs/``, which is gitignored. It is intermediate
    state, not a result; the result is what the run writes to ``results/``
    when it finishes.
    """

    def __init__(self, path: Path) -> None:
        """Note where the checkpoint lives, without opening it yet.

        Args:
            path: Where the checkpoint CSV lives.
        """
        self.path = path
        self._handle: object | None = None
        self._writer: object | None = None

    def load(self) -> pd.DataFrame:
        """Read the rows already recorded.

        A checkpoint written under a different schema is discarded rather than
        merged: resuming into a table whose columns have moved would produce a
        results file whose rows are not comparable with each other.

        Returns:
            The recorded rows, empty with the declared schema when there are
            none or the file cannot be used.
        """
        empty = pd.DataFrame(columns=list(RESULT_COLUMNS))
        if not self.path.is_file():
            return empty
        try:
            frame = pd.read_csv(self.path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            logger.warning("unreadable checkpoint %s (%s); starting fresh", self.path, exc)
            return empty
        if set(frame.columns) != set(RESULT_COLUMNS):
            logger.warning(
                "checkpoint %s was written under a different schema; starting fresh", self.path
            )
            return empty
        if frame.empty:
            return empty
        frame["doc_id"] = frame["doc_id"].astype(str)
        frame["degradation"] = frame["degradation"].astype(str)
        frame["level"] = frame["level"].astype(int)
        frame["method"] = frame["method"].astype(str)
        frame["engine_version"] = frame["engine_version"].astype(str)
        # A later run of the same cell supersedes an earlier one, which is what
        # re-running a timed-out call is meant to do.
        return frame.drop_duplicates(subset=list(KEY_COLUMNS), keep="last")[list(RESULT_COLUMNS)]

    def append(self, row: Mapping[str, object]) -> None:
        """Record one completed call immediately and flush it to the OS.

        Flushed rather than ``fsync``-ed: the failure this protects against is
        the process going away, not the machine losing power, and an fsync per
        call on a thousand-call run buys nothing for that.

        Args:
            row: The result row, carrying every declared column.
        """
        if self._writer is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fresh = not self.path.is_file() or self.path.stat().st_size == 0
            self._handle = self.path.open("a", newline="", encoding="utf-8")
            self._writer = csv.DictWriter(self._handle, fieldnames=list(RESULT_COLUMNS))
            if fresh:
                self._writer.writeheader()
        self._writer.writerow({column: row.get(column) for column in RESULT_COLUMNS})
        self._handle.flush()

    def replace_all(self, frame: pd.DataFrame) -> None:
        """Rewrite the checkpoint from scratch with ``frame``.

        Used by rescoring, which corrects the metrics of calls that were
        already made. Written to a temporary file and renamed, so an
        interrupted rewrite cannot leave a half-written checkpoint where a
        complete one used to be.

        Args:
            frame: The rows to write, carrying the declared columns.
        """
        self.close()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        frame.reindex(columns=list(RESULT_COLUMNS)).to_csv(temporary, index=False)
        temporary.replace(self.path)

    def close(self) -> None:
        """Close the checkpoint file if it was opened."""
        if self._handle is not None:
            self._handle.close()
        self._handle = None
        self._writer = None

    def __enter__(self) -> CheckpointStore:
        """Return self, for use as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the checkpoint on the way out."""
        self.close()


TRANSCRIPT_KEY_COLUMNS = ("doc_id", "degradation", "level", "method", "engine")
"""Identity of one stored transcript.

``engine`` rather than ``engine_version``: a transcript is what the recogniser
read off a page, and it stays worth rescoring after a version bump even though
its *metrics* would then need re-running. The resume key is stricter on
purpose; see :data:`KEY_COLUMNS`.
"""

TRANSCRIPT_FIELDS = (
    "doc_id",
    "degradation",
    "level",
    "method",
    "engine",
    "engine_version",
    "preprocessing",
    "status",
    "mean_confidence",
    "granularity",
    "n_words",
    "text",
)
"""Fields of one JSONL transcript record. ``text`` is last, so a truncated
line is obvious on inspection rather than silently short."""


class TranscriptStore:
    """An append-only JSONL of what each engine actually read.

    v1's runner has always saved its transcripts to ``results/predictions.csv``,
    and that is the only reason the generator's wall-clock defect could be
    diagnosed at all: v1's stored text could be re-scored against a regenerated
    reference to prove the engine had not moved. `eval-ocr` shipped without an
    equivalent, and the cost landed immediately -- 247 completed PaddleOCR and
    Tesseract calls had to be thrown away because their CER was computed
    against a reference that turned out to be wrong and their text had not been
    kept.

    So the transcript is stored beside the metrics, and
    :func:`rescore_from_transcripts` can recompute CER, WER and field accuracy
    against corrected references without calling an engine at all. JSONL rather
    than CSV because a transcript contains newlines, commas and quotes, and one
    record per line keeps an interrupted write to a single lost row.
    """

    def __init__(self, path: Path) -> None:
        """Note where the transcripts live, without opening the file yet.

        Args:
            path: Where the JSONL lives.
        """
        self.path = path
        self._handle = None

    def append(self, record: Mapping[str, object]) -> None:
        """Record one call's transcript immediately and flush it.

        Args:
            record: The transcript record, carrying :data:`TRANSCRIPT_FIELDS`.
        """
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = self.path.open("a", encoding="utf-8")
        payload = {field: record.get(field) for field in TRANSCRIPT_FIELDS}
        self._handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self._handle.flush()

    def load(self) -> pd.DataFrame:
        """Read the stored transcripts, newest record per key winning.

        A malformed line is skipped with a warning rather than failing the
        load. The file is append-only and flushed per record, so the only line
        that can be malformed is a final truncated one, and losing it is
        strictly better than losing the thousand before it.

        Returns:
            One row per transcript key, empty with the declared fields when
            there are none.
        """
        empty = pd.DataFrame(columns=list(TRANSCRIPT_FIELDS))
        if not self.path.is_file():
            return empty
        records: list[dict[str, object]] = []
        skipped = 0
        with self.path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    skipped += 1
                    logger.warning("skipping malformed transcript on line %d", number)
        if skipped:
            logger.warning("%d malformed transcript line(s) skipped in %s", skipped, self.path)
        if not records:
            return empty
        frame = pd.DataFrame(records).reindex(columns=list(TRANSCRIPT_FIELDS))
        frame["doc_id"] = frame["doc_id"].astype(str)
        frame["degradation"] = frame["degradation"].astype(str)
        frame["level"] = frame["level"].astype(int)
        frame["method"] = frame["method"].astype(str)
        frame["engine"] = frame["engine"].astype(str)
        frame["text"] = frame["text"].fillna("")
        return frame.drop_duplicates(subset=list(TRANSCRIPT_KEY_COLUMNS), keep="last").reset_index(
            drop=True
        )

    def close(self) -> None:
        """Close the transcript file if it was opened."""
        if self._handle is not None:
            self._handle.close()
        self._handle = None

    def __enter__(self) -> TranscriptStore:
        """Return self, for use as a context manager."""
        return self

    def __exit__(self, *exc_info: object) -> None:
        """Close the transcripts on the way out."""
        self.close()


def checkpoint_path(config: Config, label: str = "ocr_compare") -> Path:
    """Return the default checkpoint location for a comparison run.

    Args:
        config: Validated configuration.
        label: Name of the run, so two different jobs do not share a file.

    Returns:
        A path under ``outputs/``, which is gitignored.
    """
    return config.paths.outputs_dir / "ocr_eval" / f"{label}.csv"


def transcript_path(config: Config, label: str = "ocr_compare") -> Path:
    """Return the default transcript location for a comparison run.

    Args:
        config: Validated configuration.
        label: Name of the run.

    Returns:
        A path under ``outputs/``, which is gitignored.
    """
    return config.paths.outputs_dir / "ocr_eval" / f"{label}.transcripts.jsonl"


def evaluate_methods(
    config: Config,
    manifest: pd.DataFrame,
    methods: Sequence[OcrMethod],
    doc_ids: Sequence[str],
    show_progress: bool = True,
    checkpoint: CheckpointStore | None = None,
    timeout_s: float | None = None,
    on_row: Callable[[Mapping[str, object]], None] | None = None,
    transcripts: TranscriptStore | None = None,
) -> pd.DataFrame:
    """Run every method over every selected image, resuming where possible.

    Work is enumerated as one unit per (image, method) pair, so the progress
    bar and its ETA count OCR calls rather than images -- with Tesseract three
    times faster than PaddleOCR, an image-counted bar would report a rate that
    is true of neither.

    Args:
        config: Validated configuration.
        manifest: The degraded-corpus manifest rows to evaluate.
        methods: The methods to evaluate.
        doc_ids: Documents to include.
        show_progress: Whether to display a progress bar.
        checkpoint: Where completed calls are recorded and resumed from. When
            ``None``, nothing is written and nothing is skipped.
        timeout_s: Per-call budget in seconds, or ``None`` for none. See
            :func:`call_timeout` for what the limit does and does not promise.
        on_row: Called with each freshly computed row, for a caller that wants
            to stream them somewhere else.
        transcripts: Where each call's raw text is stored, so the metrics can
            be recomputed later without re-reading a page. ``None`` keeps no
            transcript, which is how the 247 calls lost to the reference-text
            correction were lost.

    Returns:
        The results, one row per (document, condition, method), including rows
        restored from the checkpoint.

    Raises:
        ValueError: If the manifest holds no rows for the requested documents.
    """
    selected = manifest[manifest["doc_id"].isin(set(doc_ids))]
    if selected.empty:
        raise ValueError(f"no manifest rows for documents {list(doc_ids)[:5]}...")

    pipelines = {
        method.pipeline_name: config.build_pipeline(method.pipeline_name)
        for method in methods
        if method.pipeline_name != RAW
    }
    versions = {method.name: method.engine.version() for method in methods}
    items = list(selected.itertuples(index=False))

    wanted = {
        (str(row.doc_id), str(row.degradation), int(row.level), method.name, versions[method.name])
        for row in items
        for method in methods
    }
    done = checkpoint.load() if checkpoint is not None else pd.DataFrame(columns=RESULT_COLUMNS)
    restored = (
        done[[row_key(r._asdict()) in wanted for r in done.itertuples(index=False)]]
        if not done.empty
        else done
    )
    already = {row_key(r._asdict()) for r in restored.itertuples(index=False)}
    if already:
        logger.info(
            "resuming: %d of %d OCR calls already recorded in %s",
            len(already),
            len(wanted),
            checkpoint.path if checkpoint else "-",
        )

    ground_truth: dict[str, dict[str, str]] = {}
    rows: list[dict[str, object]] = []
    pending = len(wanted) - len(already)
    bar = (
        tqdm(total=pending, desc="ocr comparison", unit="call", smoothing=0.05)
        if show_progress
        else None
    )
    try:
        for row in items:
            todo = [
                method
                for method in methods
                if (
                    str(row.doc_id),
                    str(row.degradation),
                    int(row.level),
                    method.name,
                    versions[method.name],
                )
                not in already
            ]
            if not todo:
                continue
            image = read_image(config.paths.root / row.image)
            reference = (config.paths.root / row.txt).read_text(encoding="utf-8")
            if row.doc_id not in ground_truth:
                # A manifest may name its own supervision file. Bundle
                # documents keep theirs beside the image rather than in
                # data/clean, and hardcoding the clean directory silently
                # gave them no fields at all.
                supervision = getattr(row, "json", None)
                ground_truth[row.doc_id] = _load_fields(
                    config.paths.root / str(supervision)
                    if supervision
                    else config.paths.clean_dir / f"{row.doc_id}.json"
                )
            fields = ground_truth[row.doc_id]

            for method in todo:
                logger.info(
                    "ocr call: method=%s engine=%s@%s image=%s",
                    method.name,
                    method.engine.name,
                    versions[method.name],
                    row.image,
                )
                if bar is not None:
                    bar.set_postfix_str(f"{method.name} {row.doc_id}", refresh=False)
                result, transcript = _evaluate_one(
                    row=row,
                    method=method,
                    version=versions[method.name],
                    image=image,
                    reference=reference,
                    fields=fields,
                    pipelines=pipelines,
                    config=config,
                    timeout_s=timeout_s,
                )
                rows.append(result)
                # The transcript goes down first. If the process dies between
                # the two writes, a transcript without metrics can be rescored,
                # whereas metrics without a transcript are what had to be
                # thrown away last time.
                if transcripts is not None:
                    transcripts.append(transcript)
                if checkpoint is not None:
                    checkpoint.append(result)
                if on_row is not None:
                    on_row(result)
                if bar is not None:
                    bar.update(1)
    finally:
        if bar is not None:
            bar.close()

    fresh = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    # Concatenating an empty frame is how an all-NA dtype warning gets into a
    # table nobody wants to debug an hour into a run, so each side is only
    # joined when it has rows.
    if restored.empty:
        frame = fresh
    elif fresh.empty:
        frame = restored
    else:
        frame = pd.concat([restored, fresh], ignore_index=True)
    return frame.sort_values(["doc_id", "degradation", "level", "method"], ignore_index=True)


def _evaluate_one(
    *,
    row,
    method: OcrMethod,
    version: str,
    image,
    reference: str,
    fields: dict[str, str],
    pipelines: Mapping[str, object],
    config: Config,
    timeout_s: float | None,
) -> tuple[dict[str, object], dict[str, object]]:
    """Preprocess, read and score one image with one method.

    A timeout or an engine failure produces a row with a status and no
    metrics, rather than an exception that would abandon a run that may already
    be an hour deep.

    Args:
        row: The manifest row being evaluated.
        method: The method to apply.
        version: The engine version, already resolved.
        image: The image as read from disk.
        reference: The ground-truth transcript.
        fields: The document's ground-truth field values.
        pipelines: Built pipelines by name.
        config: Validated configuration.
        timeout_s: Per-call budget in seconds, or ``None``.

    Returns:
        ``(result_row, transcript_record)``. A failed call still yields a
        transcript record, carrying its status and an empty text, so the
        failure is visible in both files rather than only in one.
    """
    base: dict[str, object] = {
        "doc_id": str(row.doc_id),
        "doc_type": str(row.doc_type),
        "split": str(row.split),
        "degradation": str(row.degradation),
        "level": int(row.level),
        "method": method.name,
        "engine": method.engine.name,
        "engine_version": version,
        "preprocessing": method.pipeline_name,
    }
    started = time.perf_counter()
    after_preprocess = started
    try:
        with call_timeout(timeout_s):
            if method.pipeline_name == RAW:
                processed = image
            else:
                processed = pipelines[method.pipeline_name](image)
            after_preprocess = time.perf_counter()
            result = method.engine.read_detailed(processed, include_words=True)
    except OcrCallTimeout as exc:
        logger.warning(
            "timeout: method=%s image=%s after %.1fs (%s)",
            method.name,
            row.image,
            time.perf_counter() - started,
            exc,
        )
        return (
            base | _no_metrics(started, after_preprocess, STATUS_TIMEOUT),
            _transcript_record(base, None, STATUS_TIMEOUT),
        )
    except OCRError as exc:
        logger.warning("ocr failed: method=%s image=%s (%s)", method.name, row.image, exc)
        return (
            base | _no_metrics(started, after_preprocess, STATUS_ERROR),
            _transcript_record(base, None, STATUS_ERROR),
        )

    after_ocr = time.perf_counter()
    cer, wer = score(reference, result.text, config.eval.normalisation)
    found, total = field_accuracy(fields, result.text, config.eval.normalisation)
    return (
        base
        | {
            "cer": cer,
            "wer": wer,
            "field_accuracy": (found / total) if total else float("nan"),
            "n_fields": total,
            "n_fields_found": found,
            "mean_confidence": result.mean_confidence,
            "runtime_ms": (after_ocr - started) * 1000.0,
            "preprocess_ms": (after_preprocess - started) * 1000.0,
            "ocr_ms": (after_ocr - after_preprocess) * 1000.0,
            "status": STATUS_OK,
        },
        _transcript_record(base, result, STATUS_OK),
    )


def _transcript_record(
    base: Mapping[str, object], result: object | None, status: str
) -> dict[str, object]:
    """Build the JSONL record for one call.

    Args:
        base: The identifying columns shared with the result row.
        result: The ``OCRResult``, or ``None`` when the call produced none.
        status: The call's outcome.

    Returns:
        The transcript record.
    """
    return {
        "doc_id": base["doc_id"],
        "degradation": base["degradation"],
        "level": base["level"],
        "method": base["method"],
        "engine": base["engine"],
        "engine_version": base["engine_version"],
        "preprocessing": base["preprocessing"],
        "status": status,
        "mean_confidence": getattr(result, "mean_confidence", None),
        "granularity": getattr(result, "granularity", None),
        "n_words": len(getattr(result, "words", ()) or ()),
        "text": getattr(result, "text", "") or "",
    }


def _no_metrics(started: float, after_preprocess: float, status: str) -> dict[str, object]:
    """Return the metric half of a row for a call that produced no transcript.

    Every metric is NaN rather than zero. A zero CER on a failed call would
    read as a perfect transcript and pull every mean in the table towards it.

    Args:
        started: When the call began, from ``perf_counter``.
        after_preprocess: When preprocessing finished, or ``started`` if it did
            not.
        status: The failure status to record.

    Returns:
        The metric columns.
    """
    now = time.perf_counter()
    nan = float("nan")
    return {
        "cer": nan,
        "wer": nan,
        "field_accuracy": nan,
        "n_fields": 0,
        "n_fields_found": 0,
        "mean_confidence": None,
        "runtime_ms": (now - started) * 1000.0,
        "preprocess_ms": (after_preprocess - started) * 1000.0,
        "ocr_ms": (now - after_preprocess) * 1000.0,
        "status": status,
    }


def _load_fields(path: Path) -> dict[str, str]:
    """Load a document's ground-truth field map.

    Args:
        path: The ``<doc_id>.json`` written by the generator.

    Returns:
        The ``key -> value`` pairs, empty when the file is absent.
    """
    if not path.is_file():
        logger.warning("no ground-truth fields at %s; field accuracy will be nan", path)
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {str(k): str(v) for k, v in (payload.get("fields") or {}).items()}


def rescore_from_transcripts(
    config: Config,
    manifest: pd.DataFrame,
    stored: pd.DataFrame,
    previous: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Recompute CER, WER and field accuracy from stored transcripts.

    **No OCR engine is constructed or called.** This exists because a metric
    can be wrong for a reason that has nothing to do with the recogniser: when
    the generator's wall-clock defect was fixed, every CER in flight was
    computed against a reference text that described a different document. The
    transcripts were still correct. Rescoring is how an hour of OCR survives a
    correction to the ground truth.

    Timing columns are copied from ``previous`` where a row for the same call
    exists, and left ``NaN`` where it does not. They are never recomputed: a
    rescore does no OCR, so it has no runtime to report, and inventing one
    would put a fabricated number in a results file.

    Args:
        config: Validated configuration.
        manifest: Degraded-corpus manifest, supplying ``doc_type``, ``split``
            and the reference-text path for each condition.
        stored: Transcripts from :meth:`TranscriptStore.load`.
        previous: The metrics checkpoint from the original run, for timings.

    Returns:
        Results in the declared schema, one row per stored transcript that the
        manifest still knows about.

    Raises:
        ValueError: If no stored transcript matches a manifest row, which means
            the transcripts and the corpus are for different things.
    """
    if stored.empty:
        return pd.DataFrame(columns=list(RESULT_COLUMNS))

    conditions = {
        (str(row.doc_id), str(row.degradation), int(row.level)): row
        for row in manifest.itertuples(index=False)
    }
    timings: dict[tuple, Mapping[str, object]] = {}
    if previous is not None and not previous.empty:
        timings = {row_key(r._asdict()): r._asdict() for r in previous.itertuples(index=False)}

    references: dict[str, str] = {}
    all_fields: dict[str, dict[str, str]] = {}
    rows: list[dict[str, object]] = []
    orphans = 0
    for record in stored.itertuples(index=False):
        condition = conditions.get((str(record.doc_id), str(record.degradation), int(record.level)))
        if condition is None:
            orphans += 1
            continue
        if record.doc_id not in references:
            references[record.doc_id] = (config.paths.root / condition.txt).read_text(
                encoding="utf-8"
            )
            all_fields[record.doc_id] = _load_fields(
                config.paths.clean_dir / f"{record.doc_id}.json"
            )
        base: dict[str, object] = {
            "doc_id": str(record.doc_id),
            "doc_type": str(condition.doc_type),
            "split": str(condition.split),
            "degradation": str(record.degradation),
            "level": int(record.level),
            "method": str(record.method),
            "engine": str(record.engine),
            "engine_version": str(record.engine_version),
            "preprocessing": str(record.preprocessing),
        }
        timing = timings.get(row_key(base), {})
        carried = {
            column: timing.get(column, float("nan"))
            for column in ("runtime_ms", "preprocess_ms", "ocr_ms")
        }
        if str(record.status) != STATUS_OK:
            rows.append(
                base
                | {
                    "cer": float("nan"),
                    "wer": float("nan"),
                    "field_accuracy": float("nan"),
                    "n_fields": 0,
                    "n_fields_found": 0,
                    "mean_confidence": None,
                    "status": str(record.status),
                }
                | carried
            )
            continue
        text = str(record.text or "")
        cer, wer = score(references[record.doc_id], text, config.eval.normalisation)
        found, total = field_accuracy(all_fields[record.doc_id], text, config.eval.normalisation)
        rows.append(
            base
            | {
                "cer": cer,
                "wer": wer,
                "field_accuracy": (found / total) if total else float("nan"),
                "n_fields": total,
                "n_fields_found": found,
                "mean_confidence": record.mean_confidence,
                "status": STATUS_OK,
            }
            | carried
        )

    if orphans:
        logger.warning(
            "%d stored transcript(s) have no matching manifest row and were skipped", orphans
        )
    if not rows:
        raise ValueError(
            f"none of the {len(stored)} stored transcripts matches a manifest row; "
            "the transcripts and the corpus are for different datasets"
        )
    frame = pd.DataFrame(rows, columns=list(RESULT_COLUMNS))
    return frame.sort_values(["doc_id", "degradation", "level", "method"], ignore_index=True)


def ok_rows(results: pd.DataFrame) -> pd.DataFrame:
    """Return only the rows whose OCR call succeeded.

    Args:
        results: The long-format comparison results.

    Returns:
        The successful rows. A frame without a ``status`` column is taken to be
        all-successful, so older result files still summarise.
    """
    if "status" not in results.columns:
        return results
    return results[results["status"] == STATUS_OK]


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per method.

    Args:
        results: The long-format comparison results.

    Returns:
        One row per method, best CER first, with ``n`` counting successful
        calls and ``n_failed`` counting the rest.
    """
    keys = ["method", "engine", "engine_version", "preprocessing"]
    good = ok_rows(results)
    # Grouped over *every* row, not only the successful ones. A method whose
    # calls all failed must still appear, with n=0 and its failures counted:
    # dropping it from the table would make a total failure look like a method
    # nobody ran.
    overall = (
        results.groupby(keys, as_index=False)
        .agg(n_calls=("method", "size"))
        .merge(
            good.groupby(keys, as_index=False).agg(
                cer_mean=("cer", "mean"),
                cer_median=("cer", "median"),
                wer_mean=("wer", "mean"),
                field_accuracy_mean=("field_accuracy", "mean"),
                mean_confidence=("mean_confidence", "mean"),
                ocr_ms_mean=("ocr_ms", "mean"),
                runtime_ms_mean=("runtime_ms", "mean"),
                n=("cer", "size"),
            ),
            on=keys,
            how="left",
        )
    )
    overall["n"] = overall["n"].fillna(0).astype(int)
    overall["n_failed"] = overall["n_calls"] - overall["n"]
    return (
        overall.drop(columns=["n_calls"])
        .sort_values("cer_mean", ignore_index=True, na_position="last")
        .reset_index(drop=True)
    )


def summarise_by_degradation(results: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean CER per degradation and method.

    Args:
        results: The long-format comparison results.

    Returns:
        A degradation-by-method table of mean CER.
    """
    return ok_rows(results).pivot_table(
        index="degradation", columns="method", values="cer", aggfunc="mean"
    )


def summarise_confidence(results: pd.DataFrame) -> pd.DataFrame:
    """Report mean confidence and mean CER per degradation, severity and method.

    The agent workflow's "unreadable document" ESCALATE rule is written against a
    confidence threshold, so the thing that has to be true is not that
    confidence exists but that it *moves* when the page gets worse. This table
    is what that claim is checked against.

    Args:
        results: The long-format comparison results.

    Returns:
        One row per (degradation, level, method), in condition order.
    """
    good = ok_rows(results)
    return (
        good.groupby(["degradation", "level", "method"], as_index=False)
        .agg(
            mean_confidence=("mean_confidence", "mean"),
            cer_mean=("cer", "mean"),
            field_accuracy_mean=("field_accuracy", "mean"),
            n=("cer", "size"),
        )
        .sort_values(["degradation", "level", "method"], ignore_index=True)
    )


@dataclass(frozen=True)
class ConfidenceCheck:
    """Whether a method's confidence is usable as an escalation signal.

    Attributes:
        method: Method name.
        n_conditions: How many (degradation, severity) cells were compared.
        rho_cells: Spearman correlation between per-condition mean confidence
            and per-condition mean CER. Negative means confidence falls as
            error rises, which is the direction a threshold needs.
        rho_rows: The same correlation over individual images, which is noisier
            but does not hide within-condition variation.
        confidence_min: Lowest per-condition mean confidence.
        confidence_max: Highest per-condition mean confidence.
        cer_at_min_confidence: Mean CER of the least-confident condition.
        cer_at_max_confidence: Mean CER of the most-confident condition.
        informative: True only when confidence both moves enough
            (:data:`CONFIDENCE_RANGE_INFORMATIVE`) and moves in the right
            direction (:data:`CONFIDENCE_RHO_INFORMATIVE`).
    """

    method: str
    n_conditions: int
    rho_cells: float
    rho_rows: float
    confidence_min: float
    confidence_max: float
    cer_at_min_confidence: float
    cer_at_max_confidence: float
    informative: bool

    @property
    def confidence_range(self) -> float:
        """Return the spread of per-condition mean confidence, in points."""
        return self.confidence_max - self.confidence_min

    @property
    def verdict(self) -> str:
        """Return a one-phrase reading of the check."""
        if self.informative:
            return "tracks CER"
        if self.confidence_range < CONFIDENCE_RANGE_INFORMATIVE:
            return f"flat ({self.confidence_range:.1f} pts across conditions)"
        return f"moves but does not track CER (rho={self.rho_cells:+.2f})"


def confidence_tracks_cer(results: pd.DataFrame) -> list[ConfidenceCheck]:
    """Check, per method, whether low confidence actually means high CER.

    Args:
        results: The long-format comparison results.

    Returns:
        One check per method, in method order. Methods whose engine reported no
        confidence at all are skipped, since there is nothing to correlate.
    """
    good = ok_rows(results).dropna(subset=["mean_confidence", "cer"])
    checks: list[ConfidenceCheck] = []
    for method in sorted(good["method"].astype(str).unique()):
        subset = good[good["method"] == method]
        cells = subset.groupby(["degradation", "level"], as_index=False).agg(
            mean_confidence=("mean_confidence", "mean"), cer_mean=("cer", "mean")
        )
        if len(cells) < 2:
            continue
        rho_cells = float(cells["mean_confidence"].corr(cells["cer_mean"], method="spearman"))
        rho_rows = float(subset["mean_confidence"].corr(subset["cer"], method="spearman"))
        lowest = cells.loc[cells["mean_confidence"].idxmin()]
        highest = cells.loc[cells["mean_confidence"].idxmax()]
        spread = float(highest["mean_confidence"] - lowest["mean_confidence"])
        checks.append(
            ConfidenceCheck(
                method=method,
                n_conditions=len(cells),
                rho_cells=rho_cells,
                rho_rows=rho_rows,
                confidence_min=float(lowest["mean_confidence"]),
                confidence_max=float(highest["mean_confidence"]),
                cer_at_min_confidence=float(lowest["cer_mean"]),
                cer_at_max_confidence=float(highest["cer_mean"]),
                informative=(
                    spread >= CONFIDENCE_RANGE_INFORMATIVE
                    and rho_cells <= CONFIDENCE_RHO_INFORMATIVE
                ),
            )
        )
    return checks


def compare_with_v1(
    results: pd.DataFrame,
    v1_results: pd.DataFrame,
    equivalents: Mapping[str, str] = V1_METHOD_EQUIVALENTS,
) -> pd.DataFrame:
    """Join the tesseract rows onto v1's committed results, cell for cell.

    This is a regression check, not a report: the comparison harness reads the
    same images with the same engine as v1, so every matched cell must carry
    the same CER. Anything else means one of the two moved, and the table says
    which cells and by how much rather than asserting that they agree.

    Args:
        results: The long-format comparison results.
        v1_results: v1's committed ``results_long.csv``.
        equivalents: Comparison method name to v1 method name.

    Returns:
        One row per matched cell, with ``cer_delta`` and ``wer_delta``, empty
        when nothing matched.
    """
    good = ok_rows(results)
    mine = good[good["method"].astype(str).isin(equivalents)].copy()
    if mine.empty:
        return pd.DataFrame(
            columns=[
                "doc_id",
                "degradation",
                "level",
                "method",
                "v1_method",
                "cer",
                "v1_cer",
                "cer_delta",
                "wer_delta",
            ]
        )
    mine["v1_method"] = mine["method"].astype(str).map(dict(equivalents))
    merged = mine.merge(
        v1_results.rename(columns={"cer": "v1_cer", "wer": "v1_wer", "method": "v1_method"})[
            ["doc_id", "degradation", "level", "v1_method", "v1_cer", "v1_wer"]
        ],
        on=["doc_id", "degradation", "level", "v1_method"],
        how="inner",
    )
    merged["cer_delta"] = merged["cer"] - merged["v1_cer"]
    merged["wer_delta"] = merged["wer"] - merged["v1_wer"]
    return merged[
        [
            "doc_id",
            "degradation",
            "level",
            "method",
            "v1_method",
            "cer",
            "v1_cer",
            "cer_delta",
            "wer_delta",
        ]
    ].sort_values(["doc_id", "degradation", "level", "method"], ignore_index=True)


def v1_disagreements(comparison: pd.DataFrame, tolerance: float = V1_TOLERANCE) -> pd.DataFrame:
    """Return the cells where the comparison and v1 do not agree.

    Args:
        comparison: Output of :func:`compare_with_v1`.
        tolerance: How far apart two CERs may be and still count as equal.

    Returns:
        The disagreeing cells, worst first.
    """
    if comparison.empty:
        return comparison
    off = comparison[comparison["cer_delta"].abs() > tolerance].copy()
    return off.reindex(off["cer_delta"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )


def build_ocr_methods(
    config: Config, pipeline_name: str, engines: Sequence[str] | None = None
) -> list[OcrMethod]:
    """Build the 2x2 of engines against raw and preprocessed input.

    Args:
        config: Validated configuration.
        pipeline_name: The DIP pipeline to compare against raw input.
        engines: Engine names, defaulting to every installed engine.

    Returns:
        One method per (engine, preprocessing) pair.

    Raises:
        ValueError: If no requested engine is installed.
    """
    from doculens.ocr.registry import build_engine, installed_engines

    # None means "whatever is installed"; an empty list means the caller asked
    # for nothing. Treating the two the same turns a mistake into a silent
    # full run.
    names = installed_engines(config) if engines is None else list(engines)
    if not names:
        raise ValueError(
            "no OCR engine selected: either none was requested, or none is installed. "
            "`pip install -e '.[ml]'` adds PaddleOCR."
        )
    methods: list[OcrMethod] = []
    for name in names:
        engine = build_engine(config, name)
        methods.append(OcrMethod(f"{name}_{RAW}", engine, RAW))
        methods.append(OcrMethod(f"{name}_{pipeline_name}", engine, pipeline_name))
    return methods
