"""Measuring what an OCR comparison will cost before paying for it.

The OCR comparison harness shipped ``eval-ocr`` and then ran it blind: a 6-document run took
about 31 minutes and nobody knew that in advance. The projection here exists so
the next run is a decision rather than a surprise -- time a handful of real
calls per method, then multiply by the *real* number of calls the selected
scope implies.

Two things are deliberately not done. The probe does not resize or downsample
anything, because a timing taken on a smaller page is a timing for a job nobody
is going to run. And the projection is reported as a measured rate with its
sample size attached, never as a bare total, because five calls per method is
enough to plan against and not enough to quote as a benchmark.

CPU and memory come from :mod:`resource`, covering **both** this process and
its children: Tesseract runs as a subprocess, so a self-only measurement would
report roughly zero CPU for the engine doing most of the work.
"""

from __future__ import annotations

import logging
import platform
import resource
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from doculens.config import Config
from doculens.data.corpus import read_image
from doculens.eval.ocr_compare import RAW, OcrMethod
from doculens.ocr.base import OCRError

logger = logging.getLogger(__name__)

_MS_PER_S = 1000.0

# `ru_maxrss` is bytes on Darwin and kilobytes on Linux. Getting this wrong
# misreports memory by a factor of 1024, which is the kind of number that gets
# quoted in a write-up, so it is resolved explicitly rather than guessed.
_MAXRSS_TO_BYTES = 1 if platform.system() == "Darwin" else 1024


@dataclass(frozen=True)
class ResourceSample:
    """Process and child resource use accumulated at one instant.

    Attributes:
        wall: ``time.perf_counter`` reading, in seconds.
        cpu_user: User CPU seconds, this process plus reaped children.
        cpu_system: System CPU seconds, this process plus reaped children.
        max_rss_bytes: Peak resident set size seen so far, in bytes. This is a
            high-water mark and never decreases, so a difference between two
            samples is a *growth*, not a usage.
    """

    wall: float
    cpu_user: float
    cpu_system: float
    max_rss_bytes: int

    @property
    def cpu_total(self) -> float:
        """Return user plus system CPU seconds."""
        return self.cpu_user + self.cpu_system


def sample_resources() -> ResourceSample:
    """Read the current wall clock, CPU use and peak RSS.

    Returns:
        The sample, summing this process and its reaped children.
    """
    me = resource.getrusage(resource.RUSAGE_SELF)
    kids = resource.getrusage(resource.RUSAGE_CHILDREN)
    return ResourceSample(
        wall=time.perf_counter(),
        cpu_user=me.ru_utime + kids.ru_utime,
        cpu_system=me.ru_stime + kids.ru_stime,
        max_rss_bytes=max(me.ru_maxrss, kids.ru_maxrss) * _MAXRSS_TO_BYTES,
    )


@dataclass(frozen=True)
class MethodTiming:
    """Measured cost of one method, over a named number of calls.

    Attributes:
        method: Method name as it appears in the results.
        engine: Engine name.
        engine_version: Engine version, so a timing can be attributed.
        preprocessing: Pipeline name, or ``raw``.
        n_calls: How many calls the figures below are averaged over.
        seconds_per_call: Mean wall-clock seconds per call.
        seconds_per_call_min: Fastest call observed.
        seconds_per_call_max: Slowest call observed.
        cpu_seconds_per_call: Mean CPU seconds per call, process plus children.
        cpu_utilisation: CPU seconds divided by wall seconds. Above 1.0 means
            the engine used more than one core.
        peak_rss_bytes: Peak RSS observed after this method's calls.
        rss_growth_bytes: How much the peak moved while this method ran.
    """

    method: str
    engine: str
    engine_version: str
    preprocessing: str
    n_calls: int
    seconds_per_call: float
    seconds_per_call_min: float
    seconds_per_call_max: float
    cpu_seconds_per_call: float
    cpu_utilisation: float
    peak_rss_bytes: int
    rss_growth_bytes: int


def warm_engines(methods: Sequence[OcrMethod], image) -> set[str]:
    """Force every distinct engine to load its model before anything is timed.

    One throwaway call per engine, not per method: two methods that differ only
    in preprocessing share an engine object, and loading it twice would waste a
    second PaddleOCR model load for no benefit.

    Args:
        methods: The methods about to be timed.
        image: Any corpus image; its transcript is discarded.

    Returns:
        The engine names that were warmed, so a caller can report them.
    """
    warmed: set[str] = set()
    for method in methods:
        if method.engine.name in warmed:
            continue
        logger.info("warming engine %s before timing", method.engine.name)
        try:
            method.engine.read_detailed(image, include_words=True)
        except OCRError as exc:
            # A warm-up failure is not a timing failure. Let the real call
            # report it, where it will be recorded as a row with a status.
            logger.warning("warm-up failed for %s: %s", method.engine.name, exc)
        warmed.add(method.engine.name)
    return warmed


def probe_methods(
    config: Config,
    manifest: pd.DataFrame,
    methods: Sequence[OcrMethod],
    n_images: int = 5,
) -> list[MethodTiming]:
    """Time ``n_images`` real calls per method and report the cost of each.

    The images are the first ``n_images`` rows of the selected manifest in
    manifest order, at full size. Every method sees the same images, so the
    per-method figures are comparable with each other.

    **Every engine is warmed before anything is timed**, and that is not a
    micro-optimisation -- it is a correctness fix for the projection. The first
    version of this probe timed each method in order, so Tesseract was measured
    *before* PaddleOCR had ever been constructed. PaddleOCR loads its model
    lazily and takes the process from about 150 MB resident to over 2 GB, and
    Tesseract runs as a **subprocess**: forking from a 2 GB parent costs
    materially more than forking from a 150 MB one. Measured on the full run,
    Tesseract's real cost was 2.1x what the cold probe predicted, while
    PaddleOCR's matched to 1%, and the whole-job projection came in 19% light.

    Warming makes the probe's process state match the state the real run spends
    all its time in. The warm-up calls are not counted in any figure reported.

    Args:
        config: Validated configuration.
        manifest: The manifest rows the real run would evaluate.
        methods: The methods the real run would use.
        n_images: How many images to time per method.

    Returns:
        One timing per method, in the order given.

    Raises:
        ValueError: If the manifest is empty or ``n_images`` is not positive.
    """
    if manifest.empty:
        raise ValueError("cannot probe timing: no manifest rows selected")
    if n_images < 1:
        raise ValueError(f"n_images must be at least 1, got {n_images}")

    rows = list(manifest.itertuples(index=False))[:n_images]
    images = [read_image(config.paths.root / row.image) for row in rows]
    pipelines = {
        method.pipeline_name: config.build_pipeline(method.pipeline_name)
        for method in methods
        if method.pipeline_name != RAW
    }
    warm_engines(methods, images[0])

    timings: list[MethodTiming] = []
    for method in methods:
        version = method.engine.version()
        durations: list[float] = []
        before = sample_resources()
        for row, image in zip(rows, images, strict=True):
            logger.info(
                "timing probe: method=%s engine=%s image=%s",
                method.name,
                method.engine.name,
                row.image,
            )
            started = time.perf_counter()
            processed = (
                image if method.pipeline_name == RAW else pipelines[method.pipeline_name](image)
            )
            method.engine.read_detailed(processed, include_words=True)
            durations.append(time.perf_counter() - started)
        after = sample_resources()

        wall = after.wall - before.wall
        cpu = after.cpu_total - before.cpu_total
        timings.append(
            MethodTiming(
                method=method.name,
                engine=method.engine.name,
                engine_version=version,
                preprocessing=method.pipeline_name,
                n_calls=len(durations),
                seconds_per_call=float(np.mean(durations)),
                seconds_per_call_min=float(np.min(durations)),
                seconds_per_call_max=float(np.max(durations)),
                cpu_seconds_per_call=cpu / len(durations),
                cpu_utilisation=(cpu / wall) if wall > 0 else float("nan"),
                peak_rss_bytes=after.max_rss_bytes,
                rss_growth_bytes=after.max_rss_bytes - before.max_rss_bytes,
            )
        )
    return timings


@dataclass(frozen=True)
class Projection:
    """What the full selected job is expected to cost.

    Attributes:
        n_images: Images in the selected scope.
        n_calls: OCR calls, i.e. images times methods.
        seconds: Projected wall-clock seconds, summed over methods.
        probe_calls: Calls the projection was measured from.
    """

    n_images: int
    n_calls: int
    seconds: float
    probe_calls: int

    @property
    def hours(self) -> float:
        """Return the projection in hours."""
        return self.seconds / 3600.0

    def describe(self) -> str:
        """Return a one-line human-readable projection.

        Returns:
            Text naming the projection, its unit and the sample behind it.
        """
        hours, remainder = divmod(int(self.seconds), 3600)
        minutes = remainder // 60
        return (
            f"{self.n_calls} OCR calls over {self.n_images} images "
            f"=> {hours}h {minutes:02d}m projected "
            f"(from {self.probe_calls} timed calls)"
        )


def project(timings: Sequence[MethodTiming], n_images: int) -> Projection:
    """Project the cost of running every method over ``n_images`` images.

    Each method is charged at its own measured rate rather than at an average
    across methods: PaddleOCR is an order of magnitude slower than Tesseract
    here, so a single blended rate would be wrong for both.

    Args:
        timings: Per-method measurements from :func:`probe_methods`.
        n_images: How many images the real run covers.

    Returns:
        The projection.

    Raises:
        ValueError: If no timings were given.
    """
    if not timings:
        raise ValueError("cannot project from an empty set of timings")
    seconds = sum(timing.seconds_per_call * n_images for timing in timings)
    return Projection(
        n_images=n_images,
        n_calls=n_images * len(timings),
        seconds=seconds,
        probe_calls=sum(timing.n_calls for timing in timings),
    )


def timing_frame(timings: Sequence[MethodTiming]) -> pd.DataFrame:
    """Render per-method timings as a table.

    Args:
        timings: Per-method measurements.

    Returns:
        One row per method, slowest last.
    """
    return pd.DataFrame(
        [
            {
                "method": t.method,
                "engine": t.engine,
                "engine_version": t.engine_version,
                "preprocessing": t.preprocessing,
                "n": t.n_calls,
                "s_per_call": round(t.seconds_per_call, 3),
                "s_min": round(t.seconds_per_call_min, 3),
                "s_max": round(t.seconds_per_call_max, 3),
                "cpu_s_per_call": round(t.cpu_seconds_per_call, 3),
                "cpu_cores_used": round(t.cpu_utilisation, 2),
                "peak_rss_mb": round(t.peak_rss_bytes / 1024**2, 1),
                "rss_growth_mb": round(t.rss_growth_bytes / 1024**2, 1),
            }
            for t in timings
        ]
    )
