"""Typed configuration: YAML loading, path resolution and validation.

Every tunable value in DocuLens lives in a YAML file (see
``configs/default.yaml``); this module turns that file into frozen dataclasses
and rejects malformed configurations loudly at startup rather than halfway
through a run. In particular, pipelines are validated by actually constructing
their stages, so an unknown stage name or an invalid stage parameter fails
immediately with a message naming the pipeline and the offending entry.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from doculens.dip.pipeline import Pipeline
from doculens.dip.registry import build_pipeline

logger = logging.getLogger(__name__)

BASELINE_METHOD = "baseline_raw"
"""Reserved method name meaning "OCR the image with no preprocessing"."""

RAG_EMBEDDERS = ("sentence_transformers", "tfidf")
"""Embedder implementations selectable through ``rag.embedder``."""

RAG_STORES = ("numpy", "faiss")
"""Vector stores selectable through ``rag.store``."""

RETRIEVERS = ("bm25", "dense", "hybrid")
"""Retrievers selectable through ``rag.retriever``."""

EXTRACTORS = ("rules", "llm")
"""Field-extractor implementations selectable through ``extraction.extractor``."""

SCHEMA_MODES = ("strict", "loose")
"""Whether extracted field keys are constrained to the known set."""

REASONING_EFFORTS = ("low", "medium", "high")
"""Provider-side reasoning budgets accepted in ``llm.reasoning_effort``."""

OCR_ENGINES = ("tesseract", "paddleocr")
"""OCR engines this version implements.

``paddleocr`` needs the optional ``ml`` extra; selecting it without that
installed fails at engine construction with an install hint, not here, so that
a config naming it still loads for inspection."""

REQUIRED_SEVERITY_LEVELS = (1, 2, 3)
"""Every degradation must define exactly these severity levels."""

_SPLIT_TOLERANCE = 1e-6


class ConfigError(ValueError):
    """Raised when a configuration file is missing, malformed or inconsistent."""


@dataclass(frozen=True)
class Paths:
    """Resolved absolute filesystem locations used by the pipeline."""

    root: Path
    data_dir: Path
    clean_dir: Path
    degraded_dir: Path
    outputs_dir: Path
    stages_dir: Path
    results_dir: Path

    @property
    def manifest_clean(self) -> Path:
        """CSV manifest of generated clean documents and their split."""
        return self.data_dir / "manifest_clean.csv"

    @property
    def manifest_degraded(self) -> Path:
        """CSV manifest mapping each degraded file to doc, degradation and level."""
        return self.data_dir / "manifest_degraded.csv"

    @property
    def bundles_dir(self) -> Path:
        """Directory holding one subdirectory per generated claim bundle."""
        return self.data_dir / "bundles"

    @property
    def manifest_bundles(self) -> Path:
        """CSV manifest of generated bundles, their labels and their split."""
        return self.data_dir / "manifest_bundles.csv"

    @property
    def hash_manifest(self) -> Path:
        """CSV of SHA-256 hashes for every generated data file.

        Tracked in git even though the data it describes is not: it is the only
        record of what the generated corpus is supposed to be.
        """
        return self.data_dir / "hashes.csv"

    @property
    def models_dir(self) -> Path:
        """Directory holding trained model artefacts."""
        return self.outputs_dir / "models"

    @property
    def classifier_manifest(self) -> Path:
        """CSV manifest of the generated classification corpus."""
        return self.data_dir / "manifest_classify.csv"

    @property
    def corpus_dir(self) -> Path:
        """Directory holding the authored policy and KYC clause corpus."""
        return self.data_dir / "corpus"

    @property
    def results_long(self) -> Path:
        """Tidy long-format per-(document, degradation, level, method) results."""
        return self.results_dir / "results_long.csv"

    @property
    def ablation_csv(self) -> Path:
        """Leave-one-stage-out ablation results."""
        return self.results_dir / "ablation.csv"

    @property
    def figures_dir(self) -> Path:
        """Directory holding generated charts and figures."""
        return self.results_dir / "figures"

    @property
    def failures_dir(self) -> Path:
        """Directory holding worst-case side-by-side figures."""
        return self.results_dir / "failures"

    def ensure_dirs(self) -> None:
        """Create every output directory, including the ``.gitkeep`` parents."""
        for path in (
            self.data_dir,
            self.clean_dir,
            self.degraded_dir,
            self.outputs_dir,
            self.stages_dir,
            self.results_dir,
            self.figures_dir,
            self.failures_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class CanvasConfig:
    """Page canvas geometry for synthetic document rendering."""

    width: int
    height: int
    background: int


@dataclass(frozen=True)
class FontConfig:
    """Font search paths and sizes for synthetic document rendering."""

    candidates: tuple[str, ...]
    bold_candidates: tuple[str, ...]
    size_title: int
    size_body: int


@dataclass(frozen=True)
class SplitConfig:
    """Train/val/test fractions, fixed before any tuning."""

    train: float
    val: float
    test: float

    def validate(self) -> None:
        """Check the fractions are positive and sum to one.

        Raises:
            ConfigError: If any fraction is non-positive or they do not sum to 1.
        """
        for name, value in (("train", self.train), ("val", self.val), ("test", self.test)):
            if value <= 0:
                raise ConfigError(f"data.split.{name} must be > 0, got {value!r}")
        total = self.train + self.val + self.test
        if abs(total - 1.0) > _SPLIT_TOLERANCE:
            raise ConfigError(f"data.split fractions must sum to 1.0, got {total!r}")


@dataclass(frozen=True)
class DataConfig:
    """Synthetic corpus generation settings."""

    n_docs: int
    locale: str
    doc_types: tuple[str, ...]
    reference_date: date
    canvas: CanvasConfig
    margin: int
    line_spacing: int
    text_colour: int
    font: FontConfig
    split: SplitConfig


@dataclass(frozen=True)
class ClassifierDataConfig:
    """Corpus settings for the layout classifier.

    Attributes:
        per_class: Documents generated per layout. Equal by construction,
            because neither existing corpus is balanced across the five.
        split: Train/val/test fractions, applied within each class.
        dir: Where the generated pages live, relative to the repository root.
    """

    per_class: int
    split: SplitConfig
    dir: str


@dataclass(frozen=True)
class BaselineClassifierConfig:
    """Settings for the layout-statistics baseline.

    Attributes:
        c: Inverse regularisation strength for the logistic regression.
    """

    c: float


@dataclass(frozen=True)
class CNNClassifierConfig:
    """Settings for the fine-tuned CNN.

    Attributes:
        arch: timm architecture name.
        image_size: Square input side in pixels.
        epochs: Fine-tuning epochs.
        batch_size: Mini-batch size.
        lr: AdamW learning rate.
        device: ``auto``, ``cpu``, ``mps`` or ``cuda``.
        augment_share: Fraction of training pages given a random degradation
            each epoch, drawn from the project's own degradation registry.
    """

    arch: str
    image_size: int
    epochs: int
    batch_size: int
    lr: float
    device: str
    augment_share: float
    weights: str = ""


@dataclass(frozen=True)
class ClassifierConfig:
    """Which document classifier to use and how to train it.

    Attributes:
        model: ``baseline`` or ``cnn``.
        data: Corpus settings.
        baseline: Baseline settings.
        cnn: CNN settings.
    """

    model: str
    data: ClassifierDataConfig
    baseline: BaselineClassifierConfig
    cnn: CNNClassifierConfig


@dataclass(frozen=True)
class RagConfig:
    """Retrieval settings: chunking is fixed, everything else is selectable.

    Attributes:
        embedder: ``sentence_transformers`` or ``tfidf``.
        model: Sentence-transformers model identifier.
        batch_size: Encode batch size.
        svd_dims: Latent dimensions for the offline TF-IDF fallback.
        store: ``numpy`` (exact, no dependency) or ``faiss``.
        retriever: ``bm25``, ``dense`` or ``hybrid``.
        rrf_k: Reciprocal-rank-fusion constant.
        candidates: How deep each arm goes before fusion.
        bm25_weight: Fusion weight on the lexical ranks.
        dense_weight: Fusion weight on the dense ranks.
        bm25_k1: BM25 term-frequency saturation.
        bm25_b: BM25 length normalisation.
        top_k: Default number of results returned.
        rerank: Whether to run the cross-encoder reranker. Off by default.
        rerank_model: Cross-encoder identifier, used only when ``rerank``.
        support_gate: Whether to decide ``supported`` on each search.
        min_dense_similarity: Cosine floor for the support gate.
        min_bm25_terms: Shared informative terms the support gate requires.
    """

    embedder: str
    model: str
    batch_size: int
    svd_dims: int
    store: str
    retriever: str
    rrf_k: float
    candidates: int
    bm25_weight: float
    dense_weight: float
    bm25_k1: float
    bm25_b: float
    top_k: int
    rerank: bool
    rerank_model: str
    support_gate: bool
    min_dense_similarity: float
    min_bm25_terms: int


@dataclass(frozen=True)
class AgentConfig:
    """Thresholds for the deterministic intake agent.

    Attributes:
        min_raw_confidence: Raw Tesseract mean confidence (0-100) below which
            the pipeline read becomes primary and the page is flagged. Raw
            Tesseract is the only method whose confidence tracks error.
        amount_tolerance: Relative tolerance between the raw and pipeline reads
            of an amount; disagreement beyond it ESCALATEs.
        label_window_chars: How far before an evidence span its field's printed
            label may sit and still count as adjacent.
        max_tool_calls: Hard limit on tool calls per bundle.
        max_seconds: Hard wall-clock limit per bundle.
        explanation: ``template`` (deterministic) or ``llm`` (validated, with
            the template as fallback). The LLM never touches the decision.
        trace_path: JSONL trace, every string PII-masked.
        ocr_cache_path: JSONL OCR cache keyed by (image sha256, engine, mode).
        document_types: ``stored`` takes each page's type from the bundle (oracle,
            the first evaluation); ``classifier`` takes it from the selected
            classifier and ESCALATEs when it disagrees with the declared type.
    """

    min_raw_confidence: float
    amount_tolerance: float
    label_window_chars: int = 80
    max_tool_calls: int = 40
    max_seconds: float = 180.0
    explanation: str = "template"
    document_types: str = "stored"
    trace_path: str = "outputs/agent_trace.jsonl"
    ocr_cache_path: str = "outputs/ocr_cache/agent_ocr.jsonl"


@dataclass(frozen=True)
class ExtractionConfig:
    """Which field extractor to use and how to evaluate it.

    Attributes:
        extractor: ``rules`` or ``llm``.
        ocr_source: Which stored OCR transcript to extract from, named by the
            ``eval-ocr`` method (for example ``tesseract_pipeline_full``).
        schema_mode: ``strict`` constrains field keys to the known set;
            ``loose`` lets the model name its own keys. Both exist because
            docs/DESIGN_DECISIONS.md requires the per-field accuracy to be measured before and
            after the constraint rather than assumed.
        sample_size: Documents in the real-LLM sample. A sample, never the
            test set.
        screening_models: Models compared for schema-validation failure rate.
        screening_calls: Extractions per model in that screening comparison.
        max_tokens: Completion limit for an extraction call. Separate from
            ``llm.max_tokens`` because extraction needs far more room: a
            26-field claim form plus a reasoning model's hidden tokens
            overruns the general default, and the provider reports the
            overrun as a flat "Failed to generate JSON" 400 rather than as a
            length error, which is expensive to diagnose from the outside.
    """

    extractor: str
    ocr_source: str
    schema_mode: str
    sample_size: int
    screening_models: tuple[str, ...]
    screening_calls: int
    max_tokens: int


@dataclass(frozen=True)
class LLMConfig:
    """Settings for the LLM layer.

    Defaults are the Groq free plan's published limits, because that is the
    tier this project is built to stay inside. The provider default is ``mock``
    so that a clone with no API key runs the whole suite offline.

    Attributes:
        provider: ``mock``, ``openai_compatible`` or ``anthropic``.
        model: Model identifier passed to the provider.
        base_url: Endpoint root for ``openai_compatible``.
        api_key_env: Name of the environment variable holding the key. The
            name, not the key: no secret belongs in config.
        require_key: Whether a missing key is a startup error. False for a
            local Ollama, which needs no real key.
        temperature: Default sampling temperature.
        max_tokens: Default completion limit.
        timeout_s: Per-request timeout.
        structured_mode: ``json_schema``, ``json_object`` or ``prompt``.
        reasoning_effort: Provider-side reasoning budget (``low``,
            ``medium``, ``high``) or ``None`` to leave it to the provider.
        cache_enabled: Whether to read and write the on-disk response cache.
        cache_dir: Where cache entries live, relative to the repository root.
        budget_path: JSON file holding the day's running totals.
        requests_per_minute: Sliding-window request limit; 0 disables.
        tokens_per_minute: Sliding-window token limit; 0 disables.
        requests_per_day: Daily request ceiling; 0 disables.
        tokens_per_day: Daily token ceiling; 0 disables.
        max_attempts: Total attempts per call, including the first.
        base_delay_s: Backoff delay before the second attempt.
        max_delay_s: Ceiling on any single backoff delay.
        jitter: Fraction of each delay to randomise.
    """

    provider: str
    model: str
    base_url: str | None
    api_key_env: str | None
    require_key: bool
    temperature: float
    max_tokens: int
    timeout_s: float
    structured_mode: str
    reasoning_effort: str | None
    cache_enabled: bool
    cache_dir: str
    budget_path: str
    requests_per_minute: int
    tokens_per_minute: int
    requests_per_day: int
    tokens_per_day: int
    max_attempts: int
    base_delay_s: float
    max_delay_s: float
    jitter: float


@dataclass(frozen=True)
class BundlesConfig:
    """Settings for labelled claim-bundle generation.

    Attributes:
        n_bundles: How many bundles to generate.
        degraded_share: Fraction of bundles whose pages are degraded, in
            ``[0, 1]``. One degradation per bundle, because one bundle is one
            capture session.
        split: Train/val/test fractions, applied per scenario.
        reference_date: The date all bundle dates are anchored to. Fixed rather
            than ``today`` so that regenerating next month cannot change a
            single label.
    """

    n_bundles: int
    degraded_share: float
    split: SplitConfig
    reference_date: date


@dataclass(frozen=True)
class DegradationConfig:
    """One registered degradation and its three severity levels."""

    name: str
    levels: dict[int, dict[str, Any]]

    def params_for(self, level: int) -> dict[str, Any]:
        """Return the parameters for a severity level.

        Args:
            level: Severity level.

        Returns:
            The parameter mapping for that level.

        Raises:
            ConfigError: If the level is not configured.
        """
        try:
            return dict(self.levels[level])
        except KeyError:
            raise ConfigError(
                f"degradation {self.name!r} has no level {level}; "
                f"configured levels are {sorted(self.levels)}"
            ) from None


@dataclass(frozen=True)
class TesseractConfig:
    """Tesseract invocation settings."""

    lang: str
    config: str
    timeout_s: int


@dataclass(frozen=True)
class PaddleConfig:
    """Settings for the optional PaddleOCR engine.

    Attributes:
        lang: Recognition language code.
        use_angle_cls: Whether to run the text-direction classifier.
    """

    lang: str
    use_angle_cls: bool


@dataclass(frozen=True)
class OcrConfig:
    """OCR engine selection and engine-specific settings."""

    engine: str
    tesseract: TesseractConfig
    paddle: PaddleConfig | None = None


@dataclass(frozen=True)
class SegmentationConfig:
    """Connected-component field-region segmentation settings."""

    enabled: bool
    dilate_kernel_width: int
    dilate_kernel_height: int
    min_region_width_frac: float
    min_region_height_frac: float
    max_region_height_frac: float


@dataclass(frozen=True)
class NormalisationConfig:
    """Text normalisation applied before computing CER and WER."""

    lowercase: bool
    collapse_whitespace: bool
    strip: bool
    remove_punctuation: bool


@dataclass(frozen=True)
class AblationConfig:
    """Which pipeline the leave-one-stage-out ablation operates on."""

    pipeline: str


@dataclass(frozen=True)
class FailuresConfig:
    """Worst-case selection settings."""

    top_k: int
    method: str


@dataclass(frozen=True)
class ReportConfig:
    """Report asset generation settings."""

    dpi: int
    stage_sample_docs: int
    stage_sample_degradation: str
    stage_sample_level: int
    headline_method: str


@dataclass(frozen=True)
class EvalConfig:
    """Evaluation, ablation, failure-selection and reporting settings."""

    normalisation: NormalisationConfig
    methods: tuple[str, ...]
    report_splits: tuple[str, ...]
    ablation: AblationConfig
    failures: FailuresConfig
    report: ReportConfig


@dataclass(frozen=True)
class Config:
    """The fully validated DocuLens configuration."""

    seed: int
    paths: Paths
    data: DataConfig
    degradations: dict[str, DegradationConfig]
    pipelines: dict[str, tuple[dict[str, Any], ...]]
    ocr: OcrConfig
    segmentation: SegmentationConfig
    eval: EvalConfig
    bundles: BundlesConfig
    llm: LLMConfig
    classifier: ClassifierConfig
    extraction: ExtractionConfig
    rag: RagConfig
    agent: AgentConfig
    rules_path: Path
    source_path: Path = field(default_factory=lambda: Path("configs/default.yaml"))

    def build_pipeline(self, name: str) -> Pipeline:
        """Construct a named pipeline from the config.

        Args:
            name: A key of :attr:`pipelines`.

        Returns:
            The constructed pipeline.

        Raises:
            ConfigError: If no pipeline by that name is configured.
        """
        if name not in self.pipelines:
            raise ConfigError(
                f"unknown pipeline {name!r}; configured pipelines are {sorted(self.pipelines)}"
            )
        return build_pipeline(name, self.pipelines[name])

    @property
    def pipeline_methods(self) -> tuple[str, ...]:
        """Return the evaluated methods that are pipelines (excluding the baseline)."""
        return tuple(m for m in self.eval.methods if m != BASELINE_METHOD)

    def seed_everything(self) -> None:
        """Seed ``random`` and ``numpy`` from :attr:`seed` for reproducibility.

        Faker is seeded separately in the generator, because its seeding is
        per-instance.
        """
        random.seed(self.seed)
        np.random.seed(self.seed)
        logger.debug("seeded random and numpy with %d", self.seed)


def _require_mapping(raw: Any, where: str) -> dict[str, Any]:
    """Return ``raw`` as a dict, or raise :class:`ConfigError`.

    Args:
        raw: Value to check.
        where: Dotted config path, used in the error message.

    Returns:
        The value as a plain dict.

    Raises:
        ConfigError: If ``raw`` is not a mapping.
    """
    if not isinstance(raw, Mapping):
        raise ConfigError(f"config section {where!r} must be a mapping, got {type(raw).__name__}")
    return dict(raw)


def _require_key(raw: Mapping[str, Any], key: str, where: str) -> Any:
    """Return ``raw[key]``, or raise :class:`ConfigError` naming the location.

    Args:
        raw: Mapping to read from.
        key: Required key.
        where: Dotted config path, used in the error message.

    Returns:
        The value at ``key``.

    Raises:
        ConfigError: If the key is absent.
    """
    if key not in raw:
        raise ConfigError(f"config section {where!r} is missing the required key {key!r}")
    return raw[key]


def _resolve(root: Path, value: str) -> Path:
    """Resolve a config path against the project root.

    Args:
        root: Project root directory.
        value: Absolute or root-relative path string.

    Returns:
        An absolute path.
    """
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path)


def _project_root(config_path: Path) -> Path:
    """Infer the project root from the config file location.

    A config at ``<root>/configs/default.yaml`` yields ``<root>``; any other
    location yields the config file's own directory.

    Args:
        config_path: Path to the YAML config.

    Returns:
        The inferred project root.
    """
    parent = config_path.parent
    return parent.parent if parent.name == "configs" else parent


def load_config(path: str | Path) -> Config:
    """Load, resolve and validate a YAML configuration file.

    Args:
        path: Path to the YAML config file.

    Returns:
        The validated :class:`Config`.

    Raises:
        ConfigError: If the file is missing, unparseable or inconsistent, or if
            it references an unknown stage, pipeline or degradation.
    """
    config_path = Path(path).expanduser()
    if not config_path.is_file():
        raise ConfigError(f"config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"could not parse {config_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{config_path} must contain a top-level mapping")

    root = _project_root(config_path.resolve())
    config = _build_config(raw, root, config_path.resolve())
    _validate(config)
    logger.debug("loaded config from %s (root=%s)", config_path, root)
    return config


def _build_config(raw: Mapping[str, Any], root: Path, source: Path) -> Config:
    """Convert a raw mapping into a :class:`Config` without cross-validation.

    Args:
        raw: Parsed YAML mapping.
        root: Project root for path resolution.
        source: Path of the config file, retained for provenance.

    Returns:
        The populated config.

    Raises:
        ConfigError: If a required section or key is missing or mistyped.
    """
    seed = _require_key(raw, "seed", "<top level>")
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ConfigError(f"seed must be an integer, got {seed!r}")

    paths_raw = _require_mapping(_require_key(raw, "paths", "<top level>"), "paths")
    paths = Paths(
        root=root,
        data_dir=_resolve(root, _require_key(paths_raw, "data_dir", "paths")),
        clean_dir=_resolve(root, _require_key(paths_raw, "clean_dir", "paths")),
        degraded_dir=_resolve(root, _require_key(paths_raw, "degraded_dir", "paths")),
        outputs_dir=_resolve(root, _require_key(paths_raw, "outputs_dir", "paths")),
        stages_dir=_resolve(root, _require_key(paths_raw, "stages_dir", "paths")),
        results_dir=_resolve(root, _require_key(paths_raw, "results_dir", "paths")),
    )

    data_raw = _require_mapping(_require_key(raw, "data", "<top level>"), "data")
    canvas_raw = _require_mapping(_require_key(data_raw, "canvas", "data"), "data.canvas")
    font_raw = _require_mapping(_require_key(data_raw, "font", "data"), "data.font")
    split_raw = _require_mapping(_require_key(data_raw, "split", "data"), "data.split")
    data = DataConfig(
        n_docs=int(_require_key(data_raw, "n_docs", "data")),
        locale=str(_require_key(data_raw, "locale", "data")),
        doc_types=tuple(str(t) for t in _require_key(data_raw, "doc_types", "data")),
        reference_date=_parse_reference_date(_require_key(data_raw, "reference_date", "data")),
        canvas=CanvasConfig(
            width=int(_require_key(canvas_raw, "width", "data.canvas")),
            height=int(_require_key(canvas_raw, "height", "data.canvas")),
            background=int(_require_key(canvas_raw, "background", "data.canvas")),
        ),
        margin=int(_require_key(data_raw, "margin", "data")),
        line_spacing=int(_require_key(data_raw, "line_spacing", "data")),
        text_colour=int(_require_key(data_raw, "text_colour", "data")),
        font=FontConfig(
            candidates=tuple(str(p) for p in _require_key(font_raw, "candidates", "data.font")),
            bold_candidates=tuple(
                str(p) for p in _require_key(font_raw, "bold_candidates", "data.font")
            ),
            size_title=int(_require_key(font_raw, "size_title", "data.font")),
            size_body=int(_require_key(font_raw, "size_body", "data.font")),
        ),
        split=SplitConfig(
            train=float(_require_key(split_raw, "train", "data.split")),
            val=float(_require_key(split_raw, "val", "data.split")),
            test=float(_require_key(split_raw, "test", "data.split")),
        ),
    )

    degradations_raw = _require_mapping(
        _require_key(raw, "degradations", "<top level>"), "degradations"
    )
    degradations: dict[str, DegradationConfig] = {}
    for name, spec in degradations_raw.items():
        spec_map = _require_mapping(spec, f"degradations.{name}")
        levels_raw = _require_mapping(
            _require_key(spec_map, "levels", f"degradations.{name}"),
            f"degradations.{name}.levels",
        )
        levels = {
            int(level): dict(_require_mapping(params, f"degradations.{name}.levels.{level}"))
            for level, params in levels_raw.items()
        }
        degradations[str(name)] = DegradationConfig(name=str(name), levels=levels)

    pipelines_raw = _require_mapping(_require_key(raw, "pipelines", "<top level>"), "pipelines")
    pipelines: dict[str, tuple[dict[str, Any], ...]] = {}
    for name, specs in pipelines_raw.items():
        if not isinstance(specs, Sequence) or isinstance(specs, str):
            raise ConfigError(f"pipelines.{name} must be a list of stage entries")
        pipelines[str(name)] = tuple(
            dict(_require_mapping(spec, f"pipelines.{name}[{i}]")) for i, spec in enumerate(specs)
        )

    ocr_raw = _require_mapping(_require_key(raw, "ocr", "<top level>"), "ocr")
    tess_raw = _require_mapping(_require_key(ocr_raw, "tesseract", "ocr"), "ocr.tesseract")
    paddle_raw = _require_mapping(ocr_raw.get("paddle") or {}, "ocr.paddle")
    ocr = OcrConfig(
        engine=str(_require_key(ocr_raw, "engine", "ocr")),
        tesseract=TesseractConfig(
            lang=str(_require_key(tess_raw, "lang", "ocr.tesseract")),
            config=str(_require_key(tess_raw, "config", "ocr.tesseract")),
            timeout_s=int(_require_key(tess_raw, "timeout_s", "ocr.tesseract")),
        ),
        paddle=PaddleConfig(
            lang=str(paddle_raw.get("lang", "en")),
            use_angle_cls=bool(paddle_raw.get("use_angle_cls", False)),
        ),
    )

    seg_raw = _require_mapping(_require_key(raw, "segmentation", "<top level>"), "segmentation")
    segmentation = SegmentationConfig(
        enabled=bool(_require_key(seg_raw, "enabled", "segmentation")),
        dilate_kernel_width=int(_require_key(seg_raw, "dilate_kernel_width", "segmentation")),
        dilate_kernel_height=int(_require_key(seg_raw, "dilate_kernel_height", "segmentation")),
        min_region_width_frac=float(_require_key(seg_raw, "min_region_width_frac", "segmentation")),
        min_region_height_frac=float(
            _require_key(seg_raw, "min_region_height_frac", "segmentation")
        ),
        max_region_height_frac=float(
            _require_key(seg_raw, "max_region_height_frac", "segmentation")
        ),
    )

    eval_raw = _require_mapping(_require_key(raw, "eval", "<top level>"), "eval")
    norm_raw = _require_mapping(
        _require_key(eval_raw, "normalisation", "eval"), "eval.normalisation"
    )
    abl_raw = _require_mapping(_require_key(eval_raw, "ablation", "eval"), "eval.ablation")
    fail_raw = _require_mapping(_require_key(eval_raw, "failures", "eval"), "eval.failures")
    rep_raw = _require_mapping(_require_key(eval_raw, "report", "eval"), "eval.report")
    eval_cfg = EvalConfig(
        normalisation=NormalisationConfig(
            lowercase=bool(_require_key(norm_raw, "lowercase", "eval.normalisation")),
            collapse_whitespace=bool(
                _require_key(norm_raw, "collapse_whitespace", "eval.normalisation")
            ),
            strip=bool(_require_key(norm_raw, "strip", "eval.normalisation")),
            remove_punctuation=bool(
                _require_key(norm_raw, "remove_punctuation", "eval.normalisation")
            ),
        ),
        methods=tuple(str(m) for m in _require_key(eval_raw, "methods", "eval")),
        report_splits=tuple(str(s) for s in _require_key(eval_raw, "report_splits", "eval")),
        ablation=AblationConfig(pipeline=str(_require_key(abl_raw, "pipeline", "eval.ablation"))),
        failures=FailuresConfig(
            top_k=int(_require_key(fail_raw, "top_k", "eval.failures")),
            method=str(_require_key(fail_raw, "method", "eval.failures")),
        ),
        report=ReportConfig(
            dpi=int(_require_key(rep_raw, "dpi", "eval.report")),
            stage_sample_docs=int(_require_key(rep_raw, "stage_sample_docs", "eval.report")),
            stage_sample_degradation=str(
                _require_key(rep_raw, "stage_sample_degradation", "eval.report")
            ),
            stage_sample_level=int(_require_key(rep_raw, "stage_sample_level", "eval.report")),
            headline_method=str(_require_key(rep_raw, "headline_method", "eval.report")),
        ),
    )

    # The v2 sections are optional so that a v1 config file still loads and
    # still reproduces the v1 numbers without edits.
    bundles_raw = _require_mapping(raw.get("bundles") or {}, "bundles")
    split_raw = _require_mapping(bundles_raw.get("split") or {}, "bundles.split")
    bundles = BundlesConfig(
        n_bundles=int(bundles_raw.get("n_bundles", 60)),
        degraded_share=float(bundles_raw.get("degraded_share", 0.4)),
        split=SplitConfig(
            train=float(split_raw.get("train", 0.5)),
            val=float(split_raw.get("val", 0.2)),
            test=float(split_raw.get("test", 0.3)),
        ),
        reference_date=_parse_reference_date(bundles_raw.get("reference_date", "2026-01-01")),
    )
    rules_raw = _require_mapping(raw.get("rules") or {}, "rules")
    rules_path = _resolve(root, str(rules_raw.get("path", "configs/rules.yaml")))

    llm_raw = _require_mapping(raw.get("llm") or {}, "llm")
    cache_raw = _require_mapping(llm_raw.get("cache") or {}, "llm.cache")
    limits_raw = _require_mapping(llm_raw.get("limits") or {}, "llm.limits")
    retry_raw = _require_mapping(llm_raw.get("retry") or {}, "llm.retry")
    base_url = llm_raw.get("base_url")
    api_key_env = llm_raw.get("api_key_env")
    llm = LLMConfig(
        provider=str(llm_raw.get("provider", "mock")),
        model=str(llm_raw.get("model", "mock-1")),
        base_url=str(base_url) if base_url else None,
        api_key_env=str(api_key_env) if api_key_env else None,
        require_key=bool(llm_raw.get("require_key", True)),
        temperature=float(llm_raw.get("temperature", 0.0)),
        max_tokens=int(llm_raw.get("max_tokens", 512)),
        timeout_s=float(llm_raw.get("timeout_s", 60.0)),
        structured_mode=str(llm_raw.get("structured_mode", "json_object")),
        reasoning_effort=(
            str(llm_raw["reasoning_effort"])
            if llm_raw.get("reasoning_effort") is not None
            else None
        ),
        cache_enabled=bool(cache_raw.get("enabled", True)),
        cache_dir=str(cache_raw.get("dir", "outputs/llm_cache")),
        budget_path=str(limits_raw.get("state_path", "outputs/llm_budget.json")),
        requests_per_minute=int(limits_raw.get("requests_per_minute", 30)),
        tokens_per_minute=int(limits_raw.get("tokens_per_minute", 8000)),
        requests_per_day=int(limits_raw.get("requests_per_day", 1000)),
        tokens_per_day=int(limits_raw.get("tokens_per_day", 200000)),
        max_attempts=int(retry_raw.get("max_attempts", 5)),
        base_delay_s=float(retry_raw.get("base_delay_s", 0.5)),
        max_delay_s=float(retry_raw.get("max_delay_s", 30.0)),
        jitter=float(retry_raw.get("jitter", 0.3)),
    )

    cls_raw = _require_mapping(raw.get("classifier") or {}, "classifier")
    cls_data = _require_mapping(cls_raw.get("data") or {}, "classifier.data")
    cls_split = _require_mapping(cls_data.get("split") or {}, "classifier.data.split")
    cls_base = _require_mapping(cls_raw.get("baseline") or {}, "classifier.baseline")
    cls_cnn = _require_mapping(cls_raw.get("cnn") or {}, "classifier.cnn")
    classifier = ClassifierConfig(
        model=str(cls_raw.get("model", "baseline")),
        data=ClassifierDataConfig(
            per_class=int(cls_data.get("per_class", 24)),
            split=SplitConfig(
                train=float(cls_split.get("train", 0.5)),
                val=float(cls_split.get("val", 0.2)),
                test=float(cls_split.get("test", 0.3)),
            ),
            dir=str(cls_data.get("dir", "data/classify")),
        ),
        baseline=BaselineClassifierConfig(c=float(cls_base.get("c", 1.0))),
        cnn=CNNClassifierConfig(
            arch=str(cls_cnn.get("arch", "resnet18")),
            image_size=int(cls_cnn.get("image_size", 224)),
            epochs=int(cls_cnn.get("epochs", 6)),
            batch_size=int(cls_cnn.get("batch_size", 16)),
            lr=float(cls_cnn.get("lr", 3e-4)),
            device=str(cls_cnn.get("device", "auto")),
            augment_share=float(cls_cnn.get("augment_share", 0.7)),
            weights=str(cls_cnn.get("weights", "")),
        ),
    )

    ext_raw = _require_mapping(raw.get("extraction") or {}, "extraction")
    ext_llm = _require_mapping(ext_raw.get("llm") or {}, "extraction.llm")
    extraction = ExtractionConfig(
        extractor=str(ext_raw.get("extractor", "rules")),
        ocr_source=str(ext_raw.get("ocr_source", "tesseract_pipeline_full")),
        schema_mode=str(ext_raw.get("schema_mode", "strict")),
        sample_size=int(ext_llm.get("sample_size", 30)),
        screening_models=tuple(str(m) for m in ext_llm.get("screening_models", ())),
        screening_calls=int(ext_llm.get("screening_calls", 10)),
        max_tokens=int(ext_llm.get("max_tokens", 2048)),
    )

    rag_raw = _require_mapping(raw.get("rag") or {}, "rag")
    fusion_raw = _require_mapping(rag_raw.get("fusion") or {}, "rag.fusion")
    bm25_raw = _require_mapping(rag_raw.get("bm25") or {}, "rag.bm25")
    support_raw = _require_mapping(rag_raw.get("support") or {}, "rag.support")
    rag = RagConfig(
        embedder=str(rag_raw.get("embedder", "tfidf")),
        model=str(
            rag_raw.get("model", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
        ),
        batch_size=int(rag_raw.get("batch_size", 32)),
        svd_dims=int(rag_raw.get("svd_dims", 128)),
        store=str(rag_raw.get("store", "numpy")),
        retriever=str(rag_raw.get("retriever", "hybrid")),
        rrf_k=float(fusion_raw.get("rrf_k", 60.0)),
        candidates=int(fusion_raw.get("candidates", 20)),
        bm25_weight=float(fusion_raw.get("bm25_weight", 1.0)),
        dense_weight=float(fusion_raw.get("dense_weight", 1.0)),
        bm25_k1=float(bm25_raw.get("k1", 1.5)),
        bm25_b=float(bm25_raw.get("b", 0.75)),
        top_k=int(rag_raw.get("top_k", 5)),
        rerank=bool(rag_raw.get("rerank", False)),
        rerank_model=str(rag_raw.get("rerank_model", "cross-encoder/ms-marco-MiniLM-L-6-v2")),
        support_gate=bool(support_raw.get("enabled", True)),
        min_dense_similarity=float(support_raw.get("min_dense_similarity", 0.45)),
        min_bm25_terms=int(support_raw.get("min_bm25_terms", 2)),
    )

    agent_raw = _require_mapping(raw.get("agent") or {}, "agent")
    agent = AgentConfig(
        min_raw_confidence=float(agent_raw.get("min_raw_confidence", 90.0)),
        amount_tolerance=float(agent_raw.get("amount_tolerance", 0.01)),
        label_window_chars=int(agent_raw.get("label_window_chars", 80)),
        max_tool_calls=int(agent_raw.get("max_tool_calls", 40)),
        max_seconds=float(agent_raw.get("max_seconds", 180.0)),
        explanation=str(agent_raw.get("explanation", "template")),
        document_types=str(agent_raw.get("document_types", "stored")),
        trace_path=str(agent_raw.get("trace_path", "outputs/agent_trace.jsonl")),
        ocr_cache_path=str(agent_raw.get("ocr_cache_path", "outputs/ocr_cache/agent_ocr.jsonl")),
    )
    if agent.document_types not in ("stored", "classifier"):
        raise ConfigError(
            f"agent.document_types must be stored or classifier, got {agent.document_types!r}"
        )
    if agent.explanation not in ("template", "llm"):
        raise ConfigError(f"agent.explanation must be template or llm, got {agent.explanation!r}")

    return Config(
        seed=seed,
        paths=paths,
        data=data,
        degradations=degradations,
        pipelines=pipelines,
        ocr=ocr,
        segmentation=segmentation,
        eval=eval_cfg,
        bundles=bundles,
        llm=llm,
        classifier=classifier,
        extraction=extraction,
        rag=rag,
        agent=agent,
        rules_path=rules_path,
        source_path=source,
    )


def _parse_reference_date(value: Any) -> date:
    """Parse the bundle reference date from the config.

    Args:
        value: An ISO date string, or a ``date`` if PyYAML already parsed one.

    Returns:
        The reference date.

    Raises:
        ConfigError: If the value is not an ISO date.
    """
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError as exc:
        raise ConfigError(
            f"bundles.reference_date must be an ISO date (YYYY-MM-DD), got {value!r}"
        ) from exc


def _validate(config: Config) -> None:
    """Cross-validate a built config.

    Checks corpus sizes, split fractions, severity levels, pipeline stage names
    and parameters (by constructing them), and that every evaluated method,
    ablation target, failure method and headline method resolves.

    Args:
        config: The config to validate.

    Raises:
        ConfigError: On the first inconsistency found.
    """
    if config.data.n_docs < 1:
        raise ConfigError(f"data.n_docs must be >= 1, got {config.data.n_docs}")
    if config.bundles.n_bundles < 1:
        raise ConfigError(f"bundles.n_bundles must be >= 1, got {config.bundles.n_bundles}")
    if config.classifier.model not in ("baseline", "cnn"):
        raise ConfigError(
            f"classifier.model must be 'baseline' or 'cnn', got {config.classifier.model!r}"
        )
    if config.classifier.data.per_class < 2:
        raise ConfigError(
            f"classifier.data.per_class must be >= 2, got {config.classifier.data.per_class}"
        )
    if not 0.0 <= config.classifier.cnn.augment_share <= 1.0:
        raise ConfigError(
            f"classifier.cnn.augment_share must be in [0, 1], got "
            f"{config.classifier.cnn.augment_share}"
        )
    if config.extraction.extractor not in EXTRACTORS:
        raise ConfigError(
            f"extraction.extractor must be one of {list(EXTRACTORS)}, "
            f"got {config.extraction.extractor!r}"
        )
    if config.extraction.schema_mode not in SCHEMA_MODES:
        raise ConfigError(
            f"extraction.schema_mode must be one of {list(SCHEMA_MODES)}, "
            f"got {config.extraction.schema_mode!r}"
        )
    if config.extraction.sample_size < 1:
        raise ConfigError(
            f"extraction.llm.sample_size must be >= 1, got {config.extraction.sample_size}"
        )
    if config.rag.embedder not in RAG_EMBEDDERS:
        raise ConfigError(
            f"rag.embedder must be one of {list(RAG_EMBEDDERS)}, got {config.rag.embedder!r}"
        )
    if config.rag.store not in RAG_STORES:
        raise ConfigError(f"rag.store must be one of {list(RAG_STORES)}, got {config.rag.store!r}")
    if config.rag.retriever not in RETRIEVERS:
        raise ConfigError(
            f"rag.retriever must be one of {list(RETRIEVERS)}, got {config.rag.retriever!r}"
        )
    if config.rag.rrf_k < 0:
        raise ConfigError(f"rag.fusion.rrf_k must be >= 0, got {config.rag.rrf_k}")
    if config.rag.candidates < 1:
        raise ConfigError(f"rag.fusion.candidates must be >= 1, got {config.rag.candidates}")
    if config.rag.top_k < 1:
        raise ConfigError(f"rag.top_k must be >= 1, got {config.rag.top_k}")
    if not -1.0 <= config.rag.min_dense_similarity <= 1.0:
        raise ConfigError(
            "rag.support.min_dense_similarity must be a cosine in [-1, 1], got "
            f"{config.rag.min_dense_similarity}"
        )
    if config.rag.min_bm25_terms < 0:
        raise ConfigError(
            f"rag.support.min_bm25_terms must be >= 0, got {config.rag.min_bm25_terms}"
        )
    if not 0.0 <= config.rag.bm25_b <= 1.0:
        raise ConfigError(f"rag.bm25.b must be in [0, 1], got {config.rag.bm25_b}")
    if config.llm.provider not in ("mock", "openai_compatible", "anthropic"):
        raise ConfigError(
            f"llm.provider must be one of ['mock', 'openai_compatible', 'anthropic'], "
            f"got {config.llm.provider!r}"
        )
    if config.llm.structured_mode not in ("json_schema", "json_object", "prompt"):
        raise ConfigError(
            f"llm.structured_mode must be one of ['json_schema', 'json_object', 'prompt'], "
            f"got {config.llm.structured_mode!r}"
        )
    if config.llm.reasoning_effort is not None and config.llm.reasoning_effort not in (
        REASONING_EFFORTS
    ):
        raise ConfigError(
            f"llm.reasoning_effort must be null or one of {list(REASONING_EFFORTS)}, "
            f"got {config.llm.reasoning_effort!r}"
        )
    if config.llm.provider == "openai_compatible" and not config.llm.base_url:
        raise ConfigError("llm.base_url is required when llm.provider is 'openai_compatible'")
    if config.llm.max_attempts < 1:
        raise ConfigError(f"llm.retry.max_attempts must be >= 1, got {config.llm.max_attempts}")
    if not 0.0 <= config.llm.jitter <= 1.0:
        raise ConfigError(f"llm.retry.jitter must be in [0, 1], got {config.llm.jitter}")
    if not 0.0 <= config.bundles.degraded_share <= 1.0:
        raise ConfigError(
            f"bundles.degraded_share must be in [0, 1], got {config.bundles.degraded_share}"
        )
    if not config.data.doc_types:
        raise ConfigError("data.doc_types must list at least one document type")
    if config.data.canvas.width < 1 or config.data.canvas.height < 1:
        raise ConfigError("data.canvas width and height must be positive")
    config.data.split.validate()

    if not config.degradations:
        raise ConfigError("at least one degradation must be configured")
    from doculens.data.degradations import DEGRADATION_REGISTRY

    for name, degradation in config.degradations.items():
        if name not in DEGRADATION_REGISTRY:
            raise ConfigError(
                f"unknown degradation {name!r}; registered degradations are "
                f"{sorted(DEGRADATION_REGISTRY)}"
            )
        missing = set(REQUIRED_SEVERITY_LEVELS) - set(degradation.levels)
        extra = set(degradation.levels) - set(REQUIRED_SEVERITY_LEVELS)
        if missing or extra:
            raise ConfigError(
                f"degradation {name!r} must define exactly levels "
                f"{list(REQUIRED_SEVERITY_LEVELS)}, got {sorted(degradation.levels)}"
            )

    if not config.pipelines:
        raise ConfigError("at least one pipeline must be configured")
    for name in config.pipelines:
        try:
            config.build_pipeline(name)
        except (ValueError, KeyError) as exc:
            raise ConfigError(f"invalid pipeline {name!r}: {exc}") from exc

    if not config.eval.methods:
        raise ConfigError("eval.methods must list at least one method")
    for method in config.eval.methods:
        if method != BASELINE_METHOD and method not in config.pipelines:
            raise ConfigError(
                f"eval.methods references {method!r}, which is neither {BASELINE_METHOD!r} "
                f"nor a configured pipeline ({sorted(config.pipelines)})"
            )
    valid_splits = {"train", "val", "test"}
    for split in config.eval.report_splits:
        if split not in valid_splits:
            raise ConfigError(f"eval.report_splits contains unknown split {split!r}")
    if config.eval.ablation.pipeline not in config.pipelines:
        raise ConfigError(
            f"eval.ablation.pipeline {config.eval.ablation.pipeline!r} is not a configured pipeline"
        )
    if config.eval.failures.method not in config.eval.methods:
        raise ConfigError(
            f"eval.failures.method {config.eval.failures.method!r} is not in eval.methods"
        )
    if config.eval.failures.top_k < 1:
        raise ConfigError("eval.failures.top_k must be >= 1")
    if config.eval.report.headline_method not in config.eval.methods:
        raise ConfigError(
            f"eval.report.headline_method {config.eval.report.headline_method!r} "
            "is not in eval.methods"
        )
    if config.eval.report.dpi < 1:
        raise ConfigError("eval.report.dpi must be >= 1")
    if config.eval.report.stage_sample_degradation not in config.degradations:
        raise ConfigError(
            f"eval.report.stage_sample_degradation "
            f"{config.eval.report.stage_sample_degradation!r} is not a configured degradation"
        )
    if config.ocr.engine not in OCR_ENGINES:
        raise ConfigError(
            f"ocr.engine {config.ocr.engine!r} is not implemented; available engines are "
            f"{list(OCR_ENGINES)} (see docs/EXTENDING.md to add one)"
        )
