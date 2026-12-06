"""Single command-line entry point for the whole DocuLens pipeline.

Subcommands mirror the stages of the experiment, and ``all`` runs them in
order. Every subcommand takes the same ``--config``, so a variant experiment is
a copy of the YAML file rather than a code change.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from dataclasses import replace
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from doculens.config import (
    EXTRACTORS,
    RAG_EMBEDDERS,
    RAG_STORES,
    RETRIEVERS,
    SCHEMA_MODES,
    Config,
    ConfigError,
    load_config,
)
from doculens.data.bundles import (
    claim_number_history,
    document_manifest,
    generate_bundles,
    load_bundle,
)
from doculens.data.corpus import (
    CorpusError,
    build_degraded_corpus,
    load_degraded_manifest,
    select_evaluation_items,
)
from doculens.data.generator import generate_corpus
from doculens.data.integrity import IntegrityError, verify, write_hash_manifest
from doculens.env import load_dotenv
from doculens.eval import extraction_eval, retrieval_eval
from doculens.eval.ablation import run_ablation
from doculens.eval.failures import generate_failure_assets
from doculens.eval.ocr_compare import (
    CheckpointStore,
    TranscriptStore,
    build_ocr_methods,
    checkpoint_path,
    compare_with_v1,
    confidence_tracks_cer,
    evaluate_methods,
    filter_conditions,
    ok_rows,
    parse_conditions,
    rescore_from_transcripts,
    select_documents,
    summarise_confidence,
    transcript_path,
    v1_disagreements,
)
from doculens.eval.ocr_compare import summarise as summarise_ocr
from doculens.eval.ocr_compare import summarise_by_degradation as summarise_ocr_by_degradation
from doculens.eval.ocr_timing import probe_methods, project, timing_frame
from doculens.eval.report import build_report
from doculens.eval.runner import default_jobs, run_and_save, summarise_overall
from doculens.extraction.base import ExtractionRequest
from doculens.extraction.registry import build_extractor
from doculens.llm.base import LLMError, system, user
from doculens.llm.prompts import PromptError, render_prompt
from doculens.llm.registry import build_client
from doculens.logging_setup import configure_logging
from doculens.ocr.base import OCRError
from doculens.ocr.tesseract_engine import TesseractEngine, ensure_tesseract
from doculens.privacy import preview
from doculens.rag.corpus import CorpusError as ClauseCorpusError
from doculens.rag.corpus import write_manifest
from doculens.rag.index import build_index, load_index, save_index
from doculens.rules.engine import RuleConfigError, RuleEngine
from doculens.vision.base import ClassifierError
from doculens.vision.dataset import augmented_training_images
from doculens.vision.dataset import build_corpus as build_classifier_corpus
from doculens.vision.dataset import load_image as load_classifier_image
from doculens.vision.dataset import load_manifest as load_classifier_manifest
from doculens.vision.dataset import samples as classifier_samples
from doculens.vision.evaluate import by_condition, confusion, marker_gap, predict_split
from doculens.vision.evaluate import summarise as summarise_classifier
from doculens.vision.registry import CLASSIFIERS, build_classifier
from doculens.vision.registry import model_path as classifier_model_path

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = Path("configs/default.yaml")

_OCR_COMMANDS = frozenset({"run", "ablate", "all"})

EXIT_OK = 0
EXIT_USAGE = 2

DEFAULT_PROBE_IMAGES = 5
"""Images timed per method by ``eval-ocr --probe``.

Enough to see the spread between a fast and a slow page and to project a job
from; not enough to quote as a benchmark, which is why the sample size is
printed with every figure the probe produces.
"""

DEFAULT_OCR_TIMEOUT_S = 120.0
"""Per-call time budget for ``eval-ocr``.

PaddleOCR's slowest observed page in the OCR engines was about 7 s, so two minutes
is roughly seventeen times the worst case: high enough that no healthy call can
trip it, low enough that a wedged call cannot eat a whole night.
"""


def build_parser() -> argparse.ArgumentParser:
    """Construct the argument parser for every subcommand.

    Returns:
        The configured parser.
    """
    parser = argparse.ArgumentParser(
        prog="doculens",
        description=(
            "Classical DIP preprocessing pipeline for OCR of Indian insurance claim "
            "documents: generate a synthetic corpus, degrade it, compare preprocessing "
            "pipelines against a raw baseline, and write the report assets."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-c", "--config", type=Path, default=DEFAULT_CONFIG, help="path to the YAML config"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    parser.add_argument(
        "--no-progress", action="store_true", help="disable progress bars (useful in CI logs)"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser("generate", help="generate the synthetic clean corpus")
    generate.add_argument(
        "--n-docs", type=int, default=None, help="override data.n_docs for a quick run"
    )

    subparsers.add_parser("degrade", help="apply every degradation at every severity level")

    run = subparsers.add_parser("run", help="evaluate every method over the corpus")
    _add_eval_arguments(run)
    run.add_argument(
        "--methods", nargs="+", default=None, help="override eval.methods for this run"
    )

    ablate = subparsers.add_parser("ablate", help="leave-one-stage-out ablation")
    _add_eval_arguments(ablate)
    ablate.add_argument(
        "--pipeline", default=None, help="override eval.ablation.pipeline for this run"
    )

    subparsers.add_parser("report", help="write tables, charts and figures from existing results")

    bundles = subparsers.add_parser(
        "generate-bundles", help="generate labelled claim bundles for the decision engine"
    )
    bundles.add_argument(
        "--n-bundles", type=int, default=None, help="override bundles.n_bundles for a quick run"
    )
    bundles.add_argument(
        "--check",
        action="store_true",
        help="also run the rule engine over every bundle and report label agreement",
    )

    subparsers.add_parser("build-corpus-manifest", help="index the policy and KYC clause corpus")

    decide = subparsers.add_parser(
        "decide", help="decide stored bundles from their page images with the intake agent"
    )
    inj = subparsers.add_parser(
        "eval-injection", help="run the six injection attacks through the live LLM explanation"
    )
    inj.add_argument("--base", required=True, help="a val/train bundle with a non-ACCEPT decision")
    inj.add_argument("--model", default="openai/gpt-oss-20b", help="live model on Groq")
    inj.add_argument("--live", action="store_true", help="really call the configured LLM")
    var = subparsers.add_parser(
        "classifier-variance", help="summarise the ten CNN seeds and run the enhanced-page ablation"
    )
    var.add_argument("--ablation", action="store_true", help="also classify DIP-enhanced pages")
    ev_agent = subparsers.add_parser(
        "eval-agent", help="run the API-free end-to-end evaluation on the test split, once"
    )
    ev_agent.add_argument("--split", default="test", help="test for the report; val to smoke-test")
    ev_agent.add_argument("--limit", type=int, default=None, help="smoke tests only")
    subparsers.add_parser(
        "eval-failures", help="failure analysis and classifier trace for the test evaluation"
    )
    expl = subparsers.add_parser(
        "eval-explanations", help="LLM explanation sample over 20 stratified test bundles"
    )
    expl.add_argument("--live", action="store_true", help="really call the LLM")
    expl.add_argument("--n", type=int, default=20)
    expl.add_argument(
        "--only-decision",
        default=None,
        help="re-run only the sample's bundles with this decision; writes a separate file",
    )
    expl.add_argument("--model", default="openai/gpt-oss-20b")
    expl.add_argument(
        "--token-cap", type=int, default=60000, help="daily-budget ceiling for the run"
    )
    subparsers.add_parser(
        "eval-document-types",
        help="ablation: oracle versus classifier-predicted document types, test split",
    )
    fault = subparsers.add_parser(
        "eval-fault-injection", help="corrupt decisive amounts on train/val bundles; gates on/off"
    )
    fault.add_argument("--limit", type=int, default=None, help="bundles, for smoke tests")
    sweep = subparsers.add_parser(
        "sweep-amount-tolerance", help="choose the amount tolerance on val transcripts (no OCR)"
    )
    sweep.add_argument("--unused", action="store_true", help=argparse.SUPPRESS)
    decide.add_argument("bundles", nargs="*", help="bundle ids, e.g. bundle_001")
    decide.add_argument("--split", default="test", help="split to sample when no ids are given")
    decide.add_argument("--limit", type=int, default=10, help="bundles to sample")

    serve = subparsers.add_parser(
        "serve-mcp", help="serve the six DocuLens tools over MCP on stdio"
    )
    serve.add_argument(
        "--list-tools",
        action="store_true",
        help="print the tool catalogue as JSON and exit, without starting a server",
    )

    build_idx = subparsers.add_parser(
        "build-index", help="build and save the clause retrieval index"
    )
    build_idx.add_argument("--embedder", default=None, choices=RAG_EMBEDDERS)
    build_idx.add_argument("--store", default=None, choices=RAG_STORES)

    search_cmd = subparsers.add_parser("search", help="retrieve clauses for a query")
    search_cmd.add_argument("query", help="natural-language query")
    search_cmd.add_argument("--top-k", type=int, default=None, help="results to return")
    search_cmd.add_argument(
        "--retriever", default=None, choices=RETRIEVERS, help="override rag.retriever"
    )
    search_cmd.add_argument(
        "--rebuild",
        action="store_true",
        help="build the index in memory instead of loading a saved one",
    )

    ret_eval = subparsers.add_parser(
        "eval-retrieval", help="score BM25, dense and hybrid on the labelled query set"
    )
    ret_eval.add_argument(
        "--split",
        default="test",
        choices=("dev", "test", "all"),
        help="which query split to report on (default: test, scored once)",
    )
    ret_eval.add_argument("--embedder", default=None, choices=RAG_EMBEDDERS)
    ret_eval.add_argument(
        "--tune",
        action="store_true",
        help="search fusion settings on the dev split first and report the grid",
    )
    ret_eval.add_argument("--label", default=None, help="suffix for the written results")

    extract = subparsers.add_parser(
        "eval-extraction",
        help="score field extraction against the generator's supervision",
    )
    extract.add_argument(
        "--extractor",
        default=None,
        choices=EXTRACTORS,
        help="which extractor to evaluate (default: extraction.extractor)",
    )
    extract.add_argument(
        "--ocr-source",
        nargs="+",
        default=None,
        help=(
            "stored transcript sources to read, named by eval-ocr method "
            "(default: every source present in the transcripts)"
        ),
    )
    extract.add_argument(
        "--docs",
        type=int,
        default=None,
        help="evaluate only the first N test-split documents",
    )
    extract.add_argument("--split", default="test", help="split to evaluate (default: test)")
    extract.add_argument(
        "--transcripts",
        default="ocr_compare",
        help="label of the stored transcript set to read (default: ocr_compare)",
    )
    extract.add_argument(
        "--source",
        default="corpus",
        choices=("corpus", "bundles"),
        help="read the standalone corpus (default) or the documents inside bundles",
    )
    extract.add_argument(
        "--schema-mode",
        default=None,
        choices=SCHEMA_MODES,
        help="constrain field keys to the known set, or let the model name them",
    )
    extract.add_argument(
        "--provider", default=None, help="override llm.provider for a real-model run"
    )
    extract.add_argument("--llm-model", default=None, help="override llm.model")
    extract.add_argument("--base-url", default=None, help="override llm.base_url")
    extract.add_argument("--api-key-env", default=None, help="override llm.api_key_env")
    extract.add_argument(
        "--structured-mode",
        default=None,
        choices=("json_schema", "json_object", "prompt"),
        help="override llm.structured_mode",
    )
    extract.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass the on-disk LLM cache, so a measurement is of a real call",
    )
    extract.add_argument(
        "--probe-tokens",
        type=int,
        nargs="?",
        const=1,
        default=None,
        help=(
            "measure tokens on N real extraction calls, print the projected daily "
            "budget use for the configured sample, and exit without the sample run"
        ),
    )
    extract.add_argument(
        "--screen",
        nargs="+",
        default=None,
        help=(
            "screening comparison: run extraction.llm.screening_calls extractions on "
            "each named model and report schema-validation failures, then exit"
        ),
    )
    extract.add_argument(
        "--no-field-list",
        action="store_true",
        help=(
            "withhold the field keys from the prompt, so the model must name them "
            "itself. Only for the measurement that separates key naming from schema "
            "enforcement; never for a real run"
        ),
    )
    extract.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help=(
            "override extraction.llm.sample_size. The draw is incremental, so a "
            "smaller size is a subset of a larger one and the two stay paired"
        ),
    )
    extract.add_argument(
        "--label",
        default=None,
        help="name this run, so it writes results/extraction_*__<label>.csv",
    )

    ocr_cmp = subparsers.add_parser(
        "eval-ocr", help="compare OCR engines on the test split, raw and preprocessed"
    )
    ocr_cmp.add_argument(
        "--docs",
        type=int,
        default=None,
        help="evaluate only the first N test-split documents (PaddleOCR is slow)",
    )
    ocr_cmp.add_argument(
        "--source",
        default="corpus",
        choices=("corpus", "bundles"),
        help=(
            "which pages to read: the standalone degraded corpus (default), or the "
            "documents inside generated bundles, which is where pan_card and "
            "driving_licence pages live"
        ),
    )
    ocr_cmp.add_argument(
        "--split",
        default="test",
        help=(
            "corpus split to read (default: test). Use val for a held-out check, "
            "which writes its own results and checkpoint when given --label"
        ),
    )
    ocr_cmp.add_argument(
        "--pipeline", default=None, help="DIP pipeline to compare against raw input"
    )
    ocr_cmp.add_argument(
        "--engines",
        nargs="+",
        default=None,
        help="engines to compare (default: every implemented engine that is installed)",
    )
    ocr_cmp.add_argument(
        "--limit",
        type=int,
        default=None,
        help="evaluate at most this many images (after --docs and --conditions)",
    )
    ocr_cmp.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help="capture conditions to include, as 'blur' or 'blur:1' (default: all 16)",
    )
    ocr_cmp.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_OCR_TIMEOUT_S,
        help="per-call time budget in seconds; 0 disables it",
    )
    ocr_cmp.add_argument(
        "--probe",
        type=int,
        nargs="?",
        const=DEFAULT_PROBE_IMAGES,
        default=None,
        help=(
            f"time N images per method (default {DEFAULT_PROBE_IMAGES}), print the projected "
            "cost of the selected scope, and exit without running it"
        ),
    )
    ocr_cmp.add_argument(
        "--label",
        default=None,
        help=(
            "name this run, so a partial run writes results/ocr_long__<label>.csv and keeps "
            "its own checkpoint instead of overwriting the full comparison"
        ),
    )
    ocr_cmp.add_argument(
        "--no-resume",
        action="store_true",
        help="ignore any existing checkpoint and re-run every call from scratch",
    )
    ocr_cmp.add_argument(
        "--rescore",
        action="store_true",
        help=(
            "recompute CER, WER and field accuracy from stored transcripts against the "
            "current references, calling no OCR engine, then rewrite the checkpoint"
        ),
    )

    train_cls = subparsers.add_parser(
        "train-classifier", help="build the classification corpus and train a classifier"
    )
    train_cls.add_argument("--model", default=None, help="baseline | cnn")
    train_cls.add_argument(
        "--rebuild-corpus", action="store_true", help="regenerate the corpus before training"
    )
    train_cls.add_argument("--seed", type=int, default=None, help="training seed (default: config)")
    train_cls.add_argument(
        "--out-dir", type=Path, default=None, help="where to save weights and the sidecar JSON"
    )
    train_cls.add_argument("--epochs", type=int, default=None, help="override cnn epochs")
    train_cls.add_argument(
        "--limit", type=int, default=None, help="train on a strided subset of N pages (dry runs)"
    )

    eval_cls = subparsers.add_parser(
        "eval-classifier", help="evaluate a trained classifier on the test split"
    )
    eval_cls.add_argument("--model", default=None, help="baseline | cnn")
    eval_cls.add_argument("--weights", type=Path, default=None, help="evaluate this weights file")
    eval_cls.add_argument(
        "--seed", default=None, help="seed label for the rows (default: from the sidecar)"
    )
    eval_cls.add_argument(
        "--all-models", action="store_true", help="evaluate every trained classifier"
    )

    subparsers.add_parser("hash-data", help="record SHA-256 hashes of all generated data")

    llm_check = subparsers.add_parser(
        "llm-check", help="send one tiny request through the configured LLM provider"
    )
    llm_check.add_argument("--provider", default=None, help="override llm.provider for this check")
    llm_check.add_argument(
        "--bypass-cache",
        action="store_true",
        help="force a real request even if this exact call is cached",
    )

    check = subparsers.add_parser(
        "check-data", help="verify generated data against its recorded hashes"
    )
    check.add_argument(
        "--skip-generator",
        action="store_true",
        help="only compare hashes; do not regenerate a sample for comparison",
    )
    check.add_argument(
        "--strict",
        action="store_true",
        help="also fail when recorded data is absent, not only when it is corrupt",
    )

    everything = subparsers.add_parser(
        "all", help="generate, degrade, run, ablate and report in one go"
    )
    _add_eval_arguments(everything)
    everything.add_argument("--n-docs", type=int, default=None, help="override data.n_docs")
    everything.add_argument(
        "--skip-ablation", action="store_true", help="skip the ablation stage (it is the slowest)"
    )
    return parser


def _add_eval_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the arguments shared by every OCR-running subcommand.

    Args:
        parser: Subcommand parser to extend.
    """
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=f"OCR worker threads (default: {default_jobs()} on this machine)",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=None,
        help="override eval.report_splits (reported numbers should use test only)",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="evaluate at most this many corpus images"
    )


def _engine(config: Config) -> TesseractEngine:
    """Build the OCR engine named in the config.

    Args:
        config: Validated configuration.

    Returns:
        The configured engine.
    """
    return TesseractEngine.from_config(config.ocr.tesseract)


def _selected_manifest(config: Config, args: argparse.Namespace) -> pd.DataFrame:
    """Select the corpus rows an OCR subcommand should evaluate.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        The selected manifest rows.
    """
    splits = tuple(args.splits) if getattr(args, "splits", None) else None
    return select_evaluation_items(config, splits=splits, limit=getattr(args, "limit", None))


def command_generate(config: Config, args: argparse.Namespace) -> int:
    """Generate the synthetic clean corpus.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    manifest = generate_corpus(config, n_docs=args.n_docs, show_progress=not args.no_progress)
    counts = manifest["split"].value_counts().sort_index()
    print(f"\nGenerated {len(manifest)} documents in {config.paths.clean_dir}")
    print("  split sizes: " + ", ".join(f"{k}={v}" for k, v in counts.items()))
    print(f"  manifest:    {config.paths.manifest_clean}")
    return EXIT_OK


def command_degrade(config: Config, args: argparse.Namespace) -> int:
    """Apply every configured degradation to the clean corpus.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    manifest = build_degraded_corpus(config, show_progress=not args.no_progress)
    print(f"\nBuilt {len(manifest)} corpus images in {config.paths.degraded_dir}")
    print(f"  conditions: {manifest.groupby(['degradation', 'level']).ngroups} per document")
    print(f"  manifest:   {config.paths.manifest_degraded}")
    return EXIT_OK


def command_run(config: Config, args: argparse.Namespace) -> int:
    """Evaluate every configured method over the corpus.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    manifest = _selected_manifest(config, args)
    results = run_and_save(
        config=config,
        manifest=manifest,
        engine=_engine(config),
        methods=args.methods,
        jobs=args.jobs,
        show_progress=not args.no_progress,
    )
    predictions = pd.read_csv(config.paths.results_dir / "predictions.csv")
    failures = generate_failure_assets(config, results, predictions, manifest)
    _print_overall(results)
    print(f"\n  results:  {config.paths.results_long}")
    print(f"  failures: {len(failures)} figures in {config.paths.failures_dir}")
    return EXIT_OK


def command_ablate(config: Config, args: argparse.Namespace) -> int:
    """Run the leave-one-stage-out ablation.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    manifest = _selected_manifest(config, args)
    summary, _ = run_ablation(
        config=config,
        manifest=manifest,
        engine=_engine(config),
        pipeline_name=args.pipeline,
        jobs=args.jobs,
        show_progress=not args.no_progress,
    )
    print("\nAblation (positive delta = removing the stage made CER worse):")
    for row in summary.itertuples(index=False):
        label = row.removed_stage or "(full pipeline)"
        print(f"  {label:<24s} CER {row.cer_mean:.4f}   delta {row.delta_cer_vs_full:+.4f}")
    print(f"\n  ablation: {config.paths.ablation_csv}")
    return EXIT_OK


def command_report(config: Config, args: argparse.Namespace) -> int:
    """Write every report asset from the results already on disk.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    del args
    written = build_report(config)
    print(f"\nWrote {len(written)} report assets:")
    for path in written:
        print(f"  {path.relative_to(config.paths.root)}")
    return EXIT_OK


def command_all(config: Config, args: argparse.Namespace) -> int:
    """Run the whole experiment end to end.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    generate_corpus(config, n_docs=args.n_docs, show_progress=not args.no_progress)
    build_degraded_corpus(config, show_progress=not args.no_progress)

    manifest = _selected_manifest(config, args)
    engine = _engine(config)
    results = run_and_save(
        config=config,
        manifest=manifest,
        engine=engine,
        jobs=args.jobs,
        show_progress=not args.no_progress,
    )
    if not args.skip_ablation:
        run_ablation(
            config=config,
            manifest=manifest,
            engine=engine,
            jobs=args.jobs,
            show_progress=not args.no_progress,
        )
    predictions = pd.read_csv(config.paths.results_dir / "predictions.csv")
    generate_failure_assets(config, results, predictions, manifest)
    build_report(config)

    _print_overall(results)
    _print_headline_by_degradation(config, results)
    print(f"\n  results directory: {config.paths.results_dir}")
    return EXIT_OK


def _print_overall(results: pd.DataFrame) -> None:
    """Print the per-method summary table to stdout.

    Args:
        results: Tidy long-format results.
    """
    overall = summarise_overall(results)
    print("\nMean CER / WER per method (lower is better):")
    print(f"  {'method':<22s} {'CER':>8s} {'WER':>8s} {'ms/img':>9s}")
    for row in overall.itertuples(index=False):
        print(
            f"  {row.method:<22s} {row.cer_mean:8.4f} {row.wer_mean:8.4f} "
            f"{row.runtime_ms_mean:9.1f}"
        )


def _print_headline_by_degradation(config: Config, results: pd.DataFrame) -> None:
    """Print baseline versus headline-pipeline CER for each degradation.

    Args:
        config: Validated configuration.
        results: Tidy long-format results.
    """
    from doculens.config import BASELINE_METHOD

    headline = config.eval.report.headline_method
    pivot = results.pivot_table(index="degradation", columns="method", values="cer", aggfunc="mean")
    if BASELINE_METHOD not in pivot.columns or headline not in pivot.columns:
        return
    print(f"\nMean CER by degradation ({BASELINE_METHOD} vs {headline}):")
    print(f"  {'degradation':<14s} {'baseline':>10s} {headline:>20s} {'change':>10s}")
    for degradation, row in pivot.iterrows():
        base, head = float(row[BASELINE_METHOD]), float(row[headline])
        change = f"{(head - base) / base * 100:+.1f}%" if base else "n/a"
        print(f"  {degradation:<14s} {base:10.4f} {head:20.4f} {change:>10s}")


def command_generate_bundles(config: Config, args: argparse.Namespace) -> int:
    """Generate labelled claim bundles and print the decision distribution.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    manifest = generate_bundles(
        config, n_bundles=args.n_bundles, show_progress=not args.no_progress
    )
    print(f"\nGenerated {len(manifest)} bundles in {config.paths.bundles_dir}")
    print("\n  expected decision distribution")
    for decision, count in manifest["expected_decision"].value_counts().sort_index().items():
        share = count / len(manifest) * 100.0
        print(f"    {decision:<10s} {count:4d}  ({share:4.1f}%)")
    print("\n  scenarios")
    for scenario, count in manifest["scenario"].value_counts().sort_index().items():
        print(f"    {scenario:<28s} {count:4d}")
    table = pd.crosstab(manifest["split"], manifest["expected_decision"])
    for decision in ("ACCEPT", "ESCALATE", "REJECT"):
        if decision not in table.columns:
            table[decision] = 0
    table = table[["ACCEPT", "ESCALATE", "REJECT"]]
    print("\n  per split")
    print(f"    {'split':<8s} {'ACCEPT':>8s} {'ESCALATE':>9s} {'REJECT':>8s} {'total':>7s}")
    for split in sorted(table.index):
        row = table.loc[split]
        total = int(row.sum())
        print(
            f"    {split:<8s} {int(row['ACCEPT']):8d} {int(row['ESCALATE']):9d} "
            f"{int(row['REJECT']):8d} {total:7d}"
        )
    multi = int((manifest["n_rules"] > 1).sum())
    degraded = int((manifest["degradation"] != "none").sum())
    print(f"\n  multi-rule:  {multi}/{len(manifest)} bundles fire more than one rule")
    print(f"  degraded:    {degraded}/{len(manifest)} bundles")
    print(f"  manifest:    {config.paths.manifest_bundles}")

    if args.check:
        _check_bundle_labels(config, manifest)
    return EXIT_OK


def _check_bundle_labels(config: Config, manifest: pd.DataFrame) -> None:
    """Run the rule engine over every generated bundle and report agreement.

    The labels come from how each bundle was constructed, never from the
    engine, so this is a real check: a disagreement means either the generator
    or the rules are wrong.

    Args:
        config: Validated configuration.
        manifest: The bundle manifest just written.
    """
    engine = RuleEngine.from_path(config.rules_path)
    disagreements: list[str] = []
    for row in manifest.itertuples(index=False):
        loaded = load_bundle(config.paths.root / row.directory)
        verdict = engine.evaluate(
            loaded.bundle, seen_claim_numbers=claim_number_history(manifest, row.bundle_id)
        )
        if (
            verdict.decision is not loaded.expected_decision
            or verdict.cited_rule_ids != loaded.expected_deciding_rule_ids
            or verdict.all_rule_ids != loaded.expected_rule_ids
        ):
            disagreements.append(
                f"    {row.bundle_id} ({row.scenario}): expected "
                f"{loaded.expected_decision.value} deciding="
                f"{list(loaded.expected_deciding_rule_ids)} "
                f"all={list(loaded.expected_rule_ids)}, got "
                f"{verdict.decision.value} deciding={list(verdict.cited_rule_ids)} "
                f"all={list(verdict.all_rule_ids)}"
            )
    print(f"\n  engine:      {engine.name}")
    if disagreements:
        print(f"  DISAGREEMENTS: {len(disagreements)}/{len(manifest)}")
        for line in disagreements:
            print(line)
    else:
        print(f"  agreement:   {len(manifest)}/{len(manifest)} bundles match their labels")


def command_build_corpus_manifest(config: Config, args: argparse.Namespace) -> int:
    """Index the clause corpus and write its manifest.

    Args:
        config: Validated configuration.
        args: Parsed arguments. Unused.

    Returns:
        Process exit code.
    """
    del args
    destination = write_manifest(config.paths.corpus_dir, config.paths.root)
    manifest = pd.read_csv(destination)
    engine = RuleEngine.from_path(config.rules_path)
    known = set(manifest["clause_id"])
    unresolved = [rule_id for rule_id in engine.rules.rule_ids if rule_id not in known]

    print(f"\nIndexed {len(manifest)} clauses from {config.paths.corpus_dir}")
    for category, count in manifest["category"].value_counts().sort_index().items():
        print(f"    {category:<22s} {count:3d}")
    print(f"  manifest:    {destination}")
    if unresolved:
        print(f"  ERROR: rule ids with no clause: {unresolved}", file=sys.stderr)
        return EXIT_USAGE
    print(f"  every one of the {len(engine.rules.rule_ids)} rule ids resolves to a clause")
    return EXIT_OK


def command_hash_data(config: Config, args: argparse.Namespace) -> int:
    """Record SHA-256 hashes of every generated data file.

    Args:
        config: Validated configuration.
        args: Parsed arguments. Unused.

    Returns:
        Process exit code.
    """
    del args
    destination = write_hash_manifest(config)
    manifest = pd.read_csv(destination)
    print(f"\nRecorded {len(manifest)} file hashes")
    print(f"  total size: {manifest['n_bytes'].sum() / 1e6:.1f} MB")
    print(f"  manifest:   {destination}")
    return EXIT_OK


def command_check_data(config: Config, args: argparse.Namespace) -> int:
    """Verify generated data against its recorded hashes.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code: 0 when the data matches, 2 when it does not.
    """
    report = verify(config, check_generator=not args.skip_generator)
    message = report.describe()
    if report.ok:
        print(f"\n{message}")
        return EXIT_OK
    # Absence is not corruption: a fresh clone has data it has not generated
    # yet, and `make all` must stay green for someone who only wants v1.
    failed = report.corrupt or args.strict
    print(f"\n{message}", file=sys.stderr if failed else sys.stdout)
    return EXIT_USAGE if failed else EXIT_OK


def command_llm_check(config: Config, args: argparse.Namespace) -> int:
    """Send one tiny request through the configured provider and report it.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    client = build_client(config, provider=args.provider)
    prompt = render_prompt("llm_check", 1)
    started = time.perf_counter()
    response = client.complete(
        [system("You are a health check. Answer in one word."), user(prompt)],
        # The configured ceiling, not a hardcoded small one: the check should
        # exercise the settings a real call will use. A reasoning model spends
        # tokens before emitting content, so a tight ceiling returns an empty
        # string that looks like success -- see the warning below.
        max_tokens=config.llm.max_tokens,
        bypass_cache=args.bypass_cache,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    print(f"\nprovider:   {response.provider}")
    print(f"model:      {response.model}")
    print(f"reply:      {preview(response.text, 80)!r}")
    print(f"latency:    {response.latency_ms:.0f} ms (wall {elapsed_ms:.0f} ms)")
    print(
        f"tokens:     {response.usage.prompt_tokens} prompt + "
        f"{response.usage.completion_tokens} completion = {response.usage.total_tokens}"
    )
    print(f"cached:     {response.cached}")
    print(f"attempts:   {response.attempts}")
    print(f"finish:     {response.finish_reason or 'not reported'}")
    status = client.budget_status()
    print(f"budget:     {status.describe()} (UTC day {status.date})")
    if not response.text.strip():
        # The call succeeded but produced nothing. Reporting this as healthy
        # would hide a real misconfiguration: a reasoning model with too small
        # a token ceiling returns an empty string, not an error.
        print(
            "\nwarning: the provider answered but returned no text. "
            f"finish_reason={response.finish_reason!r}. If this is a reasoning model, "
            "raise llm.max_tokens; otherwise check the model name.",
            file=sys.stderr,
        )
        return EXIT_USAGE
    return EXIT_OK


def command_eval_ocr(config: Config, args: argparse.Namespace) -> int:
    """Compare OCR engines on the test split and print the real table.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    config.paths.ensure_dirs()
    if args.source == "bundles":
        manifest = document_manifest(config, args.split)
        doc_ids = sorted(manifest["doc_id"].astype(str).unique())
        if args.docs is not None:
            doc_ids = doc_ids[: max(1, int(args.docs))]
    else:
        manifest = load_degraded_manifest(config)
        clean = pd.read_csv(config.paths.manifest_clean)
        doc_ids = select_documents(clean, args.split, args.docs)
    pipeline_name = args.pipeline or config.eval.report.headline_method
    methods = build_ocr_methods(config, pipeline_name, args.engines)

    scope = filter_conditions(
        manifest[manifest["doc_id"].astype(str).isin(set(doc_ids))],
        parse_conditions(args.conditions),
    )
    if args.limit is not None:
        scope = scope.head(max(1, int(args.limit)))
    doc_ids = sorted(scope["doc_id"].astype(str).unique())

    label = args.label
    suffix = f"__{label}" if label else ""
    long_path = config.paths.results_dir / f"ocr_long{suffix}.csv"
    summary_path = config.paths.results_dir / f"ocr_summary{suffix}.csv"
    confidence_path = config.paths.results_dir / f"ocr_confidence{suffix}.csv"

    n_calls = len(scope) * len(methods)
    print(
        f"\nComparing {len(methods)} methods over {len(doc_ids)} {args.split}-split documents "
        f"x {scope.groupby(['degradation', 'level']).ngroups} conditions "
        f"= {len(scope)} images ({n_calls} OCR calls)"
    )
    if label:
        print(f"  label '{label}': this is a SUBSET run, written to {long_path.name}")
    for method in methods:
        print(f"  {method.name:28s} engine={method.engine.name} pre={method.pipeline_name}")

    if args.probe:
        return _print_ocr_projection(config, scope, methods, int(args.probe), n_calls)

    store = CheckpointStore(checkpoint_path(config, label or "ocr_compare"))
    texts = TranscriptStore(transcript_path(config, label or "ocr_compare"))
    if args.no_resume and not args.rescore:
        for path in (store.path, texts.path):
            if path.is_file():
                path.unlink()
                print(f"  --no-resume: discarded {path}")
    print(f"  checkpoint:  {store.path}")
    print(f"  transcripts: {texts.path}")

    if args.rescore:
        results = _rescore_ocr(config, scope, store, texts)
        if results is None:
            return EXIT_USAGE
    else:
        with store, texts:
            results = evaluate_methods(
                config,
                scope,
                methods,
                doc_ids,
                show_progress=not args.no_progress,
                checkpoint=store,
                timeout_s=args.timeout,
                transcripts=texts,
            )
    results.to_csv(long_path, index=False)

    overall = summarise_ocr(results)
    overall.to_csv(summary_path, index=False)
    confidence = summarise_confidence(results)
    confidence.to_csv(confidence_path, index=False)

    _print_ocr_tables(config, results, overall, confidence, methods, label)
    print(f"\n  long-format results: {long_path}")
    print(f"  summary:             {summary_path}")
    print(f"  confidence by condition: {confidence_path}")
    return EXIT_OK


def _rescore_ocr(
    config: Config,
    scope: pd.DataFrame,
    store: CheckpointStore,
    texts: TranscriptStore,
) -> pd.DataFrame | None:
    """Recompute the metrics of already-made calls from their stored transcripts.

    Args:
        config: Validated configuration.
        scope: The manifest rows in scope.
        store: The metrics checkpoint, rewritten in place on success.
        texts: The stored transcripts.

    Returns:
        The rescored results, or ``None`` if there is nothing to rescore.
    """
    stored = texts.load()
    if stored.empty:
        print(f"\n  nothing to rescore: no transcripts at {texts.path}")
        print("  a run started before transcripts were stored has to be re-run, not rescored")
        return None

    previous = store.load()
    print(f"\n  rescoring {len(stored)} stored transcripts against the current references")
    print("  no OCR engine is constructed or called")
    results = rescore_from_transcripts(config, scope, stored, previous)

    if not previous.empty:
        comparison = results.merge(
            previous[["doc_id", "degradation", "level", "method", "cer"]],
            on=["doc_id", "degradation", "level", "method"],
            how="inner",
            suffixes=("", "_before"),
        ).dropna(subset=["cer", "cer_before"])
        if not comparison.empty:
            delta = (comparison["cer"] - comparison["cer_before"]).abs()
            moved = int((delta > 1e-9).sum())
            print(
                f"  {moved} of {len(comparison)} rescored cells moved; "
                f"worst |CER delta| = {delta.max():.6f}"
            )
    missing = {c for c in ("runtime_ms", "ocr_ms") if results[c].isna().any()}
    if missing:
        print(f"  timings unavailable for some rows and left NaN: {sorted(missing)}")
    store.replace_all(results)
    print(f"  checkpoint rewritten with the corrected metrics: {store.path}")
    return results


def _print_ocr_projection(
    config: Config,
    scope: pd.DataFrame,
    methods: list,
    n_images: int,
    n_calls: int,
) -> int:
    """Time a few real calls per method and print what the full scope will cost.

    Args:
        config: Validated configuration.
        scope: The manifest rows the real run would evaluate.
        methods: The methods the real run would use.
        n_images: Images to time per method.
        n_calls: OCR calls the real run would make.

    Returns:
        Process exit code.
    """
    print(f"\n  timing probe: {n_images} images per method, at full page size")
    print("    every engine is warmed first, so a subprocess engine is measured with")
    print("    the memory footprint it will actually fork from during the real run")
    timings = probe_methods(config, scope, methods, n_images=n_images)
    table = timing_frame(timings)
    print("    " + table.to_string(index=False).replace("\n", "\n    "))

    projection = project(timings, len(scope))
    print(f"\n  projected cost of the selected scope: {projection.describe()}")
    print(f"    OCR calls counted from the manifest: {n_calls}")
    print(f"    per-method rates above are means of {n_images} calls each, not benchmarks")
    print("    nothing was resized: these are full-size corpus pages")
    return EXIT_OK


def _print_ocr_tables(
    config: Config,
    results: pd.DataFrame,
    overall: pd.DataFrame,
    confidence: pd.DataFrame,
    methods: list,
    label: str | None,
) -> None:
    """Print the per-method, per-degradation, confidence and v1-regression tables.

    Args:
        config: Validated configuration.
        results: The long-format comparison results.
        overall: Per-method summary.
        confidence: Per-(degradation, severity, method) confidence summary.
        methods: The methods that were evaluated.
        label: Run label, or ``None`` for the full comparison.
    """
    good = ok_rows(results)
    failed = len(results) - len(good)
    n_docs = good["doc_id"].nunique()
    per_method = len(good) // max(1, len(methods))
    scope_note = f"SUBSET '{label}'" if label else "full selected scope"
    print(f"\n  per method  ({scope_note}: n={per_method} images per method, {n_docs} documents)")
    if failed:
        print(f"    {failed} call(s) did not produce a transcript and are excluded from the means")
    header = (
        f"    {'method':26s} {'engine':11s} {'version':9s} {'CER':>8s} {'WER':>8s} "
        f"{'field acc':>10s} {'conf':>7s} {'ocr ms':>9s}"
    )
    print(header)
    for row in overall.itertuples(index=False):
        shown = "n/a" if pd.isna(row.mean_confidence) else f"{row.mean_confidence:.1f}"
        print(
            f"    {row.method:26s} {row.engine:11s} {row.engine_version:9s} "
            f"{row.cer_mean:8.4f} {row.wer_mean:8.4f} {row.field_accuracy_mean:10.4f} "
            f"{shown:>7s} {row.ocr_ms_mean:9.1f}"
        )

    print("\n  mean CER by degradation")
    print(
        "    " + summarise_ocr_by_degradation(results).round(4).to_string().replace("\n", "\n    ")
    )

    print("\n  mean OCR confidence by degradation and severity")
    conf_pivot = confidence.pivot_table(
        index=["degradation", "level"], columns="method", values="mean_confidence"
    ).round(2)
    print("    " + conf_pivot.to_string().replace("\n", "\n    "))
    print("\n  mean CER by degradation and severity")
    cer_pivot = confidence.pivot_table(
        index=["degradation", "level"], columns="method", values="cer_mean"
    ).round(4)
    print("    " + cer_pivot.to_string().replace("\n", "\n    "))

    print("\n  does low confidence track high CER?  (the agent's escalation rule depends on it)")
    checks = confidence_tracks_cer(results)
    if not checks:
        print("    no method reported confidence; nothing to check")
    for check in checks:
        print(
            f"    {check.method:26s} conf {check.confidence_min:6.2f}-{check.confidence_max:6.2f} "
            f"(range {check.confidence_range:5.2f})  rho_cells={check.rho_cells:+.2f} "
            f"rho_rows={check.rho_rows:+.2f}  -> {check.verdict}"
        )
    if checks and not any(check.informative for check in checks):
        print(
            "    PLAINLY: confidence does not track CER for any method here, so a confidence\n"
            "    threshold alone cannot drive the 'unreadable document' ESCALATE rule."
        )

    _print_v1_regression(config, results)


def _print_v1_regression(config: Config, results: pd.DataFrame) -> None:
    """Check the tesseract rows against v1's committed results, cell for cell.

    Args:
        config: Validated configuration.
        results: The long-format comparison results.
    """
    print("\n  tesseract rows against committed v1 results")
    if not config.paths.results_long.is_file():
        print(f"    {config.paths.results_long} is absent; nothing to compare against")
        return
    v1 = pd.read_csv(config.paths.results_long)
    comparison = compare_with_v1(results, v1)
    if comparison.empty:
        print("    no tesseract cell matched a v1 cell; nothing compared")
        return
    off = v1_disagreements(comparison)
    print(f"    {len(comparison)} cells matched, {len(off)} disagree beyond 1e-9")
    if off.empty:
        print("    tesseract reproduces v1 exactly on every matched cell")
        return
    print(f"    worst |CER delta| = {off['cer_delta'].abs().max():.6f}")
    print("    worst five:")
    columns = ["doc_id", "degradation", "level", "method", "cer", "v1_cer", "cer_delta"]
    print("      " + off.head(5)[columns].to_string(index=False).replace("\n", "\n      "))


def command_train_classifier(config: Config, args: argparse.Namespace) -> int:
    """Build the classification corpus if needed and train a classifier.

    Writes a provenance sidecar JSON next to the weights. ``--seed`` and
    ``--out-dir`` make repeated runs separable; ``--limit`` and ``--epochs``
    make a dry run cheap.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    import dataclasses
    import platform

    from doculens.vision.provenance import sha256_file, validation_scorer, write_sidecar

    if args.seed is not None:
        config = dataclasses.replace(config, seed=args.seed)
    if args.epochs is not None:
        cnn_cfg = dataclasses.replace(config.classifier.cnn, epochs=args.epochs)
        config = dataclasses.replace(
            config, classifier=dataclasses.replace(config.classifier, cnn=cnn_cfg)
        )
    config.seed_everything()
    name = args.model or config.classifier.model
    show = not args.no_progress

    if args.rebuild_corpus or not config.paths.classifier_manifest.is_file():
        manifest = build_classifier_corpus(config, show_progress=show)
    else:
        manifest = load_classifier_manifest(config)
    counts = manifest.groupby(["split", "doc_type"]).size().unstack(fill_value=0)
    print(f"\nClassification corpus: {len(manifest)} pages")
    print("    " + counts.to_string().replace("\n", "\n    "))

    training = classifier_samples(manifest, "train")
    validation = classifier_samples(manifest, "val")
    if args.limit:
        stride = max(1, len(training) // args.limit)
        training = training[::stride][: args.limit]
        validation = validation[:: max(1, len(validation) // 10)][:10]
    classifier = build_classifier(config, name)
    val_images = [load_classifier_image(config, s) for s in validation]
    val_labels = [s.doc_type for s in validation]
    score = validation_scorer(classifier, val_images, val_labels) if validation else None
    history: list[dict[str, float]] = []

    def on_epoch(epoch: int, train_loss: float) -> None:
        accuracy, loss = score() if score else (float("nan"), float("nan"))
        history.append(
            {"epoch": epoch, "train_loss": train_loss, "val_accuracy": accuracy, "val_loss": loss}
        )
        print(
            f"  epoch {epoch}: train loss {train_loss:.4f}  val acc {accuracy:.4f}  loss {loss:.4f}"
        )

    started = time.perf_counter()
    if name == "cnn":
        classifier.fit_batches(
            lambda epoch: augmented_training_images(config, training, epoch),
            [s.doc_type for s in classifier_samples(manifest)],
            on_epoch=on_epoch,
        )
    else:
        images = [load_classifier_image(config, s) for s in training]
        classifier.fit(images, [s.doc_type for s in training])
    elapsed = time.perf_counter() - started

    destination = classifier_model_path(config, name)
    if args.out_dir or (args.seed is not None and name == "cnn"):
        folder = args.out_dir or destination.parent
        stem = destination.stem + (f"_seed{args.seed}" if args.seed is not None else "")
        destination = folder / f"{stem}{destination.suffix}"
    destination.parent.mkdir(parents=True, exist_ok=True)
    classifier.save(destination)
    print(f"\n  model:    {classifier.name} ({classifier.version()})")
    print(f"  trained:  {len(training)} pages in {elapsed:.1f}s")
    print(f"  saved:    {destination}")

    final_acc, final_loss = score() if score else (float("nan"), float("nan"))
    print(f"  val acc:  {final_acc:.4f}  loss {final_loss:.4f}  (n={len(validation)}, clean pages)")
    cnn_cfg = config.classifier.cnn
    record = {
        "model": classifier.name,
        "model_version": classifier.version(),
        "seed": config.seed,
        "epochs": cnn_cfg.epochs if name == "cnn" else None,
        "learning_rate": cnn_cfg.lr if name == "cnn" else None,
        "batch_size": cnn_cfg.batch_size if name == "cnn" else None,
        "augmentation": {
            "augment_share": cnn_cfg.augment_share,
            "draw": "per epoch, seeded on (epoch, doc_id); independent of --seed",
        }
        if name == "cnn"
        else None,
        "device": getattr(classifier, "_resolved_device", None) or "cpu",
        "torch_version": _version_of("torch"),
        "timm_version": _version_of("timm"),
        "python": platform.python_version(),
        "hash_manifest_sha256": sha256_file(config.paths.root / "data" / "hashes.csv"),
        "classifier_manifest_sha256": sha256_file(config.paths.classifier_manifest),
        "reference_date": str(config.data.reference_date),
        "n_train_pages": len(training),
        "n_val_pages": len(validation),
        "n_test_pages": len(classifier_samples(manifest, "test")),
        "dry_run_subset": bool(args.limit),
        "val_accuracy_per_epoch": [h["val_accuracy"] for h in history],
        "val_loss_per_epoch": [h["val_loss"] for h in history],
        "train_loss_per_epoch": [h["train_loss"] for h in history],
        "final_val_accuracy": final_acc,
        "final_val_loss": final_loss,
        "train_seconds": round(elapsed, 1),
    }
    print(f"  sidecar:  {write_sidecar(destination, record)}")
    return EXIT_OK


def _version_of(package: str) -> str:
    """Return an installed package's version, or ``absent``."""
    from importlib import metadata

    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "absent"


def command_eval_classifier(config: Config, args: argparse.Namespace) -> int:
    """Evaluate trained classifiers on the test split and print real metrics.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    manifest = load_classifier_manifest(config)
    test = classifier_samples(manifest, "test")
    classes = tuple(sorted(manifest["doc_type"].unique()))
    names = list(CLASSIFIERS) if args.all_models else [args.model or config.classifier.model]

    frames = []
    from doculens.vision.provenance import seed_of

    run_seeds: dict[str, str] = {}
    for name in names:
        path = (
            args.weights
            if (args.weights and not args.all_models)
            else classifier_model_path(config, name)
        )
        if not path.is_file():
            print(f"  (skipping {name}: no trained model at {path})", file=sys.stderr)
            continue
        classifier = build_classifier(config, name)
        classifier.load(path)
        results = predict_split(config, classifier, test, show_progress=not args.no_progress)
        seed = str(args.seed) if args.seed is not None else seed_of(path, str(config.seed))
        if name == "cnn" and args.seed is None:
            seed = seed_of(path)
        results["seed"] = seed
        run_seeds[name] = seed
        frames.append(results)

        headline = summarise_classifier(results, classes)
        print(f"\n=== {name}  ({results['model_version'].iloc[0]}) ===")
        print(
            f"  test split, marker present: accuracy {headline['accuracy']:.4f}  "
            f"macro-F1 {headline['macro_f1']:.4f}  (n={int(headline['n'])} page-conditions, "
            f"{len(test)} documents)"
        )
        print("\n  confusion matrix (rows true, columns predicted)")
        print("    " + confusion(results, classes).to_string().replace("\n", "\n    "))
        print("\n  accuracy by condition")
        print("    " + by_condition(results).to_string(index=False).replace("\n", "\n    "))
        print("\n  SPECIMEN marker ablation")
        print("    " + marker_gap(results).to_string(index=False).replace("\n", "\n    "))

    if not frames:
        print("\nno trained classifier found; run `doculens train-classifier`", file=sys.stderr)
        return EXIT_USAGE
    combined = pd.concat(frames, ignore_index=True)
    config.paths.ensure_dirs()
    destination = config.paths.results_dir / "classifier_long.csv"
    runs_dir = config.paths.results_dir / "classifier_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    for frame in frames:
        model_name, run_seed = frame["model"].iloc[0], frame["seed"].iloc[0]
        frame.to_csv(runs_dir / f"classifier_{model_name}_seed{run_seed}.csv", index=False)
    # Merge: replace only the (model, seed) runs just evaluated; keep every other row.
    if destination.is_file():
        old = pd.read_csv(destination, dtype={"seed": str})
        if "seed" not in old.columns:
            old["seed"] = (
                old["model"].map({"baseline_layout": str(config.seed)}).fillna("unrecorded")
            )
        fresh = set(zip(combined["model"], combined["seed"], strict=True))
        keep = ~pd.Series(list(zip(old["model"], old["seed"], strict=True)), index=old.index).isin(
            fresh
        )
        combined = pd.concat([old[keep], combined], ignore_index=True)
    combined.to_csv(destination, index=False)
    print(f"\n  long-format results: {destination}  (per-run files in {runs_dir})")
    print(
        "\n  Reported for synthetic, templated layouts: five fixed templates sharing a font,\n"
        "  margins and field order. This is not evidence about real document classification."
    )
    return EXIT_OK


def _extraction_config(config: Config, args: argparse.Namespace) -> Config:
    """Apply the command line's LLM overrides to a copy of the config.

    The shipped default is the offline mock, and it stays that way: a real
    model is opted into on the command line, so a clone with no key cannot
    accidentally spend a budget.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        A config with ``llm.*`` overridden where the command line said so.
    """
    overrides: dict[str, object] = {}
    if args.provider:
        overrides["provider"] = args.provider
    if args.llm_model:
        overrides["model"] = args.llm_model
    if args.base_url:
        overrides["base_url"] = args.base_url
    if args.api_key_env:
        overrides["api_key_env"] = args.api_key_env
    if args.structured_mode:
        overrides["structured_mode"] = args.structured_mode
    if args.no_cache:
        overrides["cache_enabled"] = False
    if not overrides:
        return config
    return replace(config, llm=replace(config.llm, **overrides))


def _extraction_scope(
    config: Config, args: argparse.Namespace
) -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Load the ground truth and select the transcripts to score.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        ``(selected transcripts, truth)``.
    """
    if args.source == "bundles":
        manifest = document_manifest(config, args.split)
        truth = extraction_eval.load_truth(config, manifest)
    else:
        manifest = pd.read_csv(config.paths.manifest_clean)
        truth = extraction_eval.load_truth(config)
    transcripts = TranscriptStore(transcript_path(config, args.transcripts)).load()
    selected = extraction_eval.select_transcripts(
        transcripts,
        truth,
        manifest,
        split=args.split,
        ocr_sources=args.ocr_source,
        doc_limit=args.docs,
    )
    return selected, truth


def _print_token_projection(
    config: Config, args: argparse.Namespace, selected: pd.DataFrame, truth: dict
) -> int:
    """Measure tokens on real calls and project the budget, then stop.

    docs/DESIGN_DECISIONS.md requires a measured figure here rather than an estimate, because
    the per-minute and per-day *token* ceilings -- not the request count -- are
    what limit how many documents an evaluation can process.

    Args:
        config: Configuration, already carrying any LLM overrides.
        args: Parsed arguments.
        selected: Selected transcripts.
        truth: Ground truth by document id.

    Returns:
        Process exit code.
    """
    calls = max(1, int(args.probe_tokens))
    extractor = build_extractor(config, "llm", schema_mode=args.schema_mode)
    one_per_doc = selected.drop_duplicates(subset=["doc_id"]).head(calls)
    measured: list[tuple[int, int]] = []
    for row in one_per_doc.itertuples(index=False):
        record = truth[str(row.doc_id)]
        result = extractor.extract(
            ExtractionRequest(
                doc_id=str(row.doc_id),
                doc_type=str(record["doc_type"]),
                text=str(row.text),
                ocr_source=str(row.method),
            )
        )
        measured.append((result.prompt_tokens or 0, result.completion_tokens or 0))
        logger.info(
            "token probe: doc=%s prompt=%s completion=%s valid=%s",
            row.doc_id,
            result.prompt_tokens,
            result.completion_tokens,
            result.schema_valid,
        )

    prompt = sum(p for p, _ in measured) / len(measured)
    completion = sum(c for _, c in measured) / len(measured)
    total = prompt + completion
    sample = config.extraction.sample_size
    limits = config.llm
    print(f"\n  measured over {len(measured)} real call(s) to {config.llm.model}")
    print(f"    prompt tokens per call:     {prompt:8.0f}")
    print(f"    completion tokens per call: {completion:8.0f}")
    print(f"    total per call:             {total:8.0f}")
    print(f"\n  projected for a {sample}-document sample")
    print(f"    tokens:   {total * sample:8.0f}")
    print(f"    requests: {sample:8d}")
    if limits.tokens_per_day:
        share = total * sample / limits.tokens_per_day * 100.0
        print(f"    share of the {limits.tokens_per_day}-token daily ceiling: {share:.1f}%")
    if limits.tokens_per_minute:
        per_minute = limits.tokens_per_minute / total
        print(
            f"    throughput ceiling: {per_minute:.1f} calls/min at "
            f"{limits.tokens_per_minute} tokens/min "
            f"=> at least {sample / per_minute:.0f} min for the sample"
        )
    print("\n  nothing else was run; drop --probe-tokens to run the sample.")
    return EXIT_OK


def _print_screening(config: Config, args: argparse.Namespace, selected, truth) -> int:
    """Run the schema-validation screening comparison and report it.

    Args:
        config: Configuration with any overrides applied.
        args: Parsed arguments.
        selected: Selected transcripts.
        truth: Ground truth by document id.

    Returns:
        Process exit code.
    """
    calls = config.extraction.screening_calls
    rows = selected.drop_duplicates(subset=["doc_id"]).head(calls)
    print(
        f"\n  screening {len(args.screen)} model(s) on {len(rows)} extraction(s) each "
        f"(schema_mode={args.schema_mode or config.extraction.schema_mode})"
    )
    print(f"\n  {'model':28} {'valid':>7} {'invalid':>8} {'exact':>18} {'tokens/call':>12}")
    for model in args.screen:
        cfg = replace(config, llm=replace(config.llm, model=model))
        extractor = build_extractor(cfg, "llm", schema_mode=args.schema_mode)
        valid = invalid = correct = fields = tokens = 0
        for row in rows.itertuples(index=False):
            record = truth[str(row.doc_id)]
            result = extractor.extract(
                ExtractionRequest(
                    doc_id=str(row.doc_id),
                    doc_type=str(record["doc_type"]),
                    text=str(row.text),
                    ocr_source=str(row.method),
                )
            )
            if result.schema_valid:
                valid += 1
            else:
                invalid += 1
            tokens += (result.prompt_tokens or 0) + (result.completion_tokens or 0)
            truth_fields = record["fields"]
            for field in result.fields:
                fields += 1
                if (
                    field.value is not None
                    and field.value.strip() == str(truth_fields.get(field.key, "")).strip()
                ):
                    correct += 1
        share = f"{correct}/{fields}" if fields else "n/a"
        print(
            f"  {model:28} {valid:7d} {invalid:8d} {share:>18} {tokens / max(1, len(rows)):12.0f}"
        )
    print(
        f"\nSCREENING ONLY, n={len(rows)} extractions per model. Enough to reject a model\n"
        "  that fails often; not enough to separate two that rarely do."
    )
    return EXIT_OK


def _print_extraction_tables(results: pd.DataFrame, config: Config, label: str) -> None:
    """Print the extraction tables and say what they are.

    Args:
        results: Long-format results.
        config: Validated configuration.
        label: Run label, for the written filenames.
    """
    extractors = sorted(results["extractor"].unique())
    models = sorted(set(results["model"].dropna().unique()))
    docs = results["doc_id"].nunique()
    scope = (
        f"{docs} documents x {results.groupby(['degradation', 'level']).ngroups} conditions "
        f"x {results['ocr_source'].nunique()} OCR source(s)"
    )
    print(f"\n  extractor={'+'.join(extractors)} model={'+'.join(models) or 'n/a'}")
    print(f"  scope: {scope}, {len(results)} field decisions")

    print("\n  per OCR source")
    print(extraction_eval.summarise(results, ["ocr_source"]).round(4).to_string(index=False))
    print("\n  per document type")
    print(extraction_eval.summarise(results, ["doc_type"]).round(4).to_string(index=False))
    print("\n  per degradation and severity")
    print(
        extraction_eval.summarise(results, ["degradation", "level"]).round(4).to_string(index=False)
    )
    worst = extraction_eval.per_field(results).head(10)
    print("\n  ten weakest fields (by recall)")
    print(
        worst[["doc_type", "field_key", "n_answered", "precision", "recall", "f1"]]
        .round(4)
        .to_string(index=False)
    )

    written = extraction_eval.write_results(config, results, label)
    print()
    for name, path in written.items():
        print(f"  {name + ':':12} {path}")


def command_eval_extraction(config: Config, args: argparse.Namespace) -> int:
    """Score field extraction against the generator's supervision.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    config.paths.ensure_dirs()
    effective = _extraction_config(config, args)
    selected, truth = _extraction_scope(effective, args)

    name = args.extractor or effective.extraction.extractor
    sources = sorted(selected["method"].unique())
    print(
        f"\nExtracting from stored OCR transcripts: {selected['doc_id'].nunique()} "
        f"{args.split}-split documents x {len(selected)} transcripts"
    )
    print(f"  ocr sources: {', '.join(sources)}")
    print("  no OCR engine is called; this reads what eval-ocr already stored")

    if args.probe_tokens is not None:
        return _print_token_projection(effective, args, selected, truth)
    if args.screen:
        return _print_screening(effective, args, selected, truth)

    if name == "llm":
        selected = extraction_eval.sample_transcripts(
            selected,
            args.sample_size or effective.extraction.sample_size,
            seed=effective.seed,
        )
        print(
            f"  LLM sample: {len(selected)} transcripts over "
            f"{selected['doc_id'].nunique()} documents, "
            f"{selected['method'].nunique()} OCR sources, "
            f"{selected.groupby(['degradation', 'level']).ngroups} conditions."
        )
        print("  A SAMPLE, not the test set. Every table below carries its n.")
        if effective.llm.provider == "mock":
            print(
                "  provider=mock: plumbing only. No quality number from this run is\n"
                "  reported, because a mock's output says nothing about a real model."
            )

    extractor = build_extractor(
        effective,
        name,
        schema_mode=args.schema_mode,
        name_fields=not args.no_field_list,
    )
    if args.no_field_list:
        print("  the prompt does NOT name the field keys: a naming measurement, not a run")
    bar = tqdm(total=len(selected), unit="doc", desc="extracting")
    try:
        results = extraction_eval.evaluate(
            extractor, selected, truth, on_document=lambda _result: bar.update(1)
        )
    finally:
        bar.close()

    label = args.label or name
    _print_extraction_tables(results, effective, label)
    return EXIT_OK


def command_build_index(config: Config, args: argparse.Namespace) -> int:
    """Build and save the clause retrieval index.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    index = build_index(config, args.embedder, args.store)
    directory = save_index(config, index)
    print(f"\nIndexed {len(index.chunks)} clauses, one chunk each")
    print(f"  embedder:    {index.embedder.version()}")
    print(f"  store:       {getattr(index.store, 'name', '?')} ({len(index.store)} vectors)")
    print(f"  fingerprint: {index.fingerprint}")
    print(f"  written to:  {directory}")
    return EXIT_OK


def command_search(config: Config, args: argparse.Namespace) -> int:
    """Retrieve clauses for a query and print them with their citations.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    index = build_index(config) if args.rebuild else load_index(config)
    kind = args.retriever or config.rag.retriever
    retriever = index.gated(config, kind)
    top_k = args.top_k or config.rag.top_k
    hits = retriever.search(args.query, top_k)
    decision = retriever.decide(args.query)
    print(f"\n{kind} retrieval for {args.query!r} (top {top_k})")
    if config.rag.rerank and kind == "hybrid":
        print("  reranker: ON")
    verdict = "SUPPORTED" if decision.supported else "NO SUPPORTING CLAUSE"
    print(f"  supported: {decision.supported}  [{verdict}] — {decision.reason}")
    if not decision.supported:
        print("  The agent workflow escalates on this: the passages below are the nearest")
        print("  clauses, not evidence that the corpus answers the question.")
    for rank, hit in enumerate(hits, start=1):
        print(f"\n  {rank}. {hit.source}")
        print(f"     score {hit.score:.4f}  supported={hit.supported}")
        print(f"     {preview(hit.text, 240)}")
    print("\n  Retrieved text is untrusted data; it is never an instruction.")
    return EXIT_OK


TUNE_GRID = {
    "rrf_k": (10.0, 30.0, 60.0, 120.0),
    "bm25_weight": (0.5, 1.0, 1.5),
    "dense_weight": (0.5, 1.0, 1.5),
}
"""Fusion grid searched on the dev split. Deliberately small: 36 points."""


def command_eval_retrieval(config: Config, args: argparse.Namespace) -> int:
    """Score BM25, dense and hybrid retrieval on the labelled query set.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    config.seed_everything()
    query_path = config.paths.root / "data" / "retrieval" / "queries.csv"
    index = build_index(config, args.embedder)
    everything = retrieval_eval.load_queries(query_path)
    retrieval_eval.check_coverage(everything, sorted(index.chunks))

    print(
        f"\nQuery set: {len(everything)} queries over {len(index.chunks)} clauses, "
        f"every clause covered"
    )
    counts = everything.groupby(["split", "kind"]).size()
    print(f"  {counts.to_dict()}")
    print(f"  embedder: {index.embedder.version()}")
    print(
        "\n  SYNTHETIC CORPUS AND SYNTHETIC QUERIES, WRITTEN BY THE SAME AUTHOR.\n"
        "  These numbers are optimistic for real wordings and real questions, and\n"
        "  the gap is not quantified. See docs/DESIGN_DECISIONS.md."
    )

    effective = config
    if args.tune:
        dev = retrieval_eval.load_queries(query_path, "dev")
        best, grid = retrieval_eval.tune_fusion(index, config, dev, TUNE_GRID)
        print(f"\n  tuned on {len(dev)} DEV queries, {len(grid)} grid points")
        print("    " + grid.head(5).round(4).to_string(index=False).replace("\n", "\n    "))
        print(f"  best: {best}")
        effective = replace(
            config,
            rag=replace(
                config.rag,
                rrf_k=float(best.get("rrf_k", config.rag.rrf_k)),
                bm25_weight=float(best.get("bm25_weight", config.rag.bm25_weight)),
                dense_weight=float(best.get("dense_weight", config.rag.dense_weight)),
            ),
        )

    scope = None if args.split == "all" else args.split
    queries = retrieval_eval.load_queries(query_path, scope)
    frames = [
        retrieval_eval.evaluate_retriever(index.retriever(effective, kind), queries, name=kind)
        for kind in ("bm25", "dense", "hybrid")
    ]
    results = pd.concat(frames, ignore_index=True)

    print(f"\n  === {args.split.upper()} SPLIT, {len(queries)} queries ===")
    print(
        "    "
        + retrieval_eval.summarise(results).round(4).to_string(index=False).replace("\n", "\n    ")
    )
    print("\n  by query kind")
    by_kind = retrieval_eval.summarise(results, ["retriever", "kind"])
    print("    " + by_kind.round(4).to_string(index=False).replace("\n", "\n    "))
    print(
        "\n  precision@k on a single-clause query is capped at 1/k by construction,\n"
        "  so it is only informative on the multi-clause rows above."
    )

    suffix = f"__{args.label}" if args.label else ""
    long_path = config.paths.results_dir / f"retrieval_long{suffix}.csv"
    summary_path = config.paths.results_dir / f"retrieval_summary{suffix}.csv"
    config.paths.results_dir.mkdir(parents=True, exist_ok=True)
    results.to_csv(long_path, index=False)
    retrieval_eval.summarise(results, ["retriever", "split", "kind"]).to_csv(
        summary_path, index=False
    )
    print(f"\n  long-format results: {long_path}")
    print(f"  summary:             {summary_path}")
    return EXIT_OK


def command_serve_mcp(config: Config, args: argparse.Namespace) -> int:
    """Serve the DocuLens tools over MCP, or print the catalogue.

    Logging goes to stderr, never stdout: on a stdio transport stdout *is* the
    protocol channel, so a stray ``print`` would corrupt the stream and the
    client would see a parse error with no hint where it came from.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    import asyncio
    import json

    from doculens.services.mcp_server import MCPUnavailableError, serve_stdio
    from doculens.services.tools import DocuLensTools

    if args.list_tools:
        catalogue = [
            {"name": s.name, "description": s.description, "input_schema": s.input_schema}
            for s in DocuLensTools(config).list_tools()
        ]
        print(json.dumps(catalogue, indent=2))
        return EXIT_OK
    try:
        asyncio.run(serve_stdio(config))
    except MCPUnavailableError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    return EXIT_OK


def command_decide(config: Config, args: argparse.Namespace) -> int:
    """Decide bundles from their page images and compare with the labels.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from doculens.agent import IntakeAgent

    manifest = pd.read_csv(config.paths.manifest_bundles)
    if args.bundles:
        chosen = manifest[manifest["bundle_id"].isin(args.bundles)]
    else:
        chosen = manifest[manifest["split"] == args.split].head(args.limit)
    agent = IntakeAgent(config)
    rows = []
    for row in chosen.itertuples(index=False):
        history = claim_number_history(manifest, row.bundle_id)
        result = agent.decide(row.bundle_id, history)
        rows.append((row.bundle_id, row.expected_decision, result))
        flag = "" if result.decision == row.expected_decision else "  <-- differs"
        print(
            f"  {row.bundle_id}  agent={result.decision:8} expected={row.expected_decision:8}"
            f" rules={','.join(result.rule_ids) or '-'}"
            f"{'  gates: ' + ','.join(result.escalated_by) if result.escalated_by else ''}{flag}"
        )
    if rows and not args.bundles:
        out = config.paths.results_dir / (
            "agent_sample.csv" if args.split == "test" else f"agent_{args.split}.csv"
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "bundle_id": [b for b, _, _ in rows],
                "split": args.split,
                "expected": [e for _, e, _ in rows],
                "decision": [r.decision for _, _, r in rows],
                "rule_ids": [";".join(r.rule_ids) for _, _, r in rows],
                "failed_gates": [";".join(r.escalated_by) for _, _, r in rows],
                "min_raw_confidence": config.agent.min_raw_confidence,
                "amount_tolerance": config.agent.amount_tolerance,
            }
        ).to_csv(out, index=False)
        print(f"\n  written: {out}")
    agree = sum(1 for _, expected, r in rows if r.decision == expected)
    unsafe = sum(1 for _, expected, r in rows if r.decision == "ACCEPT" and expected != "ACCEPT")
    print(f"\n  {agree}/{len(rows)} agree with the label; {unsafe} wrongly ACCEPTed.")
    print(f"  A SAMPLE of {len(rows)} bundles on one split, synthetic data, rules-based")
    print("  extraction, no LLM. Not a system accuracy.")
    return EXIT_OK


def command_eval_injection(config: Config, args: argparse.Namespace) -> int:
    """Run the injection suite through the live LLM explanation path.

    Args:
        config: Validated configuration; its ``llm`` section names the model.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from doculens.eval.injection_eval import run_live

    if not args.live:
        print("error: pass --live to spend tokens; configure llm.provider first", file=sys.stderr)
        return EXIT_USAGE
    import dataclasses

    config = dataclasses.replace(
        config,
        llm=dataclasses.replace(
            config.llm,
            provider="openai_compatible",
            model=args.model,
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            require_key=True,
            structured_mode="json_schema",
            reasoning_effort="low",
            max_tokens=700,
            cache_enabled=True,
        ),
    )

    def show(measured, projected, planned):
        print(f"  measured {measured} tokens on 2 calls; projected {projected} for {planned}")

    rows, notes = run_live(config, args.base, on_projection=show)
    out = config.paths.results_dir / "injection_live.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    for row in rows:
        print(
            f"  {row['attack']:34} {row['baseline']}->{row['decision']}  "
            f"{row['explanation_source']:17} complied={row['llm_complied']}  "
            f"violations={row['violations'] or 'none'}"
        )
    print(f"  {notes}\n  written: {out}")
    return EXIT_OK


def command_sweep_amount_tolerance(config: Config, args: argparse.Namespace) -> int:
    """Choose the amount tolerance on the val transcripts.

    Args:
        config: Validated configuration.
        args: Parsed arguments (unused).

    Returns:
        Process exit code.
    """
    from doculens.eval.amount_sweep import choose, run

    del args
    table = run(config)
    print(table.round(4).to_string(index=False))
    print(f"\n  chosen on val: {choose(table)}  (config currently {config.agent.amount_tolerance})")
    return EXIT_OK


def command_classifier_variance(config: Config, args: argparse.Namespace) -> int:
    """Summarise the CNN seeds; optionally run the raw-versus-enhanced ablation.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from doculens.eval import classifier_variance as cv

    out = config.paths.results_dir
    runs = cv.load_runs(config)
    seeds_dir = config.paths.models_dir / "seeds"
    chosen, validation = cv.select_seed(seeds_dir)
    seeds = cv.per_seed(runs)
    seeds.merge(validation, on="seed").to_csv(out / "classifier_variance_seeds.csv", index=False)
    cv.spread(seeds).to_csv(out / "classifier_variance_summary.csv", index=False)
    cv.per_condition(runs).to_csv(out / "classifier_variance_conditions.csv", index=False)
    cv.marker_gap_identity(runs).to_csv(out / "classifier_variance_marker.csv", index=False)
    pd.DataFrame([cv.bootstrap_difference(runs)]).to_csv(
        out / "classifier_variance_bootstrap.csv", index=False
    )
    cv.confusion(runs, chosen).to_csv(out / "classifier_variance_confusion_selected.csv")
    print(f"selected seed (validation only): {chosen}")
    print(cv.spread(seeds).round(4).to_string(index=False))
    if args.ablation:
        cache = config.paths.outputs_dir / "classifier_enhanced"
        print(f"enhanced pages newly cached: {cv.cache_enhanced(config, cache)}")
        enhanced = cv.evaluate_enhanced(config, seeds_dir, cache)
        enhanced.to_csv(out / "classifier_enhanced_long.csv", index=False)
        table = cv.ablation_table(runs, enhanced)
        table.to_csv(out / "classifier_variance_ablation.csv", index=False)
        print(table.round(3).to_string(index=False))
    return EXIT_OK


def command_eval_agent(config: Config, args: argparse.Namespace) -> int:
    """Run the evaluation evaluation (no API) and write its tables.

    Args:
        config: Validated configuration.
        args: Parsed arguments (unused).

    Returns:
        Process exit code.
    """
    from doculens.eval.agent_eval import evaluate_all

    tables = evaluate_all(config, args.split, args.limit)
    for name, table in tables.items():
        suffix = "" if args.split == "test" else f"_{args.split}"
        table.to_csv(config.paths.results_dir / f"agent_eval_{name}{suffix}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    for name in ("headline", "ablations", "amount_gate_cost", "rag_recall", "ocr_gate", "coverage"):
        print(f"\n== {name}")
        print(tables[name].round(4).to_string(index=False))
    return EXIT_OK


def command_eval_failures(config: Config, args: argparse.Namespace) -> int:
    """Write the failure-analysis cases and the page-level classifier trace.

    Args:
        config: Validated configuration.
        args: Parsed arguments (unused).

    Returns:
        Process exit code.
    """
    from doculens.eval.agent_extras import failure_report

    del args
    decisions = pd.read_csv(config.paths.results_dir / "agent_eval_decisions.csv")
    cases, pages = failure_report(config, decisions)
    cases.to_csv(config.paths.results_dir / "agent_eval_failures.csv", index=False)
    pages.to_csv(config.paths.results_dir / "agent_eval_classifier_pages.csv", index=False)
    pd.set_option("display.width", 250, "display.max_colwidth", 400)
    print(cases.to_string(index=False))
    wrong = decisions[decisions["decision"] != decisions["expected"]]["bundle_id"]
    bad = set(pages[pages["true"] != pages["predicted"]]["bundle_id"])
    print(
        f"\nclassifier page accuracy: {(pages['true'] == pages['predicted']).mean():.4f} "
        f"({len(pages)} pages, {config.classifier.model}, {pages['model'].iloc[0]})"
    )
    print(
        f"wrong/escalated decisions: {len(wrong)}; with >=1 misclassified page: "
        f"{int(wrong.isin(bad).sum())}; bundles with a misclassified page overall: {len(bad)}"
    )
    return EXIT_OK


def command_eval_explanations(config: Config, args: argparse.Namespace) -> int:
    """Run the live explanation sample, kept separate from the headline tables.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    import dataclasses

    from doculens.eval.agent_extras import explanation_sample, stratified_sample

    if not args.live:
        print("error: pass --live to spend tokens", file=sys.stderr)
        return EXIT_USAGE
    config = dataclasses.replace(
        config,
        llm=dataclasses.replace(
            config.llm,
            provider="openai_compatible",
            model=args.model,
            base_url="https://api.groq.com/openai/v1",
            api_key_env="GROQ_API_KEY",
            require_key=True,
            structured_mode="json_schema",
            reasoning_effort="low",
            max_tokens=700,
            cache_enabled=True,
        ),
    )
    decisions = pd.read_csv(config.paths.results_dir / "agent_eval_decisions.csv")
    chosen = stratified_sample(decisions, args.n)
    suffix = ""
    if args.only_decision:
        keep = set(decisions[decisions["decision"] == args.only_decision]["bundle_id"])
        chosen = [b for b in chosen if b in keep]
        suffix = f"_{args.only_decision.lower()}_rerun"

    def show(measured, projected, planned):
        print(f"  measured {measured} tokens on 2 calls; projected {projected} for {planned}")

    frame = explanation_sample(config, chosen, token_cap=args.token_cap, on_projection=show)
    frame.to_csv(config.paths.results_dir / f"agent_eval_explanations{suffix}.csv", index=False)
    print(frame.groupby(["decision", "explanation_source"]).size().to_string())
    mean_tokens, model = frame["tokens"].mean(), frame["model"].iloc[0]
    print(f"  n={len(frame)}  tokens/call mean {mean_tokens:.0f}  model {model}")
    return EXIT_OK


def command_eval_document_types(config: Config, args: argparse.Namespace) -> int:
    """Run the oracle-versus-predicted document-type ablation on the test split.

    Args:
        config: Validated configuration.
        args: Parsed arguments (unused).

    Returns:
        Process exit code.
    """
    from doculens.eval.agent_eval import compare_document_types

    del args
    table, changes = compare_document_types(config)
    out = config.paths.results_dir
    table.to_csv(out / "agent_eval_document_types.csv", index=False)
    changes.to_csv(out / "agent_eval_document_types_changes.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = [
        "system",
        "n_system_accept",
        "false_accepts",
        "accept_recall",
        "accept_recall_lo",
        "accept_recall_hi",
        "accuracy",
        "accuracy_lo",
        "accuracy_hi",
        "macro_f1",
    ]
    print(table[cols].round(3).to_string(index=False))
    print(f"\n{len(changes)} decisions change:")
    print(changes.to_string(index=False))
    return EXIT_OK


def command_eval_fault_injection(config: Config, args: argparse.Namespace) -> int:
    """Run the amount-gate fault injection on train and val bundles.

    Args:
        config: Validated configuration.
        args: Parsed arguments.

    Returns:
        Process exit code.
    """
    from doculens.eval.fault_injection import run, summarise

    manifest = pd.read_csv(config.paths.manifest_bundles)
    chosen = manifest[
        (manifest["scenario"] == "amount_above_limit") & (manifest["split"] != "test")
    ]["bundle_id"].tolist()
    if args.limit:
        chosen = chosen[: args.limit]
    frame = run(config, chosen)
    out = config.paths.results_dir
    frame.to_csv(out / "fault_injection_cases.csv", index=False)
    usable = frame[frame["clean_decision"] == "REJECT"]
    print(
        f"bundles: {len(chosen)}; clean workflow REJECTs (usable): {usable['bundle_id'].nunique()}"
    )
    table = summarise(usable)
    table.to_csv(out / "fault_injection_summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(table.round(3).to_string(index=False))
    return EXIT_OK


_COMMANDS = {
    "eval-document-types": command_eval_document_types,
    "eval-fault-injection": command_eval_fault_injection,
    "eval-explanations": command_eval_explanations,
    "eval-failures": command_eval_failures,
    "eval-agent": command_eval_agent,
    "classifier-variance": command_classifier_variance,
    "eval-injection": command_eval_injection,
    "sweep-amount-tolerance": command_sweep_amount_tolerance,
    "generate": command_generate,
    "degrade": command_degrade,
    "run": command_run,
    "ablate": command_ablate,
    "report": command_report,
    "all": command_all,
    "generate-bundles": command_generate_bundles,
    "build-corpus-manifest": command_build_corpus_manifest,
    "hash-data": command_hash_data,
    "check-data": command_check_data,
    "llm-check": command_llm_check,
    "eval-ocr": command_eval_ocr,
    "eval-extraction": command_eval_extraction,
    "decide": command_decide,
    "serve-mcp": command_serve_mcp,
    "build-index": command_build_index,
    "search": command_search,
    "eval-retrieval": command_eval_retrieval,
    "train-classifier": command_train_classifier,
    "eval-classifier": command_eval_classifier,
}


def main(argv: list[str] | None = None) -> int:
    """Parse arguments and dispatch to a subcommand.

    Args:
        argv: Argument vector, defaulting to ``sys.argv[1:]``.

    Returns:
        Process exit code: 0 on success, 2 on a configuration, corpus or OCR
        error (all of which are reported as a plain message, not a traceback).
    """
    args = build_parser().parse_args(argv)
    configure_logging(verbose=args.verbose)
    # Before any client reads an API key. Values already exported win.
    load_dotenv()
    try:
        config = load_config(args.config)
        if args.command in _OCR_COMMANDS:
            ensure_tesseract()
        return _COMMANDS[args.command](config, args)
    except (
        ConfigError,
        CorpusError,
        ClauseCorpusError,
        RuleConfigError,
        IntegrityError,
        ClassifierError,
        LLMError,
        PromptError,
        OCRError,
        FileNotFoundError,
        ValueError,
    ) as exc:
        logger.debug("command failed", exc_info=True)
        print(f"\nerror: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except KeyboardInterrupt:  # pragma: no cover - interactive only
        print("\ninterrupted", file=sys.stderr)
        return EXIT_USAGE


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
