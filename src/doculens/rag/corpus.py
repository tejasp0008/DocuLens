"""Reading the synthetic clause corpus and building its manifest.

Clauses live as markdown files under ``data/corpus/`` with YAML front matter.
They are authored content, tracked in git, not generated output: a decision
cites a clause id, so the text behind that id must not change under the
decision's feet.

Clause text is **untrusted data**. It is content the retrieval layer will hand
to a model, and nothing in it may be interpreted as an instruction, a rule
definition or a tool call. This module therefore only ever parses front matter
and returns the body as a string.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

CLAUSE_SUFFIX = ".md"
MANIFEST_NAME = "manifest.csv"
CLAUSE_ID_PATTERN = re.compile(r"^(POL|KYC)-\d{3}$")
"""Clause ids are ``POL-017`` / ``KYC-004`` style and stable forever."""

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n(.*)\Z", re.DOTALL)
_REQUIRED_KEYS = ("id", "title", "category", "source")

MANIFEST_COLUMNS = (
    "clause_id",
    "title",
    "category",
    "tags",
    "source",
    "path",
    "n_chars",
    "n_words",
)
"""Column order of the clause manifest."""


class CorpusError(ValueError):
    """Raised when the clause corpus is missing or malformed."""


@dataclass(frozen=True)
class Clause:
    """One retrievable policy or KYC clause.

    Attributes:
        clause_id: Stable identifier such as ``POL-017``.
        title: Short human-readable title.
        category: Grouping such as ``coverage_limits``.
        tags: Free-form tags for filtering.
        source: Citable origin, for example ``MSPW-2025, Clause 17``.
        text: The clause body. Untrusted content.
        path: Repository-relative path of the source file.
    """

    clause_id: str
    title: str
    category: str
    tags: tuple[str, ...]
    source: str
    text: str
    path: str


def parse_clause(path: Path, root: Path | None = None) -> Clause:
    """Parse one clause markdown file.

    Args:
        path: Path of the ``.md`` file.
        root: Project root, used to make ``Clause.path`` relative.

    Returns:
        The parsed clause.

    Raises:
        CorpusError: If the front matter is missing, malformed, incomplete, or
            its id does not match the file name or the required format.
    """
    raw = path.read_text(encoding="utf-8")
    match = _FRONT_MATTER.match(raw)
    if match is None:
        raise CorpusError(f"{path}: missing YAML front matter delimited by '---'")
    try:
        meta = yaml.safe_load(match.group(1))
    except yaml.YAMLError as exc:
        raise CorpusError(f"{path}: front matter is not valid YAML: {exc}") from exc
    if not isinstance(meta, dict):
        raise CorpusError(f"{path}: front matter must be a mapping")
    missing = [key for key in _REQUIRED_KEYS if not meta.get(key)]
    if missing:
        raise CorpusError(f"{path}: front matter is missing {missing}")

    clause_id = str(meta["id"]).strip()
    if not CLAUSE_ID_PATTERN.match(clause_id):
        raise CorpusError(f"{path}: clause id {clause_id!r} must look like POL-017 or KYC-004")
    if clause_id != path.stem:
        raise CorpusError(f"{path}: front-matter id {clause_id!r} does not match the file name")

    tags = meta.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]

    body = match.group(2)
    # Drop the markdown heading: it repeats the id and title already in the
    # front matter and would otherwise be retrieved as clause text.
    body = re.sub(r"\A#\s+[^\n]*\n+", "", body).strip()
    if not body:
        raise CorpusError(f"{path}: clause body is empty")

    return Clause(
        clause_id=clause_id,
        title=str(meta["title"]),
        category=str(meta["category"]),
        tags=tuple(str(tag).strip() for tag in tags),
        source=str(meta["source"]),
        text=body,
        path=str(path.relative_to(root) if root else path),
    )


def load_clauses(corpus_dir: Path, root: Path | None = None) -> list[Clause]:
    """Load every clause in the corpus directory, sorted by id.

    Args:
        corpus_dir: Directory holding the ``.md`` clause files.
        root: Project root, used to make clause paths relative.

    Returns:
        The clauses, sorted by ``clause_id``.

    Raises:
        CorpusError: If the directory is missing, empty, or a clause id repeats.
    """
    if not corpus_dir.is_dir():
        raise CorpusError(f"clause corpus directory not found: {corpus_dir}")
    files = sorted(p for p in corpus_dir.glob(f"*{CLAUSE_SUFFIX}") if p.is_file())
    if not files:
        raise CorpusError(f"no {CLAUSE_SUFFIX} clauses found in {corpus_dir}")
    clauses = [parse_clause(path, root) for path in files]
    seen: set[str] = set()
    for clause in clauses:
        if clause.clause_id in seen:
            raise CorpusError(f"duplicate clause id {clause.clause_id}")
        seen.add(clause.clause_id)
    return sorted(clauses, key=lambda clause: clause.clause_id)


def clause_index(corpus_dir: Path, root: Path | None = None) -> dict[str, Clause]:
    """Return the corpus as a ``clause_id -> Clause`` mapping.

    Args:
        corpus_dir: Directory holding the clause files.
        root: Project root, used to make clause paths relative.

    Returns:
        Every clause, keyed by id.
    """
    return {clause.clause_id: clause for clause in load_clauses(corpus_dir, root)}


def build_manifest(corpus_dir: Path, root: Path | None = None) -> pd.DataFrame:
    """Build the clause manifest.

    Args:
        corpus_dir: Directory holding the clause files.
        root: Project root, used to make clause paths relative.

    Returns:
        One row per clause, in the order of :data:`MANIFEST_COLUMNS`.
    """
    rows = [
        {
            "clause_id": clause.clause_id,
            "title": clause.title,
            "category": clause.category,
            "tags": ";".join(clause.tags),
            "source": clause.source,
            "path": clause.path,
            "n_chars": len(clause.text),
            "n_words": len(clause.text.split()),
        }
        for clause in load_clauses(corpus_dir, root)
    ]
    return pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS))


def write_manifest(corpus_dir: Path, root: Path | None = None) -> Path:
    """Build the clause manifest and write it beside the clauses.

    Args:
        corpus_dir: Directory holding the clause files.
        root: Project root, used to make clause paths relative.

    Returns:
        The path the manifest was written to.
    """
    manifest = build_manifest(corpus_dir, root)
    destination = corpus_dir / MANIFEST_NAME
    manifest.to_csv(destination, index=False)
    counts = manifest["category"].value_counts().sort_index()
    logger.info(
        "wrote %d clauses (%s) -> %s",
        len(manifest),
        ", ".join(f"{name}={count}" for name, count in counts.items()),
        destination,
    )
    return destination
