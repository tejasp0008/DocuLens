"""Loading versioned prompt templates from ``prompts/``.

A prompt is an input to a result. A number reported from a run is reproducible
only if the prompt that produced it can be recovered, so templates are files
with explicit versions rather than string literals at call sites, and the
version is named by the caller so the dependency shows up in a diff.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

logger = logging.getLogger(__name__)

PROMPT_DIRNAME = "prompts"


class PromptError(ValueError):
    """Raised when a prompt template is missing or cannot be filled."""


def prompts_dir(root: Path | None = None) -> Path:
    """Return the directory holding prompt templates.

    Args:
        root: Repository root. Inferred from this file when omitted.

    Returns:
        The templates directory.
    """
    base = root if root is not None else Path(__file__).resolve().parents[3]
    return base / PROMPT_DIRNAME


@lru_cache(maxsize=64)
def _read(path: str) -> str:
    """Read and cache a template file.

    Args:
        path: Absolute path as a string, so the cache key is hashable.

    Returns:
        The file contents, stripped of trailing whitespace.
    """
    return Path(path).read_text(encoding="utf-8").rstrip()


def load_prompt(name: str, version: int, root: Path | None = None) -> str:
    """Load one versioned prompt template.

    Args:
        name: Template name, for example ``extract_fields``.
        version: Template version.
        root: Repository root, for tests.

    Returns:
        The template text.

    Raises:
        PromptError: If no such template exists.
    """
    path = prompts_dir(root) / f"{name}.v{version}.md"
    if not path.is_file():
        available = sorted(p.name for p in prompts_dir(root).glob("*.md"))
        raise PromptError(f"no prompt template at {path.name}; available: {available}")
    return _read(str(path))


def render_prompt(name: str, version: int, root: Path | None = None, **values: object) -> str:
    """Load a template and substitute its placeholders.

    Untrusted text must not be passed here directly. Fence it with
    :func:`doculens.llm.safety.data_block` first: a document interpolated into
    a prompt is indistinguishable from the prompt's own instructions.

    Args:
        name: Template name.
        version: Template version.
        root: Repository root, for tests.
        **values: Placeholder values.

    Returns:
        The rendered prompt.

    Raises:
        PromptError: If the template references a placeholder that was not
            supplied, which would otherwise ship a literal ``{field}`` to a
            model.
    """
    template = load_prompt(name, version, root)
    try:
        return template.format(**values)
    except (KeyError, IndexError) as exc:
        raise PromptError(
            f"prompt {name}.v{version} needs a value for {exc}; supplied: {sorted(values)}"
        ) from exc
