"""Building the configured field extractor, so no caller names a class."""

from __future__ import annotations

import logging

from doculens.config import EXTRACTORS, Config
from doculens.extraction.base import ExtractionError, FieldExtractor
from doculens.extraction.rules import RulesExtractor

logger = logging.getLogger(__name__)


def build_extractor(
    config: Config,
    extractor: str | None = None,
    *,
    schema_mode: str | None = None,
    name_fields: bool = True,
) -> FieldExtractor:
    """Build the configured field extractor.

    The LLM client is constructed here rather than in
    :class:`~doculens.extraction.llm.LLMExtractor`, so the rules extractor
    never touches the LLM package and a run with no API key cannot fail on an
    import it does not need.

    Args:
        config: Validated configuration.
        extractor: Override for ``extraction.extractor``.
        schema_mode: Override for ``extraction.schema_mode``.
        name_fields: Whether the prompt lists the field keys. Only the
            key-naming measurement sets this false.

    Returns:
        The extractor.

    Raises:
        ExtractionError: If the name is unknown.
    """
    name = extractor or config.extraction.extractor
    if name not in EXTRACTORS:
        raise ExtractionError(
            f"unknown extraction.extractor {name!r}; available: {list(EXTRACTORS)}"
        )
    if name == "rules":
        return RulesExtractor()

    from doculens.extraction.llm import LLMExtractor
    from doculens.llm.registry import build_client

    return LLMExtractor(
        build_client(config),
        schema_mode=schema_mode or config.extraction.schema_mode,
        max_tokens=config.extraction.max_tokens,
        name_fields=name_fields,
    )
