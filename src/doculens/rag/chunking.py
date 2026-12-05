"""One clause, one chunk — and why no splitting happens here.

The usual reason to chunk is that source documents are longer than a model's
context or an embedding's useful span. That is not the situation here. The
corpus is 52 clauses with a mean body of 232 characters and a maximum under
700; each one is a single self-contained provision with its own identifier,
title, category and citable source. Splitting a 232-character clause would
produce fragments that are *less* retrievable than the whole, and would break
the one property the agent depends on: a retrieved passage must name the rule
it came from, because a decision has to cite it.

So a chunk is a clause, the mapping is one to one, and the chunk id *is* the
clause id. That is a deliberate design decision rather than an absence of one,
and it is recorded here because it is the first thing to revisit if the corpus
ever grows real multi-page policy wordings.

What this module does do is build the **text that gets indexed**, which is not
the same as the clause body. A query like "when does cover start" has to find
POL-001 whose body never uses the word "start", so the title and category are
prepended to the body before indexing. Keeping that decision in one place
matters: BM25 and the dense embedder must see identical text, or the two
retrievers are ranking different corpora and their fusion is meaningless.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from doculens.rag.corpus import Clause

logger = logging.getLogger(__name__)


class Chunk(BaseModel):
    """One retrievable unit, which here is exactly one clause.

    Attributes:
        chunk_id: Stable identifier. Equal to ``clause_id``, because the
            mapping is one to one; kept as a separate field so a future
            splitting strategy does not have to change every caller.
        clause_id: The rule identifier the agent must cite, e.g. ``POL-017``.
        title: Clause title.
        category: Grouping such as ``exclusions``.
        tags: Free-form tags carried through for filtering.
        source: Citable origin, e.g. ``MSPW-2025, Clause 17``.
        text: The clause body, verbatim. **Untrusted content.**
        path: Repository-relative path of the source file.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    clause_id: str
    title: str
    category: str
    tags: tuple[str, ...]
    source: str
    text: str
    path: str

    def indexed_text(self) -> str:
        """Return the text that retrievers should index and score against.

        Title and category join the body because a clause's body often never
        contains the words a user would search with: POL-001 is titled
        "Commencement of cover" and its body says "commences", so a query
        about when cover *starts* has only the title to match on.

        The clause id is **not** included. It would let a query that happens to
        contain "POL-017" retrieve that clause by lexical match alone, which
        flatters BM25 on exactly the queries an evaluation should be hardest
        on.

        Returns:
            The indexable text.
        """
        return f"{self.title}. {self.category.replace('_', ' ')}. {self.text}".strip()


def chunk_clauses(clauses: Sequence[Clause]) -> list[Chunk]:
    """Turn parsed clauses into chunks, one for one.

    Args:
        clauses: Parsed clauses from :func:`doculens.rag.corpus.load_clauses`.

    Returns:
        One :class:`Chunk` per clause, in clause-id order so an index build is
        reproducible.

    Raises:
        ValueError: If two clauses share an id, which would make a citation
            ambiguous.
    """
    chunks = [
        Chunk(
            chunk_id=clause.clause_id,
            clause_id=clause.clause_id,
            title=clause.title,
            category=clause.category,
            tags=tuple(clause.tags),
            source=clause.source,
            text=clause.text.strip(),
            path=clause.path,
        )
        for clause in clauses
    ]
    seen: dict[str, int] = {}
    for chunk in chunks:
        seen[chunk.chunk_id] = seen.get(chunk.chunk_id, 0) + 1
    duplicates = sorted(key for key, count in seen.items() if count > 1)
    if duplicates:
        raise ValueError(f"duplicate clause ids would make a citation ambiguous: {duplicates}")
    chunks.sort(key=lambda chunk: chunk.chunk_id)
    logger.info("chunked %d clauses into %d chunks (one to one)", len(clauses), len(chunks))
    return chunks
