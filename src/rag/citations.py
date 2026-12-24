"""Turn retrieved chunks into citations, so check_citations can verify a report against what was retrieved."""

from collections.abc import Iterable

from src.schemas.documents import CorpusChunk
from src.schemas.evidence import CorpusCitation


def citation_for(chunk: CorpusChunk) -> CorpusCitation:
    if chunk.page is None or chunk.page_label is None:
        raise ValueError(f"{chunk.chunk_id} has no page; every chunk must cite one page")
    return CorpusCitation(
        doc_id=chunk.doc_id,
        chunk_id=chunk.chunk_id,
        page=chunk.page,
        page_label=chunk.page_label,
        section=chunk.section,
    )


def retrieved_ids(chunks: Iterable[CorpusChunk]) -> set[str]:
    return {c.chunk_id for c in chunks}
