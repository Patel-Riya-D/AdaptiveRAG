from __future__ import annotations

import re
from abc import ABC, abstractmethod

from adaptive_rag.core.models import BlockType, Chunk, ChunkingOptions, NormalizedDocument
from adaptive_rag.utils_tokenization import count_tokens, join_tokens, split_tokens


class ChunkingStrategy(ABC):
    name: str
    chunk_type: str

    @abstractmethod
    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        raise NotImplementedError

    def _chunk_id(self, document: NormalizedDocument, index: int) -> str:
        prefix = self.name.upper().replace("-", "")[:4]
        return f"{prefix}-{document.document_id}-{index + 1:03d}"

    def _make_chunk(
        self,
        document: NormalizedDocument,
        index: int,
        text: str,
        source_block_ids: list[str],
        section_path: list[str] | None = None,
        heading: str | None = None,
    ) -> Chunk:
        return Chunk(
            chunk_id=self._chunk_id(document, index),
            strategy=self.name,
            chunk_type=self.chunk_type,
            text=text.strip(),
            source_block_ids=source_block_ids,
            token_count=count_tokens(text),
            section_path=section_path or [],
            heading=heading,
        )


class FixedSizeChunking(ChunkingStrategy):
    name = "Fixed-size Chunking"
    chunk_type = "fixed"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        tokens = split_tokens(document.text)
        chunks: list[Chunk] = []
        step = max(options.max_tokens - options.overlap_tokens, 1)
        for start in range(0, len(tokens), step):
            window = tokens[start : start + options.max_tokens]
            if not window:
                continue
            chunks.append(
                self._make_chunk(
                    document,
                    len(chunks),
                    join_tokens(window),
                    [block.block_id for block in document.blocks],
                )
            )
            if start + options.max_tokens >= len(tokens):
                break
        return chunks


class RecursiveChunking(ChunkingStrategy):
    name = "Recursive Chunking"
    chunk_type = "recursive"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        units = _sentence_units(document.text)
        return _pack_text_units(self, document, units, options)


class SemanticChunking(ChunkingStrategy):
    name = "Semantic Chunking"
    chunk_type = "semantic"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        paragraphs = [block.text for block in document.blocks]
        return _pack_text_units(self, document, paragraphs, options)


class HeaderAwareChunking(ChunkingStrategy):
    name = "Header-aware Chunking"
    chunk_type = "header-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks: list[Chunk] = []
        current: list[str] = []
        source_ids: list[str] = []
        current_section: list[str] = []
        heading: str | None = None

        for block in document.blocks:
            if block.block_type == BlockType.HEADING and current:
                chunks.append(self._make_chunk(document, len(chunks), "\n\n".join(current), source_ids, current_section, heading))
                current = []
                source_ids = []
            current.append(block.text)
            source_ids.append(block.block_id)
            current_section = block.section_path
            heading = block.section_path[-1] if block.section_path else heading
            if sum(count_tokens(part) for part in current) >= options.max_tokens:
                chunks.append(self._make_chunk(document, len(chunks), "\n\n".join(current), source_ids, current_section, heading))
                current = []
                source_ids = []
        if current:
            chunks.append(self._make_chunk(document, len(chunks), "\n\n".join(current), source_ids, current_section, heading))
        return chunks


class SectionAwareChunking(ChunkingStrategy):
    name = "Section-aware Chunking"
    chunk_type = "section-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        grouped: dict[str, list] = {}
        for block in document.blocks:
            key = " > ".join(block.section_path) if block.section_path else "Document"
            grouped.setdefault(key, []).append(block)

        chunks: list[Chunk] = []
        for key, blocks in grouped.items():
            units = [block.text for block in blocks]
            packed = _pack_text_units(self, document, units, options, source_blocks=blocks, section_path=blocks[-1].section_path)
            for chunk in packed:
                chunk.heading = key.split(" > ")[-1]
                chunk.chunk_id = self._chunk_id(document, len(chunks))
                chunks.append(chunk)
        return chunks


class LayoutAwareChunking(ChunkingStrategy):
    name = "Layout-aware Chunking"
    chunk_type = "layout-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks = HeaderAwareChunking().chunk(document, options)
        for index, chunk in enumerate(chunks):
            chunk.strategy = self.name
            chunk.chunk_type = self.chunk_type
            chunk.chunk_id = self._chunk_id(document, index)
            chunk.metadata["layout_note"] = "Phase 1 uses normalized block order; PDF bounding boxes can be added later."
        return chunks


class TableAwareChunking(ChunkingStrategy):
    name = "Table-aware Chunking"
    chunk_type = "table-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks: list[Chunk] = []
        buffer: list[str] = []
        source_ids: list[str] = []
        for block in document.blocks:
            if block.block_type == BlockType.TABLE:
                if buffer:
                    chunks.append(self._make_chunk(document, len(chunks), "\n\n".join(buffer), source_ids))
                    buffer = []
                    source_ids = []
                chunks.append(
                    self._make_chunk(
                        document,
                        len(chunks),
                        block.text,
                        [block.block_id],
                        block.section_path,
                        block.section_path[-1] if block.section_path else None,
                    )
                )
                chunks[-1].metadata["preserves_table"] = True
                continue
            buffer.append(block.text)
            source_ids.append(block.block_id)
            if sum(count_tokens(part) for part in buffer) >= options.max_tokens:
                chunks.append(self._make_chunk(document, len(chunks), "\n\n".join(buffer), source_ids, block.section_path))
                buffer = []
                source_ids = []
        if buffer:
            chunks.append(self._make_chunk(document, len(chunks), "\n\n".join(buffer), source_ids))
        return chunks


class ClauseAwareChunking(ChunkingStrategy):
    name = "Clause-aware Chunking"
    chunk_type = "clause-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block in document.blocks:
            if block.block_type == BlockType.CLAUSE:
                chunks.append(self._make_chunk(document, len(chunks), block.text, [block.block_id], block.section_path))
        return chunks or RecursiveChunking().chunk(document, options)


class OCRAwareChunking(ChunkingStrategy):
    name = "OCR-aware Chunking"
    chunk_type = "ocr-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks = RecursiveChunking().chunk(document, options)
        for index, chunk in enumerate(chunks):
            chunk.strategy = self.name
            chunk.chunk_type = self.chunk_type
            chunk.chunk_id = self._chunk_id(document, index)
            chunk.metadata["ocr_note"] = "Phase 1 placeholder; add OCR confidence and scanned page spans in the parser."
        return chunks


class FunctionAwareChunking(ChunkingStrategy):
    name = "Function-aware Chunking"
    chunk_type = "function-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block in document.blocks:
            if block.block_type in {BlockType.FUNCTION, BlockType.CODE}:
                chunks.append(self._make_chunk(document, len(chunks), block.text, [block.block_id], block.section_path))
        return chunks or RecursiveChunking().chunk(document, options)


class DOMAwareChunking(ChunkingStrategy):
    name = "DOM-aware Chunking"
    chunk_type = "dom-aware"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks = HeaderAwareChunking().chunk(document, options)
        for index, chunk in enumerate(chunks):
            chunk.strategy = self.name
            chunk.chunk_type = self.chunk_type
            chunk.chunk_id = self._chunk_id(document, index)
            chunk.metadata["dom_note"] = "Phase 1 uses cleaned HTML text; DOM paths can be added in the HTML parser."
        return chunks


class ParentChildChunking(ChunkingStrategy):
    name = "Parent-Child Chunking"
    chunk_type = "parent-child"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        grouped: dict[str, list] = {}
        for block in document.blocks:
            key = " > ".join(block.section_path) if block.section_path else "Document"
            grouped.setdefault(key, []).append(block)

        parents: list[Chunk] = []
        children: list[Chunk] = []
        next_index = 0
        for key, blocks in grouped.items():
            parent_text = "\n\n".join(block.text for block in blocks)
            parent = self._make_chunk(
                document,
                next_index,
                parent_text,
                [block.block_id for block in blocks],
                blocks[-1].section_path if blocks else [],
                key.split(" > ")[-1],
            )
            next_index += 1
            parent.chunk_type = "parent"
            parents.append(parent)

            section_children = _pack_text_units(
                self,
                document,
                [block.text for block in blocks],
                options,
                source_blocks=blocks,
                section_path=blocks[-1].section_path if blocks else [],
            )
            for child in section_children:
                child.chunk_id = self._chunk_id(document, next_index)
                next_index += 1
                child.chunk_type = "child"
                child.parent_chunk_id = parent.chunk_id
                child.heading = parent.heading
                child.strategy = self.name
                parent.child_chunk_ids.append(child.chunk_id)
                children.append(child)
        return parents + children


class MultiModalChunking(ChunkingStrategy):
    name = "Multi-modal Chunking"
    chunk_type = "multi-modal"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        chunks = TableAwareChunking().chunk(document, options)
        for index, chunk in enumerate(chunks):
            chunk.strategy = self.name
            chunk.chunk_type = self.chunk_type
            chunk.chunk_id = self._chunk_id(document, index)
            chunk.metadata["multimodal_note"] = "Phase 1 preserves table-like blocks; image/caption binding can be added later."
        return chunks


class AdaptiveChunking(ChunkingStrategy):
    name = "Adaptive Chunking"
    chunk_type = "adaptive"

    def chunk(self, document: NormalizedDocument, options: ChunkingOptions) -> list[Chunk]:
        if any(block.block_type == BlockType.TABLE for block in document.blocks):
            chunks = TableAwareChunking().chunk(document, options)
        elif any(block.block_type == BlockType.FUNCTION for block in document.blocks):
            chunks = FunctionAwareChunking().chunk(document, options)
        elif any(block.block_type == BlockType.HEADING for block in document.blocks):
            chunks = SectionAwareChunking().chunk(document, options)
        else:
            chunks = RecursiveChunking().chunk(document, options)
        for index, chunk in enumerate(chunks):
            chunk.strategy = self.name
            chunk.chunk_type = self.chunk_type
            chunk.chunk_id = self._chunk_id(document, index)
        return chunks


AVAILABLE_STRATEGIES: dict[str, ChunkingStrategy] = {
    strategy.name: strategy
    for strategy in [
        FixedSizeChunking(),
        RecursiveChunking(),
        SemanticChunking(),
        HeaderAwareChunking(),
        SectionAwareChunking(),
        LayoutAwareChunking(),
        TableAwareChunking(),
        ClauseAwareChunking(),
        OCRAwareChunking(),
        FunctionAwareChunking(),
        DOMAwareChunking(),
        ParentChildChunking(),
        MultiModalChunking(),
        AdaptiveChunking(),
    ]
}


def _sentence_units(text: str) -> list[str]:
    units = re.split(r"(?<=[.!?])\s+|\n{2,}", text)
    return [unit.strip() for unit in units if unit.strip()]


def _pack_text_units(
    strategy: ChunkingStrategy,
    document: NormalizedDocument,
    units: list[str],
    options: ChunkingOptions,
    source_blocks: list | None = None,
    section_path: list[str] | None = None,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    current: list[str] = []
    for unit in units:
        current_tokens = sum(count_tokens(part) for part in current)
        if current and current_tokens + count_tokens(unit) > options.max_tokens:
            chunks.append(
                strategy._make_chunk(
                    document,
                    len(chunks),
                    " ".join(current),
                    [block.block_id for block in source_blocks] if source_blocks else [block.block_id for block in document.blocks],
                    section_path or [],
                )
            )
            current = []
        current.append(unit)
    if current:
        chunks.append(
            strategy._make_chunk(
                document,
                len(chunks),
                " ".join(current),
                [block.block_id for block in source_blocks] if source_blocks else [block.block_id for block in document.blocks],
                section_path or [],
            )
        )
    return chunks
