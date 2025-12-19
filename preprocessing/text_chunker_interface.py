"""
Text segmentation interface module.

Provides abstract base for implementing text segmentation strategies with
configurable parameters for dividing documents into processable chunks.
"""

from abc import ABC, abstractmethod


class TextChunker(ABC):
    """
    Abstract interface for text segmentation implementations.
    
    Implementations divide long-form text into semantically coherent segments
    optimized for downstream processing (embedding, indexing, analysis).
    """

    @abstractmethod
    def chunk_text(self, text: str) -> list[str]:
        """
        Segment input text into discrete chunks using implementation strategy.

        Args:
            text: Input text content to be segmented

        Returns:
            List of segmented text chunks
        """
        pass


class ChunkerConfig:
    """
    Chunking parameters and configuration settings.
    
    Defines segmentation behavior through size constraints, boundary overlaps,
    and optional splitting delimiters.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str | None = None,
    ):
        """
        Initialize segmentation configuration.

        Args:
            chunk_size: Maximum segment length in characters/tokens (default: 1000)
            chunk_overlap: Overlapping characters between adjacent segments (default: 200)
            separator: Custom delimiter for segment boundaries (optional)
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
