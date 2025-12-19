"""
Linguistic sentence-based text segmentation using spaCy NLP.

Leverages spaCy's syntactic parsing for accurate sentence boundary detection,
with fallback mechanisms for oversized sentences.
"""

from __future__ import annotations

import spacy
from spacy.language import Language

from .text_chunker_interface import ChunkerConfig, TextChunker


class SpacySentenceChunker(TextChunker):
    """
    NLP-driven sentence segmentation using spaCy.
    
    Produces one-sentence-per-chunk output with intelligent handling of
    extremely long sentences via token windowing with overlap preservation.
    """

    def __init__(
        self,
        config: ChunkerConfig | None = None,
        *,
        model: str = "en_core_web_sm",
        nlp: Language | None = None,
    ):
        """
        Initialize spaCy-based sentence segmentation engine.

        Args:
            config: Segmentation parameters (chunk_size acts as sentence length guard)
            model: spaCy language model identifier (default: en_core_web_sm)
            nlp: Pre-initialized spaCy Language pipeline (optional)
        """
        self.config = config or ChunkerConfig()
        self._sentence_token_limit = None
        
        # Extract sentence length guardrail from config
        try:
            size_param = int(getattr(self.config, "chunk_size", 0))
            if size_param > 0:
                self._sentence_token_limit = size_param
        except Exception:
            self._sentence_token_limit = None

        # Initialize or use provided NLP pipeline
        if nlp is not None:
            self.nlp = nlp
        else:
            try:
                self.nlp = spacy.load(model)
            except Exception:
                # Fallback: minimal English pipeline with sentencizer
                self.nlp = spacy.blank("en")

        # Ensure sentence boundary detection is available
        if not (
            self.nlp.has_pipe("senter")
            or self.nlp.has_pipe("parser")
            or self.nlp.has_pipe("sentencizer")
        ):
            self.nlp.add_pipe("sentencizer")

    def chunk_text(self, text: str) -> list[str]:
        """
        Segment text into individual sentences using NLP parsing.
        
        Automatically subdivides sentences exceeding token limit into
        overlapping windows for coherence preservation.

        Args:
            text: Input text for sentence segmentation

        Returns:
            List of sentence-level text segments
        """
        if not text:
            return []

        doc = self.nlp(text)
        segments: list[str] = []
        
        for sentence in doc.sents:
            if self._sentence_token_limit and len(sentence) > self._sentence_token_limit:
                # Apply windowing to oversized sentences
                segments.extend(
                    self._apply_token_windowing(sentence, self._sentence_token_limit)
                )
            else:
                cleaned = sentence.text.strip()
                if cleaned:
                    segments.append(cleaned)
                    
        return segments

    @staticmethod
    def _apply_token_windowing(sentence_span, max_tokens: int) -> list[str]:
        """
        Subdivide long sentences into overlapping token windows.
        
        Uses 25% overlap to maintain context continuity across window boundaries.

        Args:
            sentence_span: spaCy Span representing the source sentence
            max_tokens: Maximum tokens per window

        Returns:
            List of windowed text segments with overlap
        """
        windows: list[str] = []
        overlap_size = max(1, max_tokens // 4)
        position = 0
        total_tokens = len(sentence_span)
        
        while position < total_tokens:
            window_end = min(position + max_tokens, total_tokens)
            windows.append(sentence_span[position:window_end].text.strip())
            
            if window_end == total_tokens:
                break
                
            position = window_end - overlap_size
            
        return windows
