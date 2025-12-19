"""
Speech transcription interface module.

Defines abstract contracts for audio-to-text conversion implementations
with temporal segmentation and confidence metrics.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class Segment:
    """
    Timestamped transcription segment container.
    
    Encapsulates transcribed text with precise temporal boundaries and
    speech detection confidence for segment-level analysis.
    """

    def __init__(
        self, text: str, start: float, end: float, no_speech_prob: float = 0.0
    ):
        """
        Initialize transcription segment with timing metadata.

        Args:
            text: Transcribed text content for this segment
            start: Segment start timestamp in seconds
            end: Segment end timestamp in seconds
            no_speech_prob: Non-speech probability score (0.0 = speech, 1.0 = silence)
        """
        self.text = text
        self.start = start
        self.end = end
        self.no_speech_prob = no_speech_prob


class TranscriberInterface(ABC):
    """
    Abstract interface for speech-to-text engine implementations.
    
    Establishes common API for transcriber engines converting audio streams
    into timed text segments with associated metadata.
    """

    @abstractmethod
    def initialize(self):
        """
        Load and prepare transcription models.
        
        Initializes underlying ML models and allocates necessary resources.
        Must be invoked before first transcription operation.
        """
        pass

    @abstractmethod
    def transcribe(
        self, audio: np.ndarray, language: str | None = None
    ) -> tuple[list[Segment], Any]:
        """
        Convert audio data to timestamped text segments.

        Args:
            audio: Audio samples as float32 numpy array (16kHz, mono)
            language: Target language code for transcription (optional)

        Returns:
            Tuple containing:
                - List of transcription segments (may be empty for buffering implementations)
                - Metadata dictionary with transcription details
        """
        pass

    @abstractmethod
    def reset_state(self):
        """
        Clear internal transcription state for new session.
        
        Implementations with buffering or streaming state should override
        to purge buffers and reset session-specific tracking. Default no-op
        for stateless implementations.
        """
        pass

    @abstractmethod
    def cleanup(self):
        """
        Release allocated transcription resources.
        
        Frees GPU memory, model handles, and other system resources.
        Should be called when transcriber instance is no longer needed.
        """
        pass
