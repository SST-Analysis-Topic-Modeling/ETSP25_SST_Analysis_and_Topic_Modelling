"""Transcription module for speech-to-text conversion."""

from .transcriber_interface import Segment, TranscriberInterface
from .faster_whisper_transcriber import FasterWhisperTranscriber
from .whisper_transcriber import WhisperTranscriber

__all__ = [
    "Segment",
    "TranscriberInterface",
    "FasterWhisperTranscriber",
    "WhisperTranscriber",
]
