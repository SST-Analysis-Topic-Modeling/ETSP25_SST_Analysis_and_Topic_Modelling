"""
OpenAI Whisper transcription engine implementation.

Provides buffered streaming transcription using the official Whisper model
with configurable buffering and overlap for continuous audio processing.
"""

import logging
from typing import Any

import numpy as np
import torch
import whisper

from .transcriber_interface import Segment, TranscriberInterface


class WhisperTranscriber(TranscriberInterface):
    """Buffered streaming transcriber using OpenAI's Whisper model."""

    def __init__(
        self,
        model_size: str = "base",
        device: str | None = None,
        buffer_duration: float = 2.0,
        overlap_duration: float = 0.1,
        sample_rate: int = 16000,
    ):
        """
        Initialize Whisper-based transcription engine.

        Args:
            model_size: Whisper model variant (tiny, base, small, medium, large)
            device: Computation device (cuda/cpu, auto-detect if None)
            buffer_duration: Audio accumulation time before transcription (seconds)
            overlap_duration: Overlap between buffers for continuity (seconds)
            sample_rate: Expected audio sampling rate in Hz
        """
        self.model_size = model_size
        self.model: Any = None

        # Audio buffering parameters
        self.sample_rate = sample_rate
        self.buffer_duration = buffer_duration
        self.overlap_duration = overlap_duration
        self._buffer_size_bytes = int(buffer_duration * sample_rate * 2)  # int16
        self._overlap_size_bytes = int(overlap_duration * sample_rate * 2)

        # Streaming buffer state (int16 byte representation)
        self._audio_buffer = bytearray()

        # Device selection with automatic GPU detection
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        logging.info(f"Whisper engine configured for device: {self.device}")

    def initialize(self):
        """Load Whisper model into memory."""
        if self.model is None:
            try:
                self.model = whisper.load_model(self.model_size, device=self.device)
                logging.info(f"Whisper model '{self.model_size}' loaded successfully")
            except Exception as e:
                logging.error(f"Whisper model loading failed: {e}")
                raise

    def transcribe(
        self, audio: np.ndarray, language: str | None = None
    ) -> tuple[list[Segment], Any]:
        """
        Process audio chunk with internal buffering.
        
        Accumulates audio until buffer threshold is reached, then performs
        transcription with overlap preservation for streaming continuity.

        Args:
            audio: Audio samples as float32 numpy array (16kHz mono)
            language: Target language hint (optional)

        Returns:
            Tuple of (segments, metadata). Segments empty until buffer fills.
        """
        if self.model is None:
            self.initialize()
        if self.model is None:
            raise RuntimeError("Transcription model not initialized")

        # Convert float32 audio to int16 bytes for buffering
        audio_int16 = (audio * 32768.0).astype(np.int16)
        self._audio_buffer += audio_int16.tobytes()

        # Wait for sufficient audio accumulation
        if len(self._audio_buffer) < self._buffer_size_bytes:
            return [], {}

        # Convert buffered bytes back to float32 for model inference
        audio_float32 = (
            np.frombuffer(self._audio_buffer, dtype=np.int16).astype(np.float32)
            / 32768.0
        )

        # Perform transcription with appropriate precision
        transcription_result = self.model.transcribe(
            audio_float32,
            language=language,
            fp16=(self.device == "cuda"),
        )

        # Transform model output to standard segment format
        segments = []
        if "segments" in transcription_result:
            for model_seg in transcription_result["segments"]:
                segments.append(
                    Segment(
                        text=model_seg.get("text", ""),
                        start=model_seg.get("start", 0.0),
                        end=model_seg.get("end", 0.0),
                        no_speech_prob=model_seg.get("no_speech_prob", 0.0),
                    )
                )

        # Maintain overlap for streaming continuity
        self._audio_buffer = (
            self._audio_buffer[-self._overlap_size_bytes:]
            if self._overlap_size_bytes > 0
            else bytearray()
        )

        # Package metadata
        metadata = {
            "language": transcription_result.get("language"),
            "duration": transcription_result.get("duration"),
        }

        return segments, metadata

    def reset_state(self):
        """Purge internal audio buffer for new transcription session."""
        self._audio_buffer = bytearray()

    def cleanup(self):
        """Release model resources."""
        self.model = None
