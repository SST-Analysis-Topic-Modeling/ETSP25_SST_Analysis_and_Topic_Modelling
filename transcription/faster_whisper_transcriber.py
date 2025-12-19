"""
Faster-Whisper transcription engine implementation.

Optimized Whisper implementation using CTranslate2 backend with VAD filtering
for improved performance and optional voice activity detection.
"""

import logging
from typing import Any

import numpy as np
import torch
from faster_whisper import WhisperModel

from .transcriber_interface import Segment, TranscriberInterface


class FasterWhisperTranscriber(TranscriberInterface):
    """Optimized Whisper transcriber with CTranslate2 acceleration and VAD."""

    def __init__(
        self,
        model_size_or_path: str = "small.en",
        device: str | None = None,
        compute_type: str | None = None,
        vad_filter: bool = True,
        vad_parameters: dict[str, Any] | None = None,
        buffer_duration: float = 2.0,
        overlap_duration: float = 0.1,
        sample_rate: int = 16000,
    ):
        """
        Initialize optimized Whisper transcription engine.

        Args:
            model_size_or_path: Model identifier or filesystem path
            device: Computation device (cuda/cpu, auto-detect if None)
            compute_type: Quantization precision (auto-selected if None)
            vad_filter: Enable voice activity detection filtering
            vad_parameters: VAD configuration dictionary (default: threshold=0.5)
            buffer_duration: Audio accumulation time before transcription (seconds)
            overlap_duration: Overlap between buffers for continuity (seconds)
            sample_rate: Expected audio sampling rate in Hz
        """
        self.model_size_or_path = model_size_or_path
        self.vad_filter = vad_filter
        self.vad_parameters = vad_parameters or {"threshold": 0.5}
        self.model: WhisperModel | None = None

        # Audio buffering configuration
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

        # Compute precision selection based on hardware capability
        if compute_type is None:
            if self.device == "cuda":
                gpu_capability, _ = torch.cuda.get_device_capability(self.device)
                self.compute_type = "float16" if gpu_capability >= 7 else "float32"
            else:
                self.compute_type = "int8"
        else:
            self.compute_type = compute_type

        logging.info(
            f"Faster-Whisper configured: device={self.device}, "
            f"precision={self.compute_type}"
        )

    def initialize(self):
        """Load Faster-Whisper model with CTranslate2 backend."""
        if self.model is None:
            try:
                self.model = WhisperModel(
                    self.model_size_or_path,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=False,
                )
                logging.info(
                    f"Faster-Whisper model '{self.model_size_or_path}' "
                    "loaded successfully"
                )

                # Verify audio sampling rate compatibility
                if (
                    hasattr(self.model, "feature_extractor")
                    and hasattr(self.model.feature_extractor, "sampling_rate")
                    and self.model.feature_extractor.sampling_rate != 16000
                ):
                    logging.warning(
                        f"Model expects {self.model.feature_extractor.sampling_rate}Hz, "
                        "but receiving 16000Hz audio - resampling may occur"
                    )

            except Exception as e:
                logging.error(f"Faster-Whisper model loading failed: {e}")
                raise

    def transcribe(
        self, audio: np.ndarray, language: str | None = None
    ) -> tuple[list[Segment], Any]:
        """
        Process audio chunk with internal buffering and optional VAD.
        
        Accumulates audio until buffer threshold is reached, then performs
        transcription with optional voice activity filtering and overlap
        preservation for streaming continuity.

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

        # Perform transcription with optional VAD filtering
        segment_generator, transcription_metadata = self.model.transcribe(
            audio_float32,
            language=language,
            vad_filter=self.vad_filter,
            vad_parameters=self.vad_parameters if self.vad_filter else None,
        )

        # Transform model output to standard segment format
        segments = []
        for model_seg in segment_generator:
            segments.append(
                Segment(
                    text=model_seg.text,
                    start=model_seg.start,
                    end=model_seg.end,
                    no_speech_prob=getattr(model_seg, "no_speech_prob", 0.0),
                )
            )

        # Maintain overlap for streaming continuity
        self._audio_buffer = (
            self._audio_buffer[-self._overlap_size_bytes:]
            if self._overlap_size_bytes > 0
            else bytearray()
        )

        return segments, transcription_metadata

    def reset_state(self):
        """Purge internal audio buffer for new transcription session."""
        self._audio_buffer = bytearray()

    def cleanup(self):
        """Release model resources and allow garbage collection."""
        self.model = None
