"""Real-time streaming transcription module."""

import logging
import queue
import threading
from typing import Callable

import numpy as np
import sounddevice as sd


logger = logging.getLogger(__name__)


class StreamingTranscriber:
    """Real-time streaming audio transcription."""

    def __init__(
        self,
        transcriber,
        sample_rate: int = 16000,
        chunk_duration: float = 1.0,
        callback: Callable[[str], None] | None = None,
    ):
        """
        Initialize streaming transcriber.

        Args:
            transcriber: Transcriber instance (FasterWhisperTranscriber, etc.)
            sample_rate (int): Audio sample rate
            chunk_duration (float): Duration of each chunk in seconds
            callback (Callable): Function to call with transcribed text
        """
        self.transcriber = transcriber
        self.sample_rate = sample_rate
        self.chunk_duration = chunk_duration
        self.callback = callback
        self.audio_queue = queue.Queue()
        self.is_streaming = False
        self.stream_thread = None

    def start_streaming(self):
        """Start streaming transcription."""
        if self.is_streaming:
            logger.warning("Already streaming")
            return

        logger.info("Starting streaming transcription...")
        self.is_streaming = True
        self.transcriber.initialize()
        self.transcriber.reset_state()

        # Start audio capture thread
        self.stream_thread = threading.Thread(target=self._process_stream, daemon=True)
        self.stream_thread.start()

        # Start recording
        self.stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype=np.float32,
            callback=self._audio_callback,
        )
        self.stream.start()

    def stop_streaming(self):
        """Stop streaming transcription."""
        if not self.is_streaming:
            return

        logger.info("Stopping streaming transcription...")
        self.is_streaming = False

        if hasattr(self, "stream"):
            self.stream.stop()
            self.stream.close()

        if self.stream_thread:
            self.stream_thread.join(timeout=2.0)

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback for audio stream."""
        if status:
            logger.warning(f"Audio callback status: {status}")

        # Add audio to queue
        self.audio_queue.put(indata.copy())

    def _process_stream(self):
        """Process audio stream and transcribe."""
        buffer = np.array([], dtype=np.float32)
        chunk_samples = int(self.chunk_duration * self.sample_rate)

        while self.is_streaming:
            try:
                # Get audio from queue (with timeout)
                audio_chunk = self.audio_queue.get(timeout=0.1)
                buffer = np.concatenate([buffer, audio_chunk.flatten()])

                # Process when we have enough samples
                if len(buffer) >= chunk_samples:
                    # Transcribe the chunk
                    audio_to_transcribe = buffer[:chunk_samples]
                    segments, _ = self.transcriber.transcribe(audio_to_transcribe)

                    # Call callback with transcribed text
                    if segments and self.callback:
                        text = " ".join([seg.text for seg in segments])
                        if text.strip():
                            self.callback(text)

                    # Keep remainder in buffer
                    buffer = buffer[chunk_samples:]

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing stream: {e}")
                continue
