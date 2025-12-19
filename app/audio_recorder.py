"""Audio recording module for capturing microphone input."""

import logging
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd
from scipy.io import wavfile


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class AudioRecorder:
    """Simple audio recorder for capturing microphone input."""

    def __init__(
        self,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = "int16",
    ):
        """
        Initialize the audio recorder.

        Args:
            sample_rate (int): Sample rate in Hz (default: 16000)
            channels (int): Number of audio channels (default: 1 for mono)
            dtype (str): Data type for audio samples (default: "int16")
        """
        self.sample_rate = sample_rate
        self.channels = channels
        self.dtype = dtype
        self.recording: Optional[np.ndarray] = None
        self.is_recording = False

    def start_recording(self) -> None:
        """Start recording audio from the microphone."""
        if self.is_recording:
            logger.warning("Already recording")
            return

        logger.info("Starting recording...")
        self.recording = []
        self.is_recording = True

    def stop_recording(self) -> np.ndarray:
        """
        Stop recording and return the recorded audio.

        Returns:
            np.ndarray: Recorded audio data
        """
        if not self.is_recording:
            logger.warning("Not currently recording")
            return np.array([])

        logger.info("Stopping recording...")
        self.is_recording = False

        if isinstance(self.recording, list) and len(self.recording) > 0:
            return np.concatenate(self.recording, axis=0)
        return np.array([])

    def record_audio(self, duration: float) -> np.ndarray:
        """
        Record audio for a specified duration.

        Args:
            duration (float): Duration in seconds

        Returns:
            np.ndarray: Recorded audio data
        """
        logger.info(f"Recording for {duration} seconds...")

        recording = sd.rec(
            int(duration * self.sample_rate),
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype=self.dtype,
        )
        sd.wait()  # Wait until recording is finished

        logger.info("Recording complete")
        return recording

    def save_recording(self, audio_data: np.ndarray, output_path: str) -> str:
        """
        Save recorded audio to a WAV file.

        Args:
            audio_data (np.ndarray): Audio data to save
            output_path (str): Path to save the file

        Returns:
            str: Path to the saved file
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Ensure audio_data is in the correct format
        if audio_data.dtype != np.int16:
            # Normalize to int16 range
            audio_data = np.int16(audio_data / np.max(np.abs(audio_data)) * 32767)

        wavfile.write(str(output_path), self.sample_rate, audio_data)
        logger.info(f"Saved recording to {output_path}")

        return str(output_path)

    def get_available_devices(self) -> list[dict]:
        """
        Get list of available audio input devices.

        Returns:
            list[dict]: List of device information dictionaries
        """
        devices = sd.query_devices()
        input_devices = [
            {
                "index": i,
                "name": device["name"],
                "channels": device["max_input_channels"],
            }
            for i, device in enumerate(devices)
            if device["max_input_channels"] > 0
        ]
        return input_devices

    def set_device(self, device_index: int) -> None:
        """
        Set the audio input device.

        Args:
            device_index (int): Index of the device to use
        """
        sd.default.device = device_index
        logger.info(f"Set audio device to index {device_index}")
