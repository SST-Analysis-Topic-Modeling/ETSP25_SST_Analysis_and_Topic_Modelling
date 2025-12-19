"""Audio utilities for loading and processing audio files."""

import logging
from pathlib import Path

import numpy as np


logger = logging.getLogger(__name__)


def load_audio_file(file_path: str, target_sample_rate: int = 16000) -> np.ndarray:
    """
    Load an audio file and convert to the required format.

    Args:
        file_path (str): Path to the audio file
        target_sample_rate (int): Target sample rate (default: 16000)

    Returns:
        np.ndarray: Audio data as float32 numpy array normalized to [-1, 1]
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    
    logger.info(f"Loading audio file: {file_path}")
    
    try:
        # Try soundfile first (now properly installed with FLAC support)
        try:
            import soundfile as sf
            audio, sample_rate = sf.read(str(file_path), dtype='float32')
            logger.info(f"Loaded audio using soundfile: {file_path}")
            
        except (ImportError, RuntimeError) as e:
            logger.debug(f"soundfile failed ({e}), trying scipy...")
            # Fallback to scipy.io.wavfile (WAV only)
            from scipy.io import wavfile
            sample_rate, audio = wavfile.read(str(file_path))
            
            # Convert to float32 and normalize
            if audio.dtype == np.int16:
                audio = audio.astype(np.float32) / 32768.0
            elif audio.dtype == np.int32:
                audio = audio.astype(np.float32) / 2147483648.0
            elif audio.dtype == np.uint8:
                audio = (audio.astype(np.float32) - 128) / 128.0
            elif audio.dtype == np.float32:
                # Already float32, but ensure normalized
                if np.max(np.abs(audio)) > 1.0:
                    audio = audio / np.max(np.abs(audio))
            else:
                audio = audio.astype(np.float32)
            
            logger.info(f"Loaded audio using scipy: {file_path}")
        
        # Convert stereo to mono if needed
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)
        
        # Resample if needed
        if sample_rate != target_sample_rate:
            logger.info(f"Resampling from {sample_rate}Hz to {target_sample_rate}Hz")
            audio = resample_audio(audio, sample_rate, target_sample_rate)
        
        logger.info(f"Loaded audio: {len(audio) / target_sample_rate:.2f} seconds")
        
        return audio
        
    except Exception as e:
        logger.error(f"Error loading audio file: {e}")
        raise


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """
    Resample audio to a different sample rate.

    Args:
        audio (np.ndarray): Audio data
        orig_sr (int): Original sample rate
        target_sr (int): Target sample rate

    Returns:
        np.ndarray: Resampled audio
    """
    from scipy import signal
    
    # Calculate the resampling ratio
    duration = len(audio) / orig_sr
    target_length = int(duration * target_sr)
    
    # Use scipy's resample
    resampled = signal.resample(audio, target_length)
    
    return resampled.astype(np.float32)


def save_audio_file(
    audio: np.ndarray,
    file_path: str,
    sample_rate: int = 16000,
) -> None:
    """
    Save audio data to a WAV file.

    Args:
        audio (np.ndarray): Audio data as float32 numpy array
        file_path (str): Path to save the file
        sample_rate (int): Sample rate (default: 16000)
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Try soundfile first
    try:
        import soundfile as sf
        sf.write(str(file_path), audio, sample_rate)
    except ImportError:
        # Fallback to scipy
        from scipy.io import wavfile
        
        # Convert to int16
        if audio.dtype == np.float32 or audio.dtype == np.float64:
            audio = np.clip(audio, -1.0, 1.0)
            audio = (audio * 32767).astype(np.int16)
        elif audio.dtype != np.int16:
            audio = audio.astype(np.int16)
        
        wavfile.write(str(file_path), sample_rate, audio)
    
    logger.info(f"Saved audio to: {file_path}")
