"""Dataset loader for LibriSpeech and TED Talks evaluation."""

import logging
import os
from pathlib import Path
from typing import List, Tuple

import requests
from tqdm import tqdm


logger = logging.getLogger(__name__)


class DatasetLoader:
    """Load and manage evaluation datasets."""

    def __init__(self, data_dir: str = "data"):
        """
        Initialize dataset loader.

        Args:
            data_dir (str): Directory to store datasets
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.librispeech_dir = self.data_dir / "librispeech"
        self.tedtalks_dir = self.data_dir / "tedtalks"

    def download_librispeech_sample(self, subset: str = "dev-clean") -> Path:
        """
        Download a sample of LibriSpeech dataset.

        Args:
            subset (str): Subset to download (dev-clean, test-clean)

        Returns:
            Path: Path to downloaded dataset
        """
        self.librispeech_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"LibriSpeech {subset} dataset location: {self.librispeech_dir}")
        logger.info(
            "To download LibriSpeech manually:\n"
            f"1. Visit: https://www.openslr.org/12/\n"
            f"2. Download: {subset}.tar.gz\n"
            f"3. Extract to: {self.librispeech_dir}\n"
        )
        
        return self.librispeech_dir

    def get_librispeech_samples(
        self, subset: str = "dev-clean", limit: int = 100
    ) -> List[Tuple[str, str]]:
        """
        Get LibriSpeech audio samples with transcripts.

        Args:
            subset (str): Subset to use
            limit (int): Maximum number of samples

        Returns:
            List[Tuple[str, str]]: List of (audio_path, transcript) tuples
        """
        samples = []
        subset_dir = self.librispeech_dir / subset

        if not subset_dir.exists():
            logger.warning(f"LibriSpeech {subset} not found at {subset_dir}")
            logger.info("Please download LibriSpeech manually")
            return samples

        # Find all .trans.txt transcript files first
        trans_files = list(subset_dir.rglob("*.trans.txt"))
        
        logger.info(f"Found {len(trans_files)} transcript files")
        
        for trans_path in trans_files:
            # Parse transcript file
            with open(trans_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split(" ", 1)
                    if len(parts) == 2:
                        file_id, transcript = parts
                        # Find corresponding audio file
                        audio_path = trans_path.parent / f"{file_id}.flac"
                        
                        if audio_path.exists():
                            samples.append((str(audio_path), transcript))
                            
                            # Stop if we've reached the limit
                            if len(samples) >= limit:
                                break
            
            if len(samples) >= limit:
                break

        logger.info(f"Found {len(samples)} LibriSpeech samples")
        return samples

    def download_tedtalks_sample(self) -> Path:
        """
        Download TED Talk samples.

        Returns:
            Path: Path to TED Talks directory
        """
        self.tedtalks_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"TED Talks dataset location: {self.tedtalks_dir}")
        logger.info(
            "To download TED Talks manually:\n"
            "1. Visit: https://www.kaggle.com/datasets/rounakbanik/ted-talks\n"
            "   OR: https://wit3.fbk.eu/ (WIT³ dataset)\n"
            "2. Download audio files and transcripts\n"
            f"3. Place in: {self.tedtalks_dir}\n"
        )
        
        return self.tedtalks_dir

    def get_tedtalks_samples(self, limit: int = 50) -> List[Tuple[str, str]]:
        """
        Get TED Talk audio samples with transcripts.

        Args:
            limit (int): Maximum number of samples

        Returns:
            List[Tuple[str, str]]: List of (audio_path, transcript) tuples
        """
        samples = []

        if not self.tedtalks_dir.exists():
            logger.warning(f"TED Talks not found at {self.tedtalks_dir}")
            return samples

        # Find audio files (common formats)
        audio_extensions = ["*.mp3", "*.wav", "*.m4a", "*.flac"]
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(list(self.tedtalks_dir.rglob(ext)))
        
        audio_files = audio_files[:limit]
        
        for audio_path in audio_files:
            # Look for corresponding transcript
            transcript_path = audio_path.with_suffix(".txt")
            
            if transcript_path.exists():
                with open(transcript_path, "r", encoding="utf-8") as f:
                    transcript = f.read().strip()
                samples.append((str(audio_path), transcript))
            else:
                # Add without transcript (will be generated)
                samples.append((str(audio_path), None))

        logger.info(f"Found {len(samples)} TED Talk samples")
        return samples

    def get_all_samples(
        self, librispeech_limit: int = 100, tedtalks_limit: int = 50
    ) -> dict:
        """
        Get samples from both datasets.

        Args:
            librispeech_limit (int): Max LibriSpeech samples
            tedtalks_limit (int): Max TED Talk samples

        Returns:
            dict: Dictionary with both datasets
        """
        return {
            "librispeech": self.get_librispeech_samples(limit=librispeech_limit),
            "tedtalks": self.get_tedtalks_samples(limit=tedtalks_limit),
        }
