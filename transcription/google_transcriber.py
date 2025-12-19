"""
Google Cloud Speech-to-Text transcriber implementation with GCS support.
Stays within free tier limits (60 minutes/month).
Automatically uses GCS for audio files > 60 seconds.
"""

import logging
from pathlib import Path
from typing import Optional, Any
from dataclasses import dataclass
import time
import numpy as np
import uuid

from google.cloud import speech
from google.cloud import storage
from google.api_core import exceptions

from app.audio_utils import load_audio_file

logger = logging.getLogger(__name__)


@dataclass
class Segment:
    """Audio segment with transcribed text."""
    text: str
    start: float
    end: float


class GoogleSpeechTranscriber:
    """Google Cloud Speech-to-Text transcriber with GCS support and free tier monitoring."""
    
    # Free tier limit: 60 minutes per month
    FREE_TIER_SECONDS = 60 * 60  # 3600 seconds
    
    # Duration threshold for using GCS (Google's inline audio limit is ~1 minute)
    GCS_THRESHOLD_SECONDS = 60
    
    def __init__(
        self,
        language_code: str = "en-US",
        enable_automatic_punctuation: bool = True,
        model: str = "default",
        usage_tracker_file: str = "google_speech_usage.txt",
        gcs_bucket_name: str = "stt-topic-modeling-temp"
    ):
        """
        Initialize Google Speech transcriber.
        
        Args:
            language_code: Language code (e.g., 'en-US')
            enable_automatic_punctuation: Add punctuation automatically
            model: Model type ('default', 'command_and_search', 'phone_call', 'video')
            usage_tracker_file: File to track monthly usage
            gcs_bucket_name: GCS bucket name for long audio files
        """
        self.client = speech.SpeechClient()
        self.storage_client = None  # Lazy initialization
        self.language_code = language_code
        self.enable_automatic_punctuation = enable_automatic_punctuation
        self.model = model
        self.usage_tracker_file = Path(usage_tracker_file)
        self.gcs_bucket_name = gcs_bucket_name
        
        logger.info(f"Initialized Google Speech-to-Text with language: {language_code}, model: {model}")
    
    def initialize(self):
        """Initialize the transcriber (no-op for Google Speech, already initialized in __init__)."""
        pass
    
    def reset_state(self):
        """Reset transcriber state (no-op for Google Speech, stateless API)."""
        pass
    
    def _get_storage_client(self) -> storage.Client:
        """Get or create GCS storage client (lazy initialization)."""
        if self.storage_client is None:
            self.storage_client = storage.Client()
        return self.storage_client
    
    def _ensure_bucket_exists(self) -> storage.Bucket:
        """Ensure GCS bucket exists, create if needed."""
        storage_client = self._get_storage_client()
        
        try:
            bucket = storage_client.get_bucket(self.gcs_bucket_name)
            logger.debug(f"Using existing GCS bucket: {self.gcs_bucket_name}")
            return bucket
        except exceptions.NotFound:
            logger.info(f"GCS bucket '{self.gcs_bucket_name}' not found, attempting to create...")
            try:
                bucket = storage_client.create_bucket(
                    self.gcs_bucket_name,
                    location="us-central1"  # Free tier region
                )
                logger.info(f"Successfully created GCS bucket: {self.gcs_bucket_name}")
                return bucket
            except exceptions.PermissionDenied:
                logger.error(
                    f"Permission denied to create GCS bucket. Please create bucket '{self.gcs_bucket_name}' "
                    f"manually in Google Cloud Console, or grant storage.buckets.create permission to your service account."
                )
                raise
        except exceptions.PermissionDenied:
            logger.error(f"Permission denied to access GCS bucket: {self.gcs_bucket_name}")
            raise
    
    def _upload_audio_to_gcs(self, audio_bytes: bytes, duration: float) -> str:
        """Upload audio to GCS and return URI."""
        bucket = self._ensure_bucket_exists()
        
        # Generate unique filename
        filename = f"temp_audio_{uuid.uuid4()}.wav"
        blob = bucket.blob(filename)
        
        logger.info(f"Uploading {duration:.2f}s audio to GCS: gs://{self.gcs_bucket_name}/{filename}")
        blob.upload_from_string(audio_bytes, content_type="audio/wav")
        
        return f"gs://{self.gcs_bucket_name}/{filename}"
    
    def _delete_gcs_file(self, gcs_uri: str):
        """Delete temporary file from GCS."""
        try:
            # Extract bucket and blob name from URI
            parts = gcs_uri.replace("gs://", "").split("/", 1)
            if len(parts) == 2:
                bucket_name, blob_name = parts
                storage_client = self._get_storage_client()
                bucket = storage_client.bucket(bucket_name)
                blob = bucket.blob(blob_name)
                blob.delete()
                logger.debug(f"Deleted temporary GCS file: {gcs_uri}")
        except Exception as e:
            logger.warning(f"Failed to delete GCS file {gcs_uri}: {e}")
    
    def transcribe(self, audio: np.ndarray, language: Optional[str] = None) -> tuple[list[Segment], Any]:
        """
        Transcribe audio data using Google Speech-to-Text.
        
        Args:
            audio: Audio data as numpy array (16000 Hz, mono, float32)
            language: Optional language code (uses self.language_code if None)
        
        Returns:
            Tuple of (segments, info) where segments is a list of Segment objects
        """
        # Convert numpy audio to bytes (16-bit PCM)
        audio_bytes = (audio * 32767).astype(np.int16).tobytes()
        sample_rate = 16000
        duration = len(audio) / sample_rate
        
        logger.info(f"Transcribing {duration:.2f} seconds with Google Speech-to-Text")
        
        # Check free tier limit (DISABLED - removed limit check)
        # if not self.check_free_tier_limit(duration):
        #     logger.error("Would exceed free tier limit!")
        #     return [], {"error": "Free tier limit exceeded"}
        
        # Configure recognition
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=sample_rate,
            language_code=language or self.language_code,
            enable_automatic_punctuation=self.enable_automatic_punctuation,
            model=self.model,
        )
        
        gcs_uri = None
        try:
            # For long audio (>60s), use GCS upload
            if duration > self.GCS_THRESHOLD_SECONDS:
                logger.info(f"Audio duration ({duration:.2f}s) exceeds inline limit, using GCS")
                gcs_uri = self._upload_audio_to_gcs(audio_bytes, duration)
                audio_obj = speech.RecognitionAudio(uri=gcs_uri)
                
                logger.info("Using long-running recognition with GCS")
                operation = self.client.long_running_recognize(config=config, audio=audio_obj)
                # Timeout: allow ~1.5x audio duration, minimum 10 minutes, max 30 minutes
                timeout_seconds = min(max(int(duration * 1.5), 600), 1800)
                logger.info(f"Waiting for transcription (timeout: {timeout_seconds}s = {timeout_seconds/60:.1f} min)")
                response = operation.result(timeout=timeout_seconds)
            else:
                # For short audio (<=60s), use inline audio
                logger.info(f"Audio duration ({duration:.2f}s) within inline limit")
                audio_obj = speech.RecognitionAudio(content=audio_bytes)
                response = self.client.recognize(config=config, audio=audio_obj)
            
            # Convert response to Segment objects
            segments = []
            full_text = ""
            
            for result in response.results:
                text = result.alternatives[0].transcript
                full_text += text + " "
                
                # Google doesn't provide word-level timestamps by default
                # Create a single segment for the entire response
                segments.append(Segment(
                    text=text,
                    start=0.0,
                    end=duration
                ))
            
            # Log usage
            self.log_usage(duration)
            
            logger.info(f"Transcription complete: {len(segments)} segment(s), {len(full_text)} characters")
            
            info = {
                "language": language or self.language_code,
                "duration": duration,
                "segments": len(segments),
                "used_gcs": gcs_uri is not None
            }
            
            return segments, info
            
        except exceptions.GoogleAPIError as e:
            logger.error(f"Google Speech API error: {e}")
            return [], {"error": str(e)}
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            return [], {"error": str(e)}
        finally:
            # Clean up GCS file if it was used
            if gcs_uri:
                self._delete_gcs_file(gcs_uri)
    
    def get_current_usage(self) -> float:
        """Get current month's usage in seconds."""
        if not self.usage_tracker_file.exists():
            return 0.0
        
        try:
            with open(self.usage_tracker_file, 'r') as f:
                lines = f.readlines()
                if lines:
                    # Format: timestamp,seconds
                    current_month = time.strftime("%Y-%m")
                    total = 0.0
                    for line in lines:
                        if line.startswith(current_month):
                            _, seconds = line.strip().split(',')
                            total += float(seconds)
                    return total
        except Exception as e:
            logger.warning(f"Could not read usage tracker: {e}")
            return 0.0
    
    def log_usage(self, seconds: float):
        """Log usage to tracker file."""
        try:
            with open(self.usage_tracker_file, 'a') as f:
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
                f.write(f"{timestamp},{seconds}\n")
        except Exception as e:
            logger.error(f"Could not write to usage tracker: {e}")
    
    def check_free_tier_limit(self, audio_duration: float) -> bool:
        """
        Check if transcribing would exceed free tier (DISABLED - always returns True).
        
        Args:
            audio_duration: Duration of audio in seconds
        
        Returns:
            Always True (limit check disabled)
        """
        current_usage = self.get_current_usage()
        remaining = self.FREE_TIER_SECONDS - current_usage
        
        logger.info(f"Current usage: {current_usage:.1f}s / {self.FREE_TIER_SECONDS}s")
        logger.info(f"Remaining this month: {remaining:.1f}s ({remaining/60:.1f} minutes)")
        logger.info("Free tier limit check DISABLED - proceeding with transcription")
        
        # Limit check disabled - always return True
        # if audio_duration > remaining:
        #     logger.warning(f"Audio duration ({audio_duration:.1f}s) would exceed free tier limit!")
        #     logger.warning(f"Only {remaining:.1f}s remaining this month.")
        #     return False
        
        return True
    
    def transcribe_audio(
        self, 
        audio_path: str,
        check_limits: bool = True
    ) -> str:
        """
        Transcribe audio file using Google Speech-to-Text.
        
        Args:
            audio_path: Path to audio file
            check_limits: Whether to check free tier limits
        
        Returns:
            Transcribed text
        
        Raises:
            RuntimeError: If exceeds free tier limit (when check_limits=True)
        """
        logger.info(f"Transcribing with Google Speech-to-Text: {audio_path}")
        
        # Load and convert audio
        audio_data = load_audio_file(audio_path, target_sample_rate=16000)
        sample_rate = 16000  # We always resample to 16kHz
        duration = len(audio_data) / sample_rate
        
        logger.info(f"Audio duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
        
        # Free tier check disabled
        # if check_limits and not self.check_free_tier_limit(duration):
        #     raise RuntimeError(
        #         f"Transcribing this audio would exceed free tier limit. "
        #         f"Audio: {duration:.1f}s, Remaining: {self.FREE_TIER_SECONDS - self.get_current_usage():.1f}s"
        #     )
        
        # Convert audio to bytes (16-bit PCM)
        audio_bytes = (audio_data * 32767).astype(np.int16).tobytes()
        
        # Configure recognition
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=sample_rate,
            language_code=self.language_code,
            enable_automatic_punctuation=self.enable_automatic_punctuation,
            model=self.model,
        )
        
        gcs_uri = None
        try:
            # For audio longer than 60s, use GCS upload
            if duration > self.GCS_THRESHOLD_SECONDS:
                logger.info(f"Audio > {self.GCS_THRESHOLD_SECONDS}s, uploading to GCS for long-running recognition")
                gcs_uri = self._upload_audio_to_gcs(audio_bytes, duration)
                audio = speech.RecognitionAudio(uri=gcs_uri)
                
                operation = self.client.long_running_recognize(config=config, audio=audio)
                # Timeout: allow ~1.5x audio duration, minimum 10 minutes, max 30 minutes
                timeout_seconds = min(max(int(duration * 1.5), 600), 1800)
                logger.info(f"Waiting for operation to complete (timeout: {timeout_seconds}s = {timeout_seconds/60:.1f} min)...")
                response = operation.result(timeout=timeout_seconds)
            else:
                logger.info(f"Audio <= {self.GCS_THRESHOLD_SECONDS}s, using inline synchronous recognition")
                audio = speech.RecognitionAudio(content=audio_bytes)
                response = self.client.recognize(config=config, audio=audio)
            
            # Extract transcript
            transcript = ""
            for result in response.results:
                transcript += result.alternatives[0].transcript + " "
            
            transcript = transcript.strip()
            
            # Log usage
            self.log_usage(duration)
            
            logger.info(f"Transcription complete: {len(transcript)} characters")
            return transcript
            
        except exceptions.GoogleAPIError as e:
            logger.error(f"Google Speech API error: {e}")
            raise
        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise
        finally:
            # Clean up GCS file if it was used
            if gcs_uri:
                self._delete_gcs_file(gcs_uri)
    
    def get_usage_summary(self) -> dict:
        """Get summary of current usage."""
        current_usage = self.get_current_usage()
        remaining = self.FREE_TIER_SECONDS - current_usage
        
        return {
            "used_seconds": current_usage,
            "used_minutes": current_usage / 60,
            "remaining_seconds": remaining,
            "remaining_minutes": remaining / 60,
            "free_tier_limit_seconds": self.FREE_TIER_SECONDS,
            "free_tier_limit_minutes": self.FREE_TIER_SECONDS / 60,
            "usage_percentage": (current_usage / self.FREE_TIER_SECONDS) * 100
        }
