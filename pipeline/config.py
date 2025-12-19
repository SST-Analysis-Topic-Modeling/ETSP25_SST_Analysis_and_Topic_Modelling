"""Configuration management for the STT topic modeling pipeline."""

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TranscriberConfig:
    """Configuration for the speech transcriber."""
    
    transcriber_type: str = "whisper"  # "whisper" or "google"
    model_size: str = "small.en"
    device: str | None = None  # None = auto-detect (uses CUDA if available)
    compute_type: str | None = None  # None = auto-select based on device
    vad_filter: bool = True
    vad_parameters: dict[str, Any] | None = None
    buffer_duration: float = 2.0
    overlap_duration: float = 0.1
    sample_rate: int = 16000
    
    # Google Speech-to-Text settings
    google_language_code: str = "en-US"
    google_model: str = "default"  # default, command_and_search, phone_call, video


@dataclass
class PreprocessingConfig:
    """Configuration for text preprocessing."""
    
    chunker_type: str = "spacy"  # "spacy" or "character"
    chunk_size: int = 100  # Smaller chunks for better topic detection
    chunk_overlap: int = 20
    min_chunk_length: int = 20


@dataclass
class TopicModelConfig:
    """Configuration for topic modeling."""
    
    model_type: str = "bertopic"  # "bertopic" or "lda"
    
    # BERTopic-specific
    embedding_model: str = "all-MiniLM-L6-v2"
    nr_topics: int | str = "auto"
    min_topic_size: int = 2  # Minimum 2 required by HDBSCAN clustering
    diversity: float = 0.5  # Diversity for MMR (0=similar, 1=diverse)
    n_gram_range: tuple[int, int] = (1, 2)  # Use unigrams and bigrams
    
    # LDA-specific
    num_topics: int = 10
    alpha: str | float = "auto"
    eta: str | float = "auto"
    passes: int = 10
    iterations: int = 100
    
    # Common parameters
    language: str = "english"
    calculate_probabilities: bool = True
    top_n_words: int = 10
    random_state: int = 42


@dataclass
class PipelineConfig:
    """Complete pipeline configuration."""
    
    transcriber: TranscriberConfig = field(default_factory=TranscriberConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    topic_model: TopicModelConfig = field(default_factory=TopicModelConfig)
    
    # Output settings
    output_dir: str = "output"
    save_transcripts: bool = True
    save_topics: bool = True
    visualize_topics: bool = True
