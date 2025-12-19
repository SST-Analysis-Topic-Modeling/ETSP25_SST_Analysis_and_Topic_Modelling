"""Main pipeline for speech transcription and topic modeling."""

import logging
import os
import sys
from pathlib import Path
from typing import Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.audio_utils import load_audio_file
from pipeline.config import PipelineConfig
from preprocessing.spacy_sentence_chunker import SpacySentenceChunker
from preprocessing.character_text_chunker import CharacterTextChunker
from topic_modeling.bertopic_model import BERTopicModel
from transcription.faster_whisper_transcriber import FasterWhisperTranscriber
from transcription.google_transcriber import GoogleSpeechTranscriber


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


class STTTopicPipeline:
    """End-to-end pipeline for speech-to-text and topic modeling."""

    def __init__(self, config: PipelineConfig | None = None):
        """
        Initialize the pipeline with configuration.

        Args:
            config (PipelineConfig | None): Pipeline configuration
        """
        self.config = config or PipelineConfig()
        
        # Initialize components
        logger.info("Initializing pipeline components...")
        
        # Transcriber - Google Speech or Whisper
        if self.config.transcriber.transcriber_type == "google":
            try:
                self.transcriber = GoogleSpeechTranscriber(
                    language_code=self.config.transcriber.google_language_code,
                    model=self.config.transcriber.google_model
                )
            except Exception as e:
                logger.warning(f"Could not initialize Google Speech: {e}")
                logger.warning("Falling back to Whisper")
                self.transcriber = FasterWhisperTranscriber(
                    model_size_or_path=self.config.transcriber.model_size,
                    device=self.config.transcriber.device,
                    compute_type=self.config.transcriber.compute_type,
                    vad_filter=self.config.transcriber.vad_filter,
                    vad_parameters=self.config.transcriber.vad_parameters,
                    buffer_duration=self.config.transcriber.buffer_duration,
                    overlap_duration=self.config.transcriber.overlap_duration,
                    sample_rate=self.config.transcriber.sample_rate,
                )
        else:
            self.transcriber = FasterWhisperTranscriber(
                model_size_or_path=self.config.transcriber.model_size,
                device=self.config.transcriber.device,
                compute_type=self.config.transcriber.compute_type,
                vad_filter=self.config.transcriber.vad_filter,
                vad_parameters=self.config.transcriber.vad_parameters,
                buffer_duration=self.config.transcriber.buffer_duration,
                overlap_duration=self.config.transcriber.overlap_duration,
                sample_rate=self.config.transcriber.sample_rate,
            )
        
        # Text chunker
        if self.config.preprocessing.chunker_type == "spacy":
            self.chunker = SpacySentenceChunker()
        else:
            self.chunker = CharacterTextChunker(
                chunk_size=self.config.preprocessing.chunk_size,
                chunk_overlap=self.config.preprocessing.chunk_overlap,
            )
        
        # Topic model
        self.topic_model = BERTopicModel(
            embedding_model_name=self.config.topic_model.embedding_model,
            nr_topics=self.config.topic_model.nr_topics,
            min_topic_size=self.config.topic_model.min_topic_size,
            language=self.config.topic_model.language,
            calculate_probabilities=self.config.topic_model.calculate_probabilities,
            top_n_words=self.config.topic_model.top_n_words,
            n_gram_range=self.config.topic_model.n_gram_range,
            diversity=self.config.topic_model.diversity,
        )
        
        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info("Pipeline initialized successfully")

    def transcribe_audio(self, audio_path: str) -> str:
        """
        Transcribe an audio file to text.

        Args:
            audio_path (str): Path to the audio file

        Returns:
            str: Transcribed text
        """
        logger.info(f"Transcribing audio: {audio_path}")
        
        # Initialize transcriber
        self.transcriber.initialize()
        self.transcriber.reset_state()
        
        # Load audio file
        audio = load_audio_file(audio_path, target_sample_rate=self.config.transcriber.sample_rate)
        
        # Transcribe
        segments, info = self.transcriber.transcribe(audio)
        
        # Combine segments into full text
        full_text = " ".join([segment.text for segment in segments])
        
        logger.info(f"Transcription completed: {len(segments)} segments")
        
        return full_text

    def preprocess_text(self, text: str) -> list[str]:
        """
        Preprocess text by chunking.

        Args:
            text (str): Input text

        Returns:
            list[str]: List of text chunks
        """
        logger.info("Preprocessing text...")
        
        chunks = self.chunker.chunk_text(text)
        
        # Filter out very short chunks
        min_length = self.config.preprocessing.min_chunk_length
        chunks = [c for c in chunks if len(c) >= min_length]
        
        logger.info(f"Created {len(chunks)} text chunks")
        
        return chunks

    def extract_topics(self, documents: list[str]) -> dict[str, Any]:
        """
        Extract topics from documents.

        Args:
            documents (list[str]): List of text documents

        Returns:
            dict[str, Any]: Dictionary containing topics and metadata
        """
        logger.info("Extracting topics...")
        
        # Check minimum document count
        min_required = max(self.config.topic_model.min_topic_size * 2, 5)
        if len(documents) < min_required:
            logger.warning(
                f"Only {len(documents)} chunks available. "
                f"Need at least {min_required} for reliable topic modeling. "
                "Using simple keyword extraction instead."
            )
            # Return simple keyword-based topics
            return self._extract_simple_topics(documents)
        
        try:
            # Fit the model
            self.topic_model.fit(documents)
            
            # Get topic assignments
            topic_assignments = self.topic_model.transform(documents)
            
            # Get topic information
            topics = self.topic_model.get_topics()
            topic_info = self.topic_model.get_topic_info()
            
            logger.info(f"Extracted {len(topics)} topics")
            
            return {
                "topics": topics,
                "topic_info": topic_info,
                "assignments": topic_assignments,
            }
        except Exception as e:
            logger.error(f"Topic modeling failed: {e}")
            logger.info("Falling back to simple topic extraction")
            return self._extract_simple_topics(documents)
    
    def _extract_simple_topics(self, documents: list[str]) -> dict[str, Any]:
        """
        Extract simple topics when full topic modeling isn't possible.
        
        Args:
            documents (list[str]): List of text documents
            
        Returns:
            dict[str, Any]: Dictionary containing simple topics
        """
        from collections import Counter
        import re
        
        # Simple word frequency analysis
        all_words = []
        for doc in documents:
            # Simple tokenization and cleaning
            words = re.findall(r'\b[a-z]{4,}\b', doc.lower())
            # Filter common stopwords
            stopwords = {'this', 'that', 'with', 'from', 'have', 'been', 'were', 'will', 'your', 'their', 'what', 'when', 'where', 'which', 'there'}
            words = [w for w in words if w not in stopwords]
            all_words.extend(words)
        
        # Get most common words
        word_counts = Counter(all_words)
        common_words = word_counts.most_common(20)
        
        # Create a simple topic structure
        topics = {
            0: [(word, count / len(all_words)) for word, count in common_words]
        }
        
        # Create simple topic info
        import pandas as pd
        topic_info = pd.DataFrame({
            'Topic': [0],
            'Count': [len(documents)],
            'Representation': [', '.join([w for w, _ in common_words[:10]])]
        })
        
        assignments = [(0, 1.0) for _ in documents]
        
        return {
            "topics": topics,
            "topic_info": topic_info,
            "assignments": assignments,
        }

    def run(
        self,
        audio_path: str,
        save_results: bool = True,
    ) -> dict[str, Any]:
        """
        Run the complete pipeline on an audio file.

        Args:
            audio_path (str): Path to the audio file
            save_results (bool): Whether to save results to disk

        Returns:
            dict[str, Any]: Pipeline results
        """
        logger.info(f"Running pipeline on: {audio_path}")
        
        # Step 1: Transcribe audio
        transcript = self.transcribe_audio(audio_path)
        
        # Step 2: Preprocess text
        chunks = self.preprocess_text(transcript)
        
        # Step 3: Extract topics
        topic_results = self.extract_topics(chunks)
        
        # Compile results
        results = {
            "audio_path": audio_path,
            "transcript": transcript,
            "chunks": chunks,
            "topics": topic_results["topics"],
            "topic_info": topic_results["topic_info"],
            "topic_assignments": topic_results["assignments"],
        }
        
        # Save results
        if save_results:
            self._save_results(audio_path, results)
        
        logger.info("Pipeline completed successfully")
        
        return results

    def run_batch(
        self,
        audio_paths: list[str],
        save_results: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Run the pipeline on multiple audio files.

        Args:
            audio_paths (list[str]): List of paths to audio files
            save_results (bool): Whether to save results to disk

        Returns:
            list[dict[str, Any]]: List of pipeline results
        """
        logger.info(f"Running batch pipeline on {len(audio_paths)} files")
        
        all_results = []
        all_chunks = []
        
        # Transcribe and preprocess all files
        for audio_path in audio_paths:
            transcript = self.transcribe_audio(audio_path)
            chunks = self.preprocess_text(transcript)
            all_chunks.extend(chunks)
            all_results.append({
                "audio_path": audio_path,
                "transcript": transcript,
                "chunks": chunks,
            })
        
        # Extract topics from all chunks combined
        logger.info(f"Extracting topics from {len(all_chunks)} total chunks")
        topic_results = self.extract_topics(all_chunks)
        
        # Add topic information to results
        for result in all_results:
            result["topics"] = topic_results["topics"]
            result["topic_info"] = topic_results["topic_info"]
        
        # Save results
        if save_results:
            for result in all_results:
                self._save_results(result["audio_path"], result)
        
        logger.info("Batch pipeline completed successfully")
        
        return all_results

    def _save_results(self, audio_path: str, results: dict[str, Any]) -> None:
        """Save pipeline results to disk."""
        base_name = Path(audio_path).stem
        output_dir = Path(self.config.output_dir)
        
        # Save transcript
        if self.config.save_transcripts:
            transcript_path = output_dir / f"{base_name}_transcript.txt"
            with open(transcript_path, "w", encoding="utf-8") as f:
                f.write(results["transcript"])
            logger.info(f"Saved transcript to {transcript_path}")
        
        # Save topics
        if self.config.save_topics:
            import pandas as pd
            
            topic_info_path = output_dir / f"{base_name}_topics.csv"
            if isinstance(results["topic_info"], pd.DataFrame):
                results["topic_info"].to_csv(topic_info_path, index=False)
                logger.info(f"Saved topics to {topic_info_path}")
        
        # Save visualization
        if self.config.visualize_topics:
            try:
                fig = self.topic_model.visualize_topics()
                viz_path = output_dir / f"{base_name}_topic_visualization.html"
                fig.write_html(str(viz_path))
                logger.info(f"Saved visualization to {viz_path}")
            except Exception as e:
                logger.warning(f"Could not save visualization: {e}")


def main():
    """Main entry point for running the pipeline."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Speech-to-Text Topic Modeling Pipeline"
    )
    parser.add_argument(
        "audio_paths",
        nargs="+",
        help="Path(s) to audio file(s) to process",
    )
    parser.add_argument(
        "--model-size",
        default="small.en",
        help="Whisper model size (default: small.en)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Output directory for results (default: output)",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Don't save results to disk",
    )
    
    args = parser.parse_args()
    
    # Create config
    config = PipelineConfig()
    config.transcriber.model_size = args.model_size
    config.output_dir = args.output_dir
    
    # Initialize pipeline
    pipeline = STTTopicPipeline(config)
    
    # Run pipeline
    if len(args.audio_paths) == 1:
        results = pipeline.run(
            args.audio_paths[0],
            save_results=not args.no_save,
        )
        print("\n=== Results ===")
        print(f"Transcript length: {len(results['transcript'])} characters")
        print(f"Number of chunks: {len(results['chunks'])}")
        print(f"Number of topics: {len(results['topics'])}")
    else:
        results = pipeline.run_batch(
            args.audio_paths,
            save_results=not args.no_save,
        )
        print("\n=== Batch Results ===")
        print(f"Processed {len(results)} files")


if __name__ == "__main__":
    main()
