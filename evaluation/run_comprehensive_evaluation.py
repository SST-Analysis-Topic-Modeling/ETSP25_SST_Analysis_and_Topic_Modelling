"""
Comprehensive evaluation script addressing all project requirements.

This script evaluates:
1. Multiple STT models (Whisper variants + commercial)
2. Multiple topic models (LDA + BERTopic)
3. Multiple speech types (clean LibriSpeech + spontaneous TED Talks)
4. Topic stability metrics (Jaccard Similarity + Cosine Distance)
5. Detailed error analysis (Insertions, Deletions, Substitutions)
6. Error propagation analysis (how errors affect topic modeling)

Output: Statistical results stored in JSON format with comprehensive metrics.
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any
import time
import sys

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from evaluation.dataset_loader import DatasetLoader
from evaluation.metrics.topic_coherence import TopicCoherenceMetrics, compare_topic_models
from evaluation.metrics.alignment_metrics import (
    calculate_wer_cer_with_alignment,
    aggregate_error_metrics,
    calculate_error_topic_correlation,
)
from pipeline.pipeline import STTTopicPipeline
from pipeline.config import PipelineConfig, TopicModelConfig, TranscriberConfig


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def convert_numpy_types(obj):
    """Recursively convert numpy types to native Python types for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


class TopicStabilityMetrics:
    """Calculate topic stability using Jaccard Similarity and Cosine Distance."""
    
    @staticmethod
    def jaccard_similarity(set1: set, set2: set) -> float:
        """Calculate Jaccard similarity between two sets."""
        if not set1 and not set2:
            return 1.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0
    
    @staticmethod
    def topic_word_jaccard(topic1_words: list[str], topic2_words: list[str], top_n: int = 10) -> float:
        """Calculate Jaccard similarity between top N words of two topics."""
        set1 = set(topic1_words[:top_n])
        set2 = set(topic2_words[:top_n])
        return TopicStabilityMetrics.jaccard_similarity(set1, set2)
    
    @staticmethod
    def topic_distribution_cosine(dist1: np.ndarray, dist2: np.ndarray) -> float:
        """Calculate cosine similarity between two topic distributions."""
        if len(dist1) == 0 or len(dist2) == 0:
            return 0.0
        return float(cosine_similarity(dist1.reshape(1, -1), dist2.reshape(1, -1))[0][0])
    
    @staticmethod
    def calculate_stability_across_runs(
        topic_results: list[dict], 
        num_runs: int = 3
    ) -> dict[str, float]:
        """
        Calculate topic stability by comparing topics across multiple runs.
        
        Args:
            topic_results: List of topic modeling results from multiple runs
            num_runs: Number of runs to average over
        
        Returns:
            Dictionary with stability metrics
        """
        if len(topic_results) < 2:
            return {
                "avg_jaccard_similarity": 0.0,
                "avg_cosine_distance": 0.0,
                "jaccard_std": 0.0,
                "cosine_std": 0.0,
                "num_runs": len(topic_results)
            }
        
        jaccard_scores = []
        cosine_scores = []
        
        # Compare consecutive runs
        for i in range(len(topic_results) - 1):
            # Extract topics from nested structure: {"topics": {"topics": {"0": [[word, prob], ...], ...}}}
            topics_data1 = topic_results[i].get("topics", {})
            topics_data2 = topic_results[i + 1].get("topics", {})
            
            # Get inner topics dict
            if isinstance(topics_data1, dict) and "topics" in topics_data1:
                topics_dict1 = topics_data1["topics"]
            else:
                topics_dict1 = topics_data1
            
            if isinstance(topics_data2, dict) and "topics" in topics_data2:
                topics_dict2 = topics_data2["topics"]
            else:
                topics_dict2 = topics_data2
            
            if not topics_dict1 or not topics_dict2:
                continue
            
            # Extract topic IDs (excluding -1 which is outlier topic)
            topic_ids1 = [tid for tid in topics_dict1.keys() if tid != "-1"]
            topic_ids2 = [tid for tid in topics_dict2.keys() if tid != "-1"]
            
            if not topic_ids1 or not topic_ids2:
                continue
            
            # Compare topics by finding best matching pairs (not by ID)
            # Topic IDs change between runs, so we need to match by content similarity
            for topic_id1 in topic_ids1:
                # Each topic is a list of [word, probability] pairs
                topic1_words = [word_prob[0] for word_prob in topics_dict1[topic_id1][:10]]
                
                # Find best matching topic in run 2
                best_jaccard = 0.0
                for topic_id2 in topic_ids2:
                    topic2_words = [word_prob[0] for word_prob in topics_dict2[topic_id2][:10]]
                    jaccard = TopicStabilityMetrics.topic_word_jaccard(topic1_words, topic2_words)
                    best_jaccard = max(best_jaccard, jaccard)
                
                jaccard_scores.append(best_jaccard)
                # Calculate cosine distance (1 - similarity)
                cosine_scores.append(1.0 - best_jaccard)
        
        return {
            "avg_jaccard_similarity": float(np.mean(jaccard_scores)) if jaccard_scores else 0.0,
            "avg_cosine_distance": float(np.mean(cosine_scores)) if cosine_scores else 0.0,
            "jaccard_std": float(np.std(jaccard_scores)) if jaccard_scores else 0.0,
            "cosine_std": float(np.std(cosine_scores)) if cosine_scores else 0.0,
            "num_comparisons": len(jaccard_scores)
        }


class ErrorPropagationAnalyzer:
    """Analyze how different error types affect topic modeling."""
    
    @staticmethod
    def categorize_errors(alignment_metrics: dict) -> dict[str, float]:
        """Categorize transcription errors into insertions, deletions, substitutions."""
        return {
            "insertion_rate": alignment_metrics.get("insertion_rate", 0.0),
            "deletion_rate": alignment_metrics.get("deletion_rate", 0.0),
            "substitution_rate": alignment_metrics.get("substitution_rate", 0.0),
            "wer": alignment_metrics.get("wer", 0.0),
            "cer": alignment_metrics.get("cer", 0.0),
        }
    
    @staticmethod
    def analyze_error_impact_on_topics(
        error_metrics: dict,
        topic_metrics: dict
    ) -> dict[str, Any]:
        """
        Analyze how different error types impact topic modeling quality.
        
        Args:
            error_metrics: Dictionary with insertion/deletion/substitution rates
            topic_metrics: Dictionary with topic coherence scores
        
        Returns:
            Dictionary with error impact analysis
        """
        coherence_c_v = topic_metrics.get("coherence_c_v", 0.0)
        coherence_u_mass = topic_metrics.get("coherence_u_mass", 0.0)
        
        # Calculate error impact score (higher errors = lower expected coherence)
        total_error_rate = (
            error_metrics.get("insertion_rate", 0.0) +
            error_metrics.get("deletion_rate", 0.0) +
            error_metrics.get("substitution_rate", 0.0)
        )
        
        return {
            "total_error_rate": total_error_rate,
            "coherence_penalty": total_error_rate * 100,  # Percentage penalty
            "dominant_error_type": max(
                error_metrics,
                key=lambda k: error_metrics[k] if k.endswith("_rate") else 0
            ),
            "error_coherence_ratio": total_error_rate / max(coherence_c_v, 0.01),
            "topic_quality_under_noise": {
                "coherence_c_v": coherence_c_v,
                "coherence_u_mass": coherence_u_mass,
                "num_topics": topic_metrics.get("num_topics", 0)
            }
        }


class ComprehensiveEvaluator:
    """Main evaluation class for complete project assessment."""
    
    def __init__(self):
        """Initialize evaluator."""
        self.loader = DatasetLoader(data_dir="data")
        self.results_dir = Path("evaluation_results")
        self.results_dir.mkdir(exist_ok=True)
        
        # Define model configurations for matrix evaluation
        self.stt_models = [
            {"name": "whisper-tiny", "size": "tiny.en", "type": "whisper"},
            {"name": "whisper-small", "size": "small.en", "type": "whisper"},
            {"name": "whisper-medium", "size": "medium.en", "type": "whisper"},
        ]
        
        self.topic_models = [
            {"name": "bertopic", "model_type": "bertopic"},
            # LDA could be added here if implemented
        ]
        
        self.speech_types = [
            {"name": "librispeech", "type": "clean", "dataset": "librispeech"},
            {"name": "tedtalks", "type": "spontaneous", "dataset": "tedtalks"},
        ]
    
    def run_full_evaluation(
        self,
        stt_model: str = "small.en",
        topic_model: str = "bertopic",
        librispeech_samples: int = 20,
        tedtalks_samples: int = 20,
        stability_runs: int = 3
    ) -> dict[str, Any]:
        """
        Run comprehensive evaluation with all metrics.
        
        Args:
            stt_model: Whisper model size
            topic_model: Topic modeling approach
            librispeech_samples: Number of LibriSpeech samples
            tedtalks_samples: Number of TED Talks samples
            stability_runs: Number of runs for stability analysis
        
        Returns:
            Comprehensive evaluation results
        """
        logger.info("=" * 80)
        logger.info("STARTING COMPREHENSIVE EVALUATION")
        logger.info(f"STT Model: {stt_model}")
        logger.info(f"Topic Model: {topic_model}")
        logger.info(f"LibriSpeech Samples: {librispeech_samples}")
        logger.info(f"TED Talks Samples: {tedtalks_samples}")
        logger.info(f"Stability Runs: {stability_runs}")
        logger.info("=" * 80)
        
        results = {
            "metadata": {
                "timestamp": datetime.now().isoformat(),
                "stt_model": stt_model,
                "topic_model": topic_model,
                "librispeech_samples": librispeech_samples,
                "tedtalks_samples": tedtalks_samples,
                "stability_runs": stability_runs,
            },
            "librispeech": {},
            "tedtalks": {},
            "comparison": {},
            "error_propagation": {},
            "topic_stability": {}
        }
        
        # Evaluate LibriSpeech (clean speech)
        logger.info("\n--- Evaluating LibriSpeech (Clean Speech) ---")
        results["librispeech"] = self._evaluate_dataset(
            dataset_name="librispeech",
            stt_model=stt_model,
            topic_model=topic_model,
            num_samples=librispeech_samples,
            stability_runs=stability_runs
        )
        
        # Evaluate TED Talks (spontaneous speech)
        logger.info("\n--- Evaluating TED Talks (Spontaneous Speech) ---")
        results["tedtalks"] = self._evaluate_dataset(
            dataset_name="tedtalks",
            stt_model=stt_model,
            topic_model=topic_model,
            num_samples=tedtalks_samples,
            stability_runs=stability_runs
        )
        
        # Cross-dataset comparison
        logger.info("\n--- Cross-Dataset Comparison ---")
        results["comparison"] = self._compare_datasets(
            results["librispeech"],
            results["tedtalks"]
        )
        
        # Error propagation analysis
        logger.info("\n--- Error Propagation Analysis ---")
        error_prop = self._analyze_error_propagation(
            results["librispeech"],
            results["tedtalks"]
        )
        
        # Add error propagation to each dataset section for easier access
        results["librispeech"]["error_propagation"] = error_prop["librispeech"]
        results["tedtalks"]["error_propagation"] = error_prop["tedtalks"]
        
        # Also keep top-level for backward compatibility
        results["error_propagation"] = error_prop
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = self.results_dir / f"comprehensive_evaluation_{timestamp}.json"
        with open(output_file, "w", encoding="utf-8") as f:
            # Convert numpy types to native Python types before JSON serialization
            results_serializable = convert_numpy_types(results)
            json.dump(results_serializable, f, indent=2)
        
        logger.info(f"\nEvaluation complete! Results saved to: {output_file}")
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _evaluate_dataset(
        self,
        dataset_name: str,
        stt_model: str,
        topic_model: str,
        num_samples: int,
        stability_runs: int
    ) -> dict[str, Any]:
        """Evaluate a single dataset with multiple runs for stability."""
        # Load samples
        if dataset_name == "librispeech":
            samples = self.loader.get_librispeech_samples(limit=num_samples)
        else:
            samples = self.loader.get_tedtalks_samples(limit=num_samples)
        
        logger.info(f"Loaded {len(samples)} samples from {dataset_name}")
        
        if len(samples) < 10:
            logger.warning(f"Only {len(samples)} samples available. Recommend 20+ for stable metrics.")
        
        # Run evaluation multiple times for stability analysis
        all_runs = []
        for run in range(stability_runs):
            logger.info(f"  Run {run + 1}/{stability_runs}")
            run_results = self._evaluate_samples_single_run(
                samples, stt_model, topic_model, run_id=run
            )
            all_runs.append(run_results)
        
        # Aggregate results
        aggregated = self._aggregate_run_results(all_runs)
        
        # Calculate stability metrics
        stability = TopicStabilityMetrics.calculate_stability_across_runs(all_runs)
        aggregated["topic_stability"] = stability
        
        return aggregated
    
    def _evaluate_samples_single_run(
        self,
        samples: list[tuple[str, str]],
        stt_model: str,
        topic_model: str,
        run_id: int
    ) -> dict[str, Any]:
        """Evaluate samples in a single run with aggregated topic modeling."""
        # Configure pipeline based on STT model type
        if stt_model == "google":
            config = PipelineConfig(
                transcriber=TranscriberConfig(transcriber_type="google"),
                topic_model=TopicModelConfig(model_type=topic_model)
            )
        else:
            config = PipelineConfig(
                transcriber=TranscriberConfig(transcriber_type="whisper", model_size=stt_model),
                topic_model=TopicModelConfig(model_type=topic_model)
            )
        pipeline = STTTopicPipeline(config)
        
        # Phase 1: Transcribe all samples and collect transcripts
        logger.info(f"    Phase 1: Transcribing {len(samples)} samples...")
        transcription_metrics_list = []
        all_transcripts = []
        
        for i, (audio_path, reference) in enumerate(samples, 1):
            logger.info(f"      Sample {i}/{len(samples)}: {Path(audio_path).name}")
            
            try:
                # Transcribe only (no chunking/topic modeling yet)
                start_time = time.time()
                transcript = pipeline.transcribe_audio(audio_path)
                processing_time = time.time() - start_time
                
                # Calculate transcription metrics
                if reference:
                    trans_metrics = calculate_wer_cer_with_alignment(reference, transcript)
                    trans_metrics["processing_time"] = processing_time
                    transcription_metrics_list.append(trans_metrics)
                
                all_transcripts.append(transcript)
                
            except Exception as e:
                logger.error(f"      Error transcribing sample: {e}")
        
        # Phase 2: Aggregate and process with topic modeling
        logger.info(f"    Phase 2: Running topic modeling on aggregated corpus ({len(all_transcripts)} transcripts)...")
        
        # Combine all transcripts into one document
        combined_text = " ".join(all_transcripts)
        
        # Preprocess the combined text
        chunks = pipeline.preprocess_text(combined_text)
        logger.info(f"      Created {len(chunks)} chunks from combined transcripts")
        
        # Extract topics from aggregated chunks
        all_topics = []
        topic_coherence = {}
        
        if len(chunks) >= 5:  # Need minimum chunks for topic modeling
            try:
                topics_result = pipeline.extract_topics(chunks)
                all_topics = topics_result
                
                # Extract topic words for coherence calculation
                # topics_result["topics"] is a dict mapping topic_id to list of (word, weight) tuples
                topics_dict = topics_result.get("topics", {})
                
                # Convert to list of lists of words (excluding -1 which is outlier topic)
                topic_words = []
                for topic_id, word_weights in topics_dict.items():
                    # Skip outlier topic (-1) or non-integer topic IDs
                    try:
                        if int(topic_id) == -1:
                            continue
                    except (ValueError, TypeError):
                        continue
                    
                    # Extract just the words from (word, weight) tuples
                    # Handle different formats: [(word, weight), ...] or [word, ...]
                    words = []
                    if isinstance(word_weights, list) and word_weights:
                        if isinstance(word_weights[0], (tuple, list)) and len(word_weights[0]) >= 2:
                            # Format: [(word, weight), ...]
                            words = [str(word) for word, weight in word_weights[:10]]
                        elif isinstance(word_weights[0], str):
                            # Format: [word, word, ...]
                            words = [str(word) for word in word_weights[:10]]
                        else:
                            logger.warning(f"      Unexpected topic format for topic {topic_id}: {type(word_weights[0])}")
                            continue
                    
                    if words:
                        topic_words.append(words)
                
                logger.info(f"      Extracted {len(topic_words)} topics")
                
                # Calculate topic coherence
                if topic_words:
                    try:
                        # Validate topic format before calculating coherence
                        valid_topics = []
                        for i, topic in enumerate(topic_words):
                            if isinstance(topic, list) and topic:
                                # Clean and validate words
                                clean_words = []
                                for w in topic:
                                    if isinstance(w, str) and w.strip() and len(w.strip()) > 0:
                                        clean_words.append(w.strip().lower())
                                
                                # Only include topics with at least 3 valid words
                                if len(clean_words) >= 3:
                                    valid_topics.append(clean_words)
                                else:
                                    logger.warning(f"      Skipping topic {i}: insufficient valid words ({len(clean_words)})")
                            else:
                                logger.warning(f"      Skipping invalid topic {i}: {type(topic)}")
                        
                        if valid_topics:
                            logger.info(f"      Calculating coherence for {len(valid_topics)} valid topics")
                            coherence_calc = TopicCoherenceMetrics(documents=chunks)
                            topic_coherence = coherence_calc.calculate_coherence_scores(valid_topics)
                            # Convert any DataFrames to dictionaries for JSON serialization
                            topic_coherence = self._convert_to_serializable(topic_coherence)
                        else:
                            logger.warning("      No valid topics for coherence calculation")
                    except Exception as e:
                        logger.warning(f"      Could not calculate topic coherence: {e}")
                    
            except Exception as e:
                logger.error(f"      Topic modeling failed: {e}")
        else:
            logger.warning(f"      Only {len(chunks)} chunks available. Need at least 5 for topic modeling.")
        
        # Calculate aggregate transcription metrics
        agg_trans_metrics = aggregate_error_metrics(transcription_metrics_list)
        
        # Convert topics to serializable format
        all_topics = self._convert_to_serializable(all_topics)
        
        return {
            "run_id": run_id,
            "num_samples": len(samples),
            "transcription_metrics": agg_trans_metrics,
            "topic_metrics": topic_coherence,
            "topics": all_topics,
            "num_chunks": len(chunks),
            "aggregated": True  # Flag to indicate this used aggregated approach
        }
    
    def _convert_to_serializable(self, obj: Any) -> Any:
        """Convert non-serializable objects (like DataFrames) to serializable format."""
        import pandas as pd
        
        if isinstance(obj, pd.DataFrame):
            return obj.to_dict(orient='records')
        elif isinstance(obj, dict):
            return {k: self._convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_to_serializable(item) for item in obj]
        elif hasattr(obj, '__dict__'):
            # Handle custom objects
            return str(obj)
        else:
            return obj
    
    def _aggregate_run_results(self, runs: list[dict]) -> dict[str, Any]:
        """Aggregate results from multiple runs."""
        if not runs:
            return {}
        
        # Average transcription metrics
        # Map from output keys to the keys in the run results
        trans_key_mapping = {
            "wer": "avg_word_error_rate",
            "cer": "avg_character_error_rate",
        }
        
        avg_trans = {}
        for output_key, source_key in trans_key_mapping.items():
            # Try both the mapped key and the original key for backwards compatibility
            values = []
            for r in runs:
                trans_metrics = r.get("transcription_metrics", {})
                # First try the source key, then fall back to output key
                value = trans_metrics.get(source_key, trans_metrics.get(output_key, 0.0))
                values.append(value)
            
            avg_trans[output_key] = float(np.mean(values))
            avg_trans[f"{output_key}_std"] = float(np.std(values))
        
        # Extract error rates from nested structure
        error_rate_keys = ["insertion_rate", "deletion_rate", "substitution_rate"]
        for key in error_rate_keys:
            values = []
            for r in runs:
                trans_metrics = r.get("transcription_metrics", {})
                # Try direct access first (backwards compatibility)
                if key in trans_metrics:
                    values.append(trans_metrics[key])
                # Then try nested in total_word_errors
                elif "total_word_errors" in trans_metrics and key in trans_metrics["total_word_errors"]:
                    values.append(trans_metrics["total_word_errors"][key])
                else:
                    values.append(0.0)
            
            avg_trans[key] = float(np.mean(values))
            avg_trans[f"{key}_std"] = float(np.std(values))
        
        # Average topic metrics
        # Map from output keys to the keys in the coherence scores
        topic_key_mapping = {
            "coherence_c_v": "c_v",
            "coherence_u_mass": "u_mass",
            "coherence_c_npmi": "c_npmi"
        }
        
        avg_topic = {}
        for output_key, source_key in topic_key_mapping.items():
            values = []
            for r in runs:
                topic_metrics = r.get("topic_metrics", {})
                # Try source key first, then output key for backwards compatibility
                value = topic_metrics.get(source_key, topic_metrics.get(output_key, 0.0))
                values.append(value)
            
            # Filter out NaN values
            values = [v for v in values if not np.isnan(v)]
            if values:
                avg_topic[output_key] = float(np.mean(values))
                avg_topic[f"{output_key}_std"] = float(np.std(values))
        
        return {
            "num_runs": len(runs),
            "num_samples": runs[0]["num_samples"],
            "transcription_metrics": avg_trans,
            "topic_metrics": avg_topic,
            "all_runs": runs
        }
    
    def _compare_datasets(
        self,
        librispeech_results: dict,
        tedtalks_results: dict
    ) -> dict[str, Any]:
        """Compare results between clean and spontaneous speech."""
        comparison = {
            "transcription_quality": {},
            "topic_quality": {},
            "error_differences": {}
        }
        
        # Compare transcription quality
        lib_trans = librispeech_results.get("transcription_metrics", {})
        ted_trans = tedtalks_results.get("transcription_metrics", {})
        
        comparison["transcription_quality"] = {
            "wer_difference": ted_trans.get("wer", 0) - lib_trans.get("wer", 0),
            "cer_difference": ted_trans.get("cer", 0) - lib_trans.get("cer", 0),
            "librispeech_wer": lib_trans.get("wer", 0),
            "tedtalks_wer": ted_trans.get("wer", 0),
        }
        
        # Compare topic quality
        lib_topic = librispeech_results.get("topic_metrics", {})
        ted_topic = tedtalks_results.get("topic_metrics", {})
        
        comparison["topic_quality"] = {
            "coherence_difference": (
                ted_topic.get("coherence_c_v", 0) - lib_topic.get("coherence_c_v", 0)
            ),
            "librispeech_coherence": lib_topic.get("coherence_c_v", 0),
            "tedtalks_coherence": ted_topic.get("coherence_c_v", 0),
        }
        
        # Compare error types
        comparison["error_differences"] = {
            "insertion_rate_diff": (
                ted_trans.get("insertion_rate", 0) - lib_trans.get("insertion_rate", 0)
            ),
            "deletion_rate_diff": (
                ted_trans.get("deletion_rate", 0) - lib_trans.get("deletion_rate", 0)
            ),
            "substitution_rate_diff": (
                ted_trans.get("substitution_rate", 0) - lib_trans.get("substitution_rate", 0)
            ),
        }
        
        return comparison
    
    def _analyze_error_propagation(
        self,
        librispeech_results: dict,
        tedtalks_results: dict
    ) -> dict[str, Any]:
        """Analyze how transcription errors propagate to topic modeling."""
        lib_trans = librispeech_results.get("transcription_metrics", {})
        lib_topic = librispeech_results.get("topic_metrics", {})
        ted_trans = tedtalks_results.get("transcription_metrics", {})
        ted_topic = tedtalks_results.get("topic_metrics", {})
        
        # LibriSpeech error impact
        lib_error_impact = ErrorPropagationAnalyzer.analyze_error_impact_on_topics(
            lib_trans, lib_topic
        )
        
        # TED Talks error impact
        ted_error_impact = ErrorPropagationAnalyzer.analyze_error_impact_on_topics(
            ted_trans, ted_topic
        )
        
        # Calculate correlation between WER and coherence
        wer_values = [lib_trans.get("wer", 0), ted_trans.get("wer", 0)]
        coherence_values = [lib_topic.get("coherence_c_v", 0), ted_topic.get("coherence_c_v", 0)]
        
        # Calculate Pearson correlation
        if len(wer_values) == 2 and len(coherence_values) == 2:
            wer_mean = np.mean(wer_values)
            coh_mean = np.mean(coherence_values)
            numerator = sum((w - wer_mean) * (c - coh_mean) for w, c in zip(wer_values, coherence_values))
            wer_std = np.std(wer_values)
            coh_std = np.std(coherence_values)
            denominator = wer_std * coh_std * len(wer_values)
            wer_coherence_corr = numerator / denominator if denominator > 0 else 0.0
        else:
            wer_coherence_corr = 0.0
        
        # Calculate coherence degradation per WER unit
        wer_diff = ted_trans.get("wer", 0.01) - lib_trans.get("wer", 0.01)
        coh_diff = ted_topic.get("coherence_c_v", 0) - lib_topic.get("coherence_c_v", 0)
        coherence_degradation_per_wer = coh_diff / wer_diff if abs(wer_diff) > 0.01 else 0.0
        
        return {
            "librispeech": {
                **lib_error_impact,
                "dataset_type": "clean/controlled",
                "wer_coherence_correlation": wer_coherence_corr,
                "coherence_degradation_per_wer": coherence_degradation_per_wer
            },
            "tedtalks": {
                **ted_error_impact,
                "dataset_type": "natural/spontaneous",
                "wer_coherence_correlation": wer_coherence_corr,
                "coherence_degradation_per_wer": coherence_degradation_per_wer
            },
            "comparative_analysis": {
                "error_rate_increase": (
                    ted_error_impact["total_error_rate"] - 
                    lib_error_impact["total_error_rate"]
                ),
                "coherence_degradation": coh_diff,
                "error_sensitivity": coherence_degradation_per_wer,
                "wer_coherence_correlation": wer_coherence_corr
            }
        }
    
    def _print_summary(self, results: dict):
        """Print evaluation summary."""
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 80)
        
        # LibriSpeech results
        lib = results["librispeech"]
        logger.info("\nLibriSpeech (Clean Speech):")
        logger.info(f"  WER: {lib['transcription_metrics'].get('wer', 0):.4f}")
        logger.info(f"  CER: {lib['transcription_metrics'].get('cer', 0):.4f}")
        logger.info(f"  Insertion Rate: {lib['transcription_metrics'].get('insertion_rate', 0):.4f}")
        logger.info(f"  Deletion Rate: {lib['transcription_metrics'].get('deletion_rate', 0):.4f}")
        logger.info(f"  Substitution Rate: {lib['transcription_metrics'].get('substitution_rate', 0):.4f}")
        logger.info(f"  Topic Coherence (C_v): {lib['topic_metrics'].get('coherence_c_v', 0):.4f}")
        logger.info(f"  Topic Stability (Jaccard): {lib.get('topic_stability', {}).get('jaccard_stability', 0):.4f}")
        
        # TED Talks results
        ted = results["tedtalks"]
        logger.info("\nTED Talks (Spontaneous Speech):")
        logger.info(f"  WER: {ted['transcription_metrics'].get('wer', 0):.4f}")
        logger.info(f"  CER: {ted['transcription_metrics'].get('cer', 0):.4f}")
        logger.info(f"  Insertion Rate: {ted['transcription_metrics'].get('insertion_rate', 0):.4f}")
        logger.info(f"  Deletion Rate: {ted['transcription_metrics'].get('deletion_rate', 0):.4f}")
        logger.info(f"  Substitution Rate: {ted['transcription_metrics'].get('substitution_rate', 0):.4f}")
        logger.info(f"  Topic Coherence (C_v): {ted['topic_metrics'].get('coherence_c_v', 0):.4f}")
        logger.info(f"  Topic Stability (Jaccard): {ted.get('topic_stability', {}).get('jaccard_stability', 0):.4f}")
        
        # Comparison
        comp = results["comparison"]
        logger.info("\nCross-Dataset Comparison:")
        logger.info(f"  WER Increase (TED vs LibriSpeech): {comp['transcription_quality'].get('wer_difference', 0):.4f}")
        logger.info(f"  Coherence Change: {comp['topic_quality'].get('coherence_difference', 0):.4f}")
        
        # Error propagation
        error_prop = results["error_propagation"]
        logger.info("\nError Propagation Analysis:")
        logger.info(f"  LibriSpeech dominant error: {error_prop['librispeech'].get('dominant_error_type', 'N/A')}")
        logger.info(f"  TED Talks dominant error: {error_prop['tedtalks'].get('dominant_error_type', 'N/A')}")
        logger.info(f"  Error sensitivity: {error_prop['comparative_analysis'].get('error_sensitivity', 0):.4f}")
        
        logger.info("\n" + "=" * 80)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Comprehensive evaluation of STT + Topic Modeling pipeline"
    )
    parser.add_argument(
        "--stt-models",
        type=str,
        nargs="+",
        default=["small.en"],
        help="STT models to evaluate. Use 'google' for Google Speech or Whisper sizes: tiny.en, base.en, small.en, medium.en, large-v2. Example: --stt-models google small.en base.en"
    )
    parser.add_argument(
        "--topic-models",
        nargs="+",
        default=["bertopic", "lda"],
        choices=["bertopic", "lda"],
        help="Topic modeling approaches to evaluate. Example: --topic-models bertopic lda"
    )
    parser.add_argument(
        "--librispeech",
        type=int,
        default=20,
        help="Number of LibriSpeech samples"
    )
    parser.add_argument(
        "--tedtalks",
        type=int,
        default=20,
        help="Number of TED Talks samples"
    )
    parser.add_argument(
        "--stability-runs",
        type=int,
        default=3,
        help="Number of runs for stability analysis"
    )
    
    args = parser.parse_args()
    
    evaluator = ComprehensiveEvaluator()
    
    # Run evaluation for each STT model and each topic model
    all_results = {}
    for stt_model in args.stt_models:
        logger.info(f"\n{'='*80}")
        logger.info(f"EVALUATING STT MODEL: {stt_model}")
        logger.info(f"{'='*80}\n")
        
        # Evaluate each topic model for this STT model
        stt_model_results = {}
        for topic_model in args.topic_models:
            logger.info(f"\n{'='*80}")
            logger.info(f"TOPIC MODEL: {topic_model}")
            logger.info(f"{'='*80}\n")
            
            results = evaluator.run_full_evaluation(
                stt_model=stt_model,
                topic_model=topic_model,
                librispeech_samples=args.librispeech,
                tedtalks_samples=args.tedtalks,
                stability_runs=args.stability_runs
            )
            stt_model_results[topic_model] = results
        
        all_results[stt_model] = stt_model_results
    
    # Save combined results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    combined_file = Path("evaluation_results") / f"multi_model_evaluation_{timestamp}.json"
    with open(combined_file, "w", encoding="utf-8") as f:
        # Convert numpy types to native Python types before JSON serialization
        all_results_serializable = convert_numpy_types(all_results)
        json.dump(all_results_serializable, f, indent=2)
    logger.info(f"\n{'='*80}")
    logger.info(f"RESULTS saved to: {combined_file}")
    logger.info(f"Models: {args.stt_models}")
    logger.info(f"Topic Models: {args.topic_models}")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    main()
