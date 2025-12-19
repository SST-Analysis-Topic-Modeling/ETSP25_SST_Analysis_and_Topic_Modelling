"""Topic coherence and quality metrics for evaluating topic models."""

import logging
import warnings
from typing import Any

import numpy as np
from gensim import corpora
from gensim.models import CoherenceModel
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class TopicCoherenceMetrics:
    """Calculate various topic coherence and quality metrics."""

    def __init__(self, documents: list[str], tokenized_docs: list[list[str]] | None = None):
        """
        Initialize coherence metrics calculator.

        Args:
            documents (list[str]): Original documents
            tokenized_docs (list[list[str]]): Pre-tokenized documents (optional)
        """
        self.documents = documents
        self.tokenized_docs = tokenized_docs or self._tokenize_documents(documents)
        self.dictionary = corpora.Dictionary(self.tokenized_docs)

    def _tokenize_documents(self, documents: list[str]) -> list[list[str]]:
        """Simple tokenization of documents."""
        from gensim.parsing.preprocessing import (
            preprocess_string,
            strip_punctuation,
            strip_numeric,
            strip_multiple_whitespaces,
            remove_stopwords,
        )

        FILTERS = [
            lambda x: x.lower(),
            strip_punctuation,
            strip_multiple_whitespaces,
            strip_numeric,
            remove_stopwords,
        ]

        return [preprocess_string(doc, FILTERS) for doc in documents]

    def calculate_coherence_scores(
        self, 
        topics: list[list[str]], 
        coherence_types: list[str] | None = None
    ) -> dict[str, float]:
        """
        Calculate multiple coherence scores for topics.

        Args:
            topics (list[list[str]]): List of topics, each as list of words
            coherence_types (list[str]): Types of coherence to calculate
                Options: "c_v", "c_npmi", "c_uci", "u_mass"

        Returns:
            dict[str, float]: Dictionary of coherence scores
        """
        if coherence_types is None:
            coherence_types = ["c_v", "c_npmi", "c_uci", "u_mass"]

        scores = {}

        for coh_type in coherence_types:
            try:
                score = self._calculate_single_coherence(topics, coh_type)
                scores[coh_type] = score
                logger.info(f"Coherence {coh_type}: {score:.4f}")
            except Exception as e:
                logger.error(f"Error calculating {coh_type}: {e}")
                scores[coh_type] = 0.0

        return scores

    def _calculate_single_coherence(
        self, topics: list[list[str]], coherence_type: str
    ) -> float:
        """Calculate a single coherence score."""
        # Suppress numpy warnings about empty slices and division by zero
        # These occur with small datasets when word pairs have no co-occurrences
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=RuntimeWarning)
            
            # Convert topics from words to token IDs for more reliable processing
            topic_ids = []
            for topic in topics:
                # Convert each word to its ID in the dictionary
                # Skip words not in dictionary
                ids = [self.dictionary.token2id[word] for word in topic if word in self.dictionary.token2id]
                if ids:  # Only add if we have at least some valid IDs
                    topic_ids.append(ids)
            
            if not topic_ids:
                logger.warning(f"No valid topics for {coherence_type} calculation")
                return 0.0
            
            cm = CoherenceModel(
                topics=topic_ids,  # Use token IDs instead of strings
                texts=self.tokenized_docs,
                dictionary=self.dictionary,
                coherence=coherence_type,
                processes=1,  # Disable multiprocessing to avoid Windows issues
            )
            score = cm.get_coherence()
            # Return 0.0 if score is NaN (can happen with very small datasets)
            return 0.0 if np.isnan(score) else score

    def calculate_topic_diversity(self, topics: list[list[str]]) -> float:
        """
        Calculate topic diversity (proportion of unique words across topics).

        Args:
            topics (list[list[str]]): List of topics, each as list of words

        Returns:
            float: Diversity score (0-1, higher is better)
        """
        if not topics:
            return 0.0

        # Count unique words across all topics
        all_words = [word for topic in topics for word in topic]
        unique_words = set(all_words)

        if not all_words:
            return 0.0

        diversity = len(unique_words) / len(all_words)
        logger.info(f"Topic diversity: {diversity:.4f}")
        return diversity

    def calculate_topic_stability(
        self,
        topics_run1: list[list[str]],
        topics_run2: list[list[str]],
        method: str = "jaccard"
    ) -> float:
        """
        Calculate stability between two topic model runs.

        Args:
            topics_run1 (list[list[str]]): Topics from first run
            topics_run2 (list[list[str]]): Topics from second run
            method (str): Similarity method ("jaccard" or "overlap")

        Returns:
            float: Stability score (0-1, higher is better)
        """
        if not topics_run1 or not topics_run2:
            return 0.0

        similarities = []

        for topic1 in topics_run1:
            max_sim = 0.0
            set1 = set(topic1)

            for topic2 in topics_run2:
                set2 = set(topic2)

                if method == "jaccard":
                    # Jaccard similarity
                    intersection = len(set1 & set2)
                    union = len(set1 | set2)
                    sim = intersection / union if union > 0 else 0.0
                elif method == "overlap":
                    # Overlap coefficient
                    intersection = len(set1 & set2)
                    min_size = min(len(set1), len(set2))
                    sim = intersection / min_size if min_size > 0 else 0.0
                else:
                    raise ValueError(f"Unknown method: {method}")

                max_sim = max(max_sim, sim)

            similarities.append(max_sim)

        stability = np.mean(similarities) if similarities else 0.0
        logger.info(f"Topic stability ({method}): {stability:.4f}")
        return stability

    def calculate_perplexity_proxy(
        self, 
        topic_word_distributions: np.ndarray,
        doc_topic_distributions: np.ndarray
    ) -> float:
        """
        Calculate a proxy for perplexity using topic distributions.

        Args:
            topic_word_distributions (np.ndarray): Topic-word probability matrix
            doc_topic_distributions (np.ndarray): Document-topic probability matrix

        Returns:
            float: Perplexity-like score (lower is better)
        """
        try:
            # Reconstruct document-word probabilities
            reconstructed = np.dot(doc_topic_distributions, topic_word_distributions)

            # Calculate log-likelihood (simplified)
            log_likelihood = np.log(reconstructed + 1e-10).sum()

            # Normalize by number of documents and words
            n_docs, n_words = reconstructed.shape
            perplexity = np.exp(-log_likelihood / (n_docs * n_words))

            logger.info(f"Perplexity proxy: {perplexity:.4f}")
            return float(perplexity)
        except Exception as e:
            logger.error(f"Error calculating perplexity: {e}")
            return float('inf')

    def calculate_topic_size_variance(self, topic_sizes: list[int]) -> dict[str, float]:
        """
        Calculate variance metrics for topic sizes.

        Args:
            topic_sizes (list[int]): Number of documents per topic

        Returns:
            dict: Variance statistics
        """
        if not topic_sizes:
            return {"mean": 0.0, "std": 0.0, "cv": 0.0}

        mean_size = np.mean(topic_sizes)
        std_size = np.std(topic_sizes)
        cv = std_size / mean_size if mean_size > 0 else float('inf')

        return {
            "mean": float(mean_size),
            "std": float(std_size),
            "cv": float(cv),  # Coefficient of variation
            "min": int(np.min(topic_sizes)),
            "max": int(np.max(topic_sizes)),
        }

    def calculate_interpretability_score(
        self, 
        topics: list[list[str]],
        top_n: int = 10
    ) -> dict[str, float]:
        """
        Calculate interpretability metrics for topics.

        Args:
            topics (list[list[str]]): List of topics
            top_n (int): Number of top words to consider

        Returns:
            dict: Interpretability metrics
        """
        if not topics:
            return {"avg_word_length": 0.0, "stopword_ratio": 0.0}

        # Average word length (longer words are often more meaningful)
        word_lengths = []
        for topic in topics:
            topic_words = topic[:top_n]
            word_lengths.extend([len(word) for word in topic_words])

        avg_word_length = np.mean(word_lengths) if word_lengths else 0.0

        # Calculate other interpretability proxies
        return {
            "avg_word_length": float(avg_word_length),
            "num_topics": len(topics),
            "avg_words_per_topic": float(np.mean([len(t) for t in topics])),
        }


def compare_topic_models(
    model1_topics: list[list[str]],
    model2_topics: list[list[str]],
    documents: list[str]
) -> dict[str, Any]:
    """
    Compare two topic models comprehensively.

    Args:
        model1_topics: Topics from first model
        model2_topics: Topics from second model
        documents: Original documents

    Returns:
        dict: Comparison metrics
    """
    metrics_calc = TopicCoherenceMetrics(documents)

    # Calculate coherence for both
    coh1 = metrics_calc.calculate_coherence_scores(model1_topics)
    coh2 = metrics_calc.calculate_coherence_scores(model2_topics)

    # Calculate diversity
    div1 = metrics_calc.calculate_topic_diversity(model1_topics)
    div2 = metrics_calc.calculate_topic_diversity(model2_topics)

    # Calculate stability (how similar are the models)
    stability = metrics_calc.calculate_topic_stability(model1_topics, model2_topics)

    return {
        "model1": {
            "coherence": coh1,
            "diversity": div1,
            "num_topics": len(model1_topics),
        },
        "model2": {
            "coherence": coh2,
            "diversity": div2,
            "num_topics": len(model2_topics),
        },
        "cross_model_stability": stability,
    }
