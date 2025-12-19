"""LDA (Latent Dirichlet Allocation) implementation for topic modeling."""

import logging
from typing import Any

import numpy as np
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel
from gensim.parsing.preprocessing import (
    preprocess_string,
    strip_punctuation,
    strip_numeric,
    strip_multiple_whitespaces,
    strip_short,
    remove_stopwords,
)

from .topic_model_interface import TopicModelInterface


logger = logging.getLogger(__name__)


class LDATopicModel(TopicModelInterface):
    """Implementation of TopicModelInterface using LDA (Gensim)."""

    def __init__(
        self,
        num_topics: int = 10,
        alpha: str | float = "auto",
        eta: str | float = "auto",
        passes: int = 10,
        iterations: int = 100,
        random_state: int = 42,
        min_word_length: int = 3,
        top_n_words: int = 10,
        verbose: bool = False,
    ):
        """
        Initialize the LDA model.

        Args:
            num_topics (int): Number of topics to extract
            alpha (str | float): Document-topic density ("auto", "symmetric", or float)
            eta (str | float): Topic-word density ("auto", "symmetric", or float)
            passes (int): Number of passes through the corpus during training
            iterations (int): Maximum number of iterations through the corpus
            random_state (int): Random seed for reproducibility
            min_word_length (int): Minimum word length to keep
            top_n_words (int): Number of top words to represent each topic
            verbose (bool): Whether to show progress information
        """
        self.num_topics = num_topics
        self.alpha = alpha
        self.eta = eta
        self.passes = passes
        self.iterations = iterations
        self.random_state = random_state
        self.min_word_length = min_word_length
        self.top_n_words = top_n_words
        self.verbose = verbose

        self.model = None
        self.dictionary = None
        self.corpus = None
        self.processed_docs = None
        self._topics = None

        if self.verbose:
            logging.basicConfig(level=logging.INFO)

    def _preprocess_documents(self, documents: list[str]) -> list[list[str]]:
        """
        Preprocess documents for LDA.

        Args:
            documents (list[str]): List of text documents

        Returns:
            list[list[str]]: Processed documents as lists of tokens
        """
        # Custom preprocessing filters
        CUSTOM_FILTERS = [
            lambda x: x.lower(),
            strip_punctuation,
            strip_multiple_whitespaces,
            strip_numeric,
            remove_stopwords,
            lambda x: strip_short(x, minsize=self.min_word_length),
        ]

        processed = []
        for doc in documents:
            # Preprocess and tokenize
            tokens = preprocess_string(doc, CUSTOM_FILTERS)
            if tokens:  # Only add non-empty documents
                processed.append(tokens)

        return processed

    def fit(self, documents: list[str]) -> "LDATopicModel":
        """
        Fit the LDA model to the documents.

        Args:
            documents (list[str]): List of text documents

        Returns:
            LDATopicModel: Self for chaining
        """
        if not documents:
            raise ValueError("Cannot fit model on empty document list")

        logger.info(f"Preprocessing {len(documents)} documents for LDA...")
        self.processed_docs = self._preprocess_documents(documents)

        if not self.processed_docs:
            raise ValueError("All documents are empty after preprocessing")

        # Create dictionary and corpus
        self.dictionary = corpora.Dictionary(self.processed_docs)

        # Filter extremes
        self.dictionary.filter_extremes(
            no_below=2,  # Minimum document frequency
            no_above=0.7,  # Maximum document frequency (70%)
            keep_n=10000,  # Keep at most 10k words
        )

        # Create bag-of-words corpus
        self.corpus = [
            self.dictionary.doc2bow(doc) for doc in self.processed_docs
        ]

        logger.info(
            f"Dictionary size: {len(self.dictionary)}, "
            f"Corpus size: {len(self.corpus)}"
        )

        # Train LDA model
        logger.info(f"Training LDA with {self.num_topics} topics...")
        self.model = LdaModel(
            corpus=self.corpus,
            id2word=self.dictionary,
            num_topics=self.num_topics,
            alpha=self.alpha,
            eta=self.eta,
            passes=self.passes,
            iterations=self.iterations,
            random_state=self.random_state,
            per_word_topics=True,
        )

        # Extract topic information
        self._extract_topics()

        logger.info("LDA model training complete")
        return self

    def _extract_topics(self):
        """Extract topics and their top words."""
        self._topics = []

        for topic_id in range(self.num_topics):
            # Get top words for this topic
            topic_terms = self.model.get_topic_terms(
                topic_id, topn=self.top_n_words
            )

            # Convert to words
            words = [
                (self.dictionary[word_id], prob)
                for word_id, prob in topic_terms
            ]

            self._topics.append({
                "topic_id": topic_id,
                "words": words,
                "representation": [word for word, _ in words],
            })

    def transform(self, documents: list[str]) -> list[tuple[int, float]]:
        """
        Transform documents to topic distributions.

        Args:
            documents (list[str]): List of text documents

        Returns:
            list[tuple[int, float]]: List of (topic_id, probability) tuples
                for each document
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before transform")

        # Preprocess documents
        processed = self._preprocess_documents(documents)

        results = []
        for doc_tokens in processed:
            if not doc_tokens:
                # Empty document
                results.append((-1, 0.0))
                continue

            # Convert to bag-of-words
            bow = self.dictionary.doc2bow(doc_tokens)

            # Get topic distribution
            doc_topics = self.model.get_document_topics(
                bow, minimum_probability=0.0
            )

            # Convert to probability array
            probs = np.zeros(self.num_topics)
            for topic_id, prob in doc_topics:
                probs[topic_id] = prob

            # Get dominant topic
            dominant_topic = int(np.argmax(probs))
            dominant_prob = float(probs[dominant_topic])

            results.append((dominant_topic, dominant_prob))

        return results

    def get_topics(self) -> dict[int, list[tuple[str, float]]]:
        """
        Get the extracted topics in interface-compliant format.

        Returns:
            dict[int, list[tuple[str, float]]]: Dictionary mapping topic IDs
                to lists of (word, weight) tuples
        """
        if self._topics is None:
            raise RuntimeError("Model must be fitted before getting topics")

        topics_dict = {}
        for topic in self._topics:
            topic_id = topic["topic_id"]
            topics_dict[topic_id] = topic["words"]
        
        return topics_dict

    def get_topic_info(self) -> list[dict[str, Any]]:
        """
        Get detailed information about topics (returns list for compatibility).

        Returns:
            list[dict]: List of topic information
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before getting topic info")

        topics_list = []

        for topic in self._topics:
            topic_id = topic["topic_id"]

            # Count documents in this topic
            doc_count = sum(
                1
                for doc_bow in self.corpus
                if self._get_dominant_topic(doc_bow) == topic_id
            )

            topics_list.append({
                "topic_id": topic_id,
                "count": doc_count,
                "words": topic["words"],
                "representation": topic["representation"],
                "name": f"Topic {topic_id}: {', '.join(topic['representation'][:3])}",
            })

        return topics_list

    def _get_dominant_topic(self, doc_bow: list[tuple[int, int]]) -> int:
        """Get dominant topic for a document."""
        doc_topics = self.model.get_document_topics(
            doc_bow, minimum_probability=0.0
        )
        return max(doc_topics, key=lambda x: x[1])[0]

    def calculate_coherence(
        self, coherence_type: str = "c_v"
    ) -> float:
        """
        Calculate topic coherence score.

        Args:
            coherence_type (str): Type of coherence measure
                - "c_v": Based on indirect cosine measure
                - "u_mass": Based on document co-occurrence
                - "c_uci": Based on pointwise mutual information
                - "c_npmi": Normalized pointwise mutual information

        Returns:
            float: Coherence score
        """
        if self.model is None or self.processed_docs is None:
            raise RuntimeError("Model must be fitted before calculating coherence")

        try:
            coherence_model = CoherenceModel(
                model=self.model,
                texts=self.processed_docs,
                dictionary=self.dictionary,
                coherence=coherence_type,
            )
            return coherence_model.get_coherence()
        except Exception as e:
            logger.error(f"Error calculating coherence: {e}")
            return 0.0

    def get_perplexity(self) -> float:
        """
        Calculate perplexity of the model on the training corpus.

        Returns:
            float: Perplexity score (lower is better)
        """
        if self.model is None or self.corpus is None:
            raise RuntimeError("Model must be fitted before calculating perplexity")

        return self.model.log_perplexity(self.corpus)

    def save(self, path: str):
        """Save the model to disk."""
        if self.model is None:
            raise RuntimeError("No model to save")

        self.model.save(path)
        # Save dictionary separately
        self.dictionary.save(f"{path}.dict")

    def load(self, path: str):
        """Load a model from disk."""
        self.model = LdaModel.load(path)
        self.dictionary = corpora.Dictionary.load(f"{path}.dict")
        self._extract_topics()
