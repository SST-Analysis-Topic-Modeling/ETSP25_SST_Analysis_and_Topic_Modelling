"""BERTopic implementation for topic modeling."""

import logging
from typing import Any

from bertopic import BERTopic
from sentence_transformers import SentenceTransformer

from .topic_model_interface import TopicModelInterface


class BERTopicModel(TopicModelInterface):
    """Implementation of TopicModelInterface using BERTopic."""

    def __init__(
        self,
        embedding_model_name: str = "all-MiniLM-L6-v2",
        nr_topics: int | str = "auto",
        min_topic_size: int = 10,
        language: str = "english",
        calculate_probabilities: bool = True,
        top_n_words: int = 10,
        n_gram_range: tuple[int, int] = (1, 2),
        diversity: float = 0.5,
        verbose: bool = False,
    ):
        """
        Initialize the BERTopic model.

        Args:
            embedding_model_name (str): Name of the sentence transformer model
            nr_topics (int | str): Number of topics to extract or "auto"
            min_topic_size (int): Minimum size of topics
            language (str): Language of the documents
            calculate_probabilities (bool): Whether to calculate topic probabilities
            top_n_words (int): Number of words per topic
            n_gram_range (tuple): N-gram range for topics (e.g., (1,2) for unigrams and bigrams)
            diversity (float): Diversity of topic words (0-1, higher=more diverse)
            verbose (bool): Whether to show progress information
        """
        self.embedding_model_name = embedding_model_name
        self.nr_topics = nr_topics
        self.min_topic_size = min_topic_size
        self.language = language
        self.calculate_probabilities = calculate_probabilities
        self.top_n_words = top_n_words
        self.n_gram_range = n_gram_range
        self.diversity = diversity
        self.verbose = verbose
        
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self.model: BERTopic | None = None
        
        logging.info(
            f"Initialized BERTopicModel with {embedding_model_name}"
        )

    def fit(self, documents: list[str]) -> None:
        """
        Fit the BERTopic model on a collection of documents.

        Args:
            documents (list[str]): List of text documents to train on
        """
        if not documents:
            raise ValueError("Cannot fit model on empty document list")
        
        logging.info(f"Fitting BERTopic model on {len(documents)} documents...")
        
        # Use CountVectorizer with improved settings
        from sklearn.feature_extraction.text import CountVectorizer
        
        vectorizer_model = CountVectorizer(
            ngram_range=self.n_gram_range,
            stop_words=self.language if self.language == "english" else None,
            min_df=1,
        )
        
        # For small datasets, disable UMAP to avoid dimensionality issues
        umap_model = None
        if len(documents) < 10:
            logging.warning(f"Small dataset ({len(documents)} docs), disabling UMAP dimensionality reduction")
            from sklearn.decomposition import PCA
            umap_model = PCA(n_components=min(2, len(documents) - 1))
        
        self.model = BERTopic(
            embedding_model=self.embedding_model,
            nr_topics=self.nr_topics,
            min_topic_size=self.min_topic_size,
            language=self.language,
            calculate_probabilities=self.calculate_probabilities,
            top_n_words=self.top_n_words,
            vectorizer_model=vectorizer_model,
            umap_model=umap_model,
            verbose=self.verbose,
        )
        
        topics, probs = self.model.fit_transform(documents)
        
        logging.info(
            f"Model fitted successfully. Found {len(set(topics))} topics."
        )

    def transform(self, documents: list[str]) -> list[tuple[int, float]]:
        """
        Extract topics from documents.

        Args:
            documents (list[str]): List of text documents

        Returns:
            list[tuple[int, float]]: List of (topic_id, probability) tuples
                for each document
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before transform")
        
        topics, probs = self.model.transform(documents)
        
        # Handle case where probabilities might be None
        if probs is None:
            probs = [0.0] * len(topics)
        
        return [(topic, prob) for topic, prob in zip(topics, probs)]

    def get_topics(self) -> dict[int, list[tuple[str, float]]]:
        """
        Get the topics with their representative words.

        Returns:
            dict[int, list[tuple[str, float]]]: Dictionary mapping topic IDs
                to lists of (word, weight) tuples
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before getting topics")
        
        return self.model.get_topics()

    def get_topic_info(self) -> Any:
        """
        Get detailed information about all topics.

        Returns:
            Any: DataFrame with topic information
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before getting topic info")
        
        return self.model.get_topic_info()

    def visualize_topics(self) -> Any:
        """
        Visualize topics using BERTopic's built-in visualization.

        Returns:
            plotly figure object
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before visualization")
        
        return self.model.visualize_topics()

    def save_model(self, path: str) -> None:
        """
        Save the trained model to disk.

        Args:
            path (str): Path to save the model
        """
        if self.model is None:
            raise RuntimeError("Model must be fitted before saving")
        
        self.model.save(path, serialization="safetensors")
        logging.info(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """
        Load a trained model from disk.

        Args:
            path (str): Path to load the model from
        """
        self.model = BERTopic.load(path)
        logging.info(f"Model loaded from {path}")
