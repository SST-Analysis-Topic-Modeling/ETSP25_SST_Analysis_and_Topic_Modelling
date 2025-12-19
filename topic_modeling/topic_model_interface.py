"""Topic modeling interface for extracting topics from text."""

from abc import ABC, abstractmethod
from typing import Any


class TopicModelInterface(ABC):
    """
    Abstract base interface for topic modeling implementations.
    
    Defines the contract for topic modeling classes that extract
    topics from transcribed text.
    """

    @abstractmethod
    def fit(self, documents: list[str]) -> None:
        """
        Fit the topic model on a collection of documents.

        Args:
            documents (list[str]): List of text documents to train on
        """
        pass

    @abstractmethod
    def transform(self, documents: list[str]) -> list[tuple[int, float]]:
        """
        Extract topics from documents.

        Args:
            documents (list[str]): List of text documents

        Returns:
            list[tuple[int, float]]: List of (topic_id, probability) tuples
                for each document
        """
        pass

    @abstractmethod
    def get_topics(self) -> dict[int, list[tuple[str, float]]]:
        """
        Get the topics with their representative words.

        Returns:
            dict[int, list[tuple[str, float]]]: Dictionary mapping topic IDs
                to lists of (word, weight) tuples
        """
        pass

    @abstractmethod
    def get_topic_info(self) -> Any:
        """
        Get detailed information about all topics.

        Returns:
            Any: Topic information (implementation-specific format)
        """
        pass
