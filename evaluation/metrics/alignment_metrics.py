"""Alignment-based transcription error analysis."""

import logging
from typing import Any
from dataclasses import dataclass

import numpy as np


logger = logging.getLogger(__name__)


@dataclass
class AlignmentMetrics:
    """Container for alignment-based error metrics."""
    
    # Error counts
    insertions: int
    deletions: int
    substitutions: int
    correct: int
    
    # Error rates
    wer: float
    cer: float
    insertion_rate: float
    deletion_rate: float
    substitution_rate: float
    
    # Sequence info
    reference_length: int
    hypothesis_length: int
    
    # Alignment details
    alignment: list[tuple[str, str, str]] | None = None  # (ref_word, hyp_word, operation)


def levenshtein_distance_with_alignment(
    reference: list[str], 
    hypothesis: list[str]
) -> tuple[int, list[tuple[str, str, str]]]:
    """
    Calculate Levenshtein distance with alignment traceback.
    
    Args:
        reference: Reference sequence (list of tokens)
        hypothesis: Hypothesis sequence (list of tokens)
    
    Returns:
        tuple: (distance, alignment)
            - distance: Edit distance
            - alignment: List of (ref_token, hyp_token, operation) tuples
                where operation is one of: 'correct', 'substitution', 'insertion', 'deletion'
    """
    m, n = len(reference), len(hypothesis)
    
    # Initialize DP table
    dp = np.zeros((m + 1, n + 1), dtype=int)
    
    # Initialize base cases
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    # Fill DP table
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if reference[i-1] == hypothesis[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(
                    dp[i-1][j],      # deletion
                    dp[i][j-1],      # insertion
                    dp[i-1][j-1]     # substitution
                )
    
    # Traceback to get alignment
    alignment = []
    i, j = m, n
    
    while i > 0 or j > 0:
        if i > 0 and j > 0 and reference[i-1] == hypothesis[j-1]:
            # Correct match
            alignment.append((reference[i-1], hypothesis[j-1], 'correct'))
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i-1][j-1] + 1:
            # Substitution
            alignment.append((reference[i-1], hypothesis[j-1], 'substitution'))
            i -= 1
            j -= 1
        elif j > 0 and dp[i][j] == dp[i][j-1] + 1:
            # Insertion
            alignment.append(('', hypothesis[j-1], 'insertion'))
            j -= 1
        elif i > 0 and dp[i][j] == dp[i-1][j] + 1:
            # Deletion
            alignment.append((reference[i-1], '', 'deletion'))
            i -= 1
        else:
            break
    
    alignment.reverse()
    return dp[m][n], alignment


def calculate_alignment_metrics(
    reference: str, 
    hypothesis: str,
    level: str = "word"
) -> AlignmentMetrics:
    """
    Calculate comprehensive alignment-based error metrics.
    
    Args:
        reference: Reference text
        hypothesis: Hypothesis (transcribed) text
        level: "word" or "char" for word-level or character-level analysis
    
    Returns:
        AlignmentMetrics: Detailed error metrics
    """
    # Tokenize based on level
    if level == "word":
        ref_tokens = reference.lower().split()
        hyp_tokens = hypothesis.lower().split()
    else:  # character
        ref_tokens = list(reference.lower().replace(" ", ""))
        hyp_tokens = list(hypothesis.lower().replace(" ", ""))
    
    if not ref_tokens:
        # Empty reference
        return AlignmentMetrics(
            insertions=len(hyp_tokens),
            deletions=0,
            substitutions=0,
            correct=0,
            wer=float('inf') if hyp_tokens else 0.0,
            cer=float('inf') if hyp_tokens else 0.0,
            insertion_rate=1.0 if hyp_tokens else 0.0,
            deletion_rate=0.0,
            substitution_rate=0.0,
            reference_length=0,
            hypothesis_length=len(hyp_tokens),
        )
    
    # Calculate alignment
    distance, alignment = levenshtein_distance_with_alignment(ref_tokens, hyp_tokens)
    
    # Count error types
    insertions = sum(1 for _, _, op in alignment if op == 'insertion')
    deletions = sum(1 for _, _, op in alignment if op == 'deletion')
    substitutions = sum(1 for _, _, op in alignment if op == 'substitution')
    correct = sum(1 for _, _, op in alignment if op == 'correct')
    
    # Calculate rates
    ref_length = len(ref_tokens)
    hyp_length = len(hyp_tokens)
    
    error_rate = distance / ref_length if ref_length > 0 else 0.0
    insertion_rate = insertions / ref_length if ref_length > 0 else 0.0
    deletion_rate = deletions / ref_length if ref_length > 0 else 0.0
    substitution_rate = substitutions / ref_length if ref_length > 0 else 0.0
    
    return AlignmentMetrics(
        insertions=insertions,
        deletions=deletions,
        substitutions=substitutions,
        correct=correct,
        wer=error_rate if level == "word" else None,
        cer=error_rate if level == "char" else None,
        insertion_rate=insertion_rate,
        deletion_rate=deletion_rate,
        substitution_rate=substitution_rate,
        reference_length=ref_length,
        hypothesis_length=hyp_length,
        alignment=alignment,
    )


def calculate_wer_cer_with_alignment(
    reference: str,
    hypothesis: str
) -> dict[str, Any]:
    """
    Calculate WER and CER with detailed alignment information.
    
    Args:
        reference: Reference transcript
        hypothesis: Hypothesis transcript
    
    Returns:
        dict: Comprehensive error metrics
    """
    # Word-level metrics
    word_metrics = calculate_alignment_metrics(reference, hypothesis, level="word")
    
    # Character-level metrics
    char_metrics = calculate_alignment_metrics(reference, hypothesis, level="char")
    
    return {
        # Overall rates
        "word_error_rate": round(word_metrics.wer, 4),
        "character_error_rate": round(char_metrics.cer, 4),
        
        # Word-level errors
        "word_errors": {
            "insertions": word_metrics.insertions,
            "deletions": word_metrics.deletions,
            "substitutions": word_metrics.substitutions,
            "correct": word_metrics.correct,
            "insertion_rate": round(word_metrics.insertion_rate, 4),
            "deletion_rate": round(word_metrics.deletion_rate, 4),
            "substitution_rate": round(word_metrics.substitution_rate, 4),
        },
        
        # Character-level errors
        "char_errors": {
            "insertions": char_metrics.insertions,
            "deletions": char_metrics.deletions,
            "substitutions": char_metrics.substitutions,
            "correct": char_metrics.correct,
            "insertion_rate": round(char_metrics.insertion_rate, 4),
            "deletion_rate": round(char_metrics.deletion_rate, 4),
            "substitution_rate": round(char_metrics.substitution_rate, 4),
        },
        
        # Length information
        "reference_words": word_metrics.reference_length,
        "hypothesis_words": word_metrics.hypothesis_length,
        "reference_chars": char_metrics.reference_length,
        "hypothesis_chars": char_metrics.hypothesis_length,
    }


def aggregate_error_metrics(
    all_metrics: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    Aggregate error metrics across multiple samples.
    
    Args:
        all_metrics: List of metrics dictionaries
    
    Returns:
        dict: Aggregated error statistics
    """
    if not all_metrics:
        return {}
    
    # Filter valid metrics
    valid_metrics = [m for m in all_metrics if "word_error_rate" in m]
    
    if not valid_metrics:
        return {}
    
    # Aggregate WER/CER
    avg_wer = np.mean([m["word_error_rate"] for m in valid_metrics])
    avg_cer = np.mean([m["character_error_rate"] for m in valid_metrics])
    std_wer = np.std([m["word_error_rate"] for m in valid_metrics])
    std_cer = np.std([m["character_error_rate"] for m in valid_metrics])
    
    # Aggregate error types (word-level)
    total_word_insertions = sum(m["word_errors"]["insertions"] for m in valid_metrics)
    total_word_deletions = sum(m["word_errors"]["deletions"] for m in valid_metrics)
    total_word_substitutions = sum(m["word_errors"]["substitutions"] for m in valid_metrics)
    total_word_correct = sum(m["word_errors"]["correct"] for m in valid_metrics)
    total_words = sum(m["reference_words"] for m in valid_metrics)
    
    # Aggregate error types (char-level)
    total_char_insertions = sum(m["char_errors"]["insertions"] for m in valid_metrics)
    total_char_deletions = sum(m["char_errors"]["deletions"] for m in valid_metrics)
    total_char_substitutions = sum(m["char_errors"]["substitutions"] for m in valid_metrics)
    total_chars = sum(m["reference_chars"] for m in valid_metrics)
    
    return {
        # Average rates
        "avg_word_error_rate": round(avg_wer, 4),
        "avg_character_error_rate": round(avg_cer, 4),
        "std_word_error_rate": round(std_wer, 4),
        "std_character_error_rate": round(std_cer, 4),
        
        # Total error counts and rates (word-level)
        "total_word_errors": {
            "insertions": total_word_insertions,
            "deletions": total_word_deletions,
            "substitutions": total_word_substitutions,
            "correct": total_word_correct,
            "total_words": total_words,
            "insertion_rate": round(total_word_insertions / total_words, 4) if total_words > 0 else 0.0,
            "deletion_rate": round(total_word_deletions / total_words, 4) if total_words > 0 else 0.0,
            "substitution_rate": round(total_word_substitutions / total_words, 4) if total_words > 0 else 0.0,
        },
        
        # Total error counts and rates (char-level)
        "total_char_errors": {
            "insertions": total_char_insertions,
            "deletions": total_char_deletions,
            "substitutions": total_char_substitutions,
            "total_chars": total_chars,
            "insertion_rate": round(total_char_insertions / total_chars, 4) if total_chars > 0 else 0.0,
            "deletion_rate": round(total_char_deletions / total_chars, 4) if total_chars > 0 else 0.0,
            "substitution_rate": round(total_char_substitutions / total_chars, 4) if total_chars > 0 else 0.0,
        },
        
        # Sample statistics
        "num_samples": len(valid_metrics),
    }


def calculate_error_topic_correlation(
    samples: list[dict[str, Any]]
) -> dict[str, float]:
    """
    Calculate correlation between transcription errors and topic metrics.
    
    Args:
        samples: List of sample results with both error and topic metrics
    
    Returns:
        dict: Correlation coefficients
    """
    # Extract data for correlation
    valid_samples = [
        s for s in samples 
        if "transcription_metrics" in s 
        and "topic_metrics" in s 
        and s.get("topic_metrics")
    ]
    
    if len(valid_samples) < 3:
        logger.warning("Not enough samples for correlation analysis")
        return {}
    
    try:
        # Extract WER values
        wer_values = [
            s["transcription_metrics"]["word_error_rate"] 
            for s in valid_samples
        ]
        
        correlations = {}
        
        # Correlation with coherence scores
        if any("coherence_scores" in s["topic_metrics"] for s in valid_samples):
            coherence_samples = [
                s for s in valid_samples 
                if "coherence_scores" in s["topic_metrics"]
            ]
            
            for coh_type in ["c_v", "c_npmi", "u_mass"]:
                coh_values = [
                    s["topic_metrics"]["coherence_scores"].get(coh_type, 0)
                    for s in coherence_samples
                    if coh_type in s["topic_metrics"]["coherence_scores"]
                ]
                
                if len(coh_values) >= 3:
                    wer_subset = [
                        s["transcription_metrics"]["word_error_rate"]
                        for s in coherence_samples
                        if coh_type in s["topic_metrics"]["coherence_scores"]
                    ]
                    corr = np.corrcoef(wer_subset, coh_values)[0, 1]
                    correlations[f"wer_vs_{coh_type}"] = round(corr, 4)
        
        # Correlation with diversity
        diversity_values = [
            s["topic_metrics"].get("topic_diversity", 0)
            for s in valid_samples
            if "topic_diversity" in s["topic_metrics"]
        ]
        
        if len(diversity_values) >= 3:
            wer_subset = [
                s["transcription_metrics"]["word_error_rate"]
                for s in valid_samples
                if "topic_diversity" in s["topic_metrics"]
            ]
            corr = np.corrcoef(wer_subset, diversity_values)[0, 1]
            correlations["wer_vs_diversity"] = round(corr, 4)
        
        return correlations
        
    except Exception as e:
        logger.error(f"Error calculating correlations: {e}")
        return {}
