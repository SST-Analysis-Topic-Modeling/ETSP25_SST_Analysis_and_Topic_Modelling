"""
Character-based text segmentation implementation.

Provides fixed-length chunking with intelligent boundary detection to
preserve sentence integrity where possible.
"""

from .text_chunker_interface import ChunkerConfig, TextChunker


class CharacterTextChunker(TextChunker):
    """
    Fixed-length character-based text segmenter.
    
    Divides text by character count while attempting to preserve natural
    sentence boundaries through punctuation and whitespace detection.
    """

    def __init__(self, config: ChunkerConfig = None):
        """
        Initialize character-based segmentation engine.

        Args:
            config: Segmentation parameters (uses defaults if None)
        """
        self.config = config or ChunkerConfig()

    def chunk_text(self, text: str) -> list[str]:
        """
        Segment text by character count with boundary intelligence.
        
        Attempts to split at sentence endings (. ! ?) when near target length,
        falling back to whitespace boundaries to avoid mid-word splits.

        Args:
            text: Source text to segment

        Returns:
            List of segmented text chunks with preserved boundaries
        """
        if not text or len(text) <= self.config.chunk_size:
            return [text] if text else []

        segments = []
        current_pos = 0
        
        while current_pos < len(text):
            # Calculate target endpoint for this segment
            target_end = min(current_pos + self.config.chunk_size, len(text))
            
            if target_end < len(text):
                # Search for optimal boundary within trailing window
                boundary_found = False
                
                # Priority 1: Sentence terminators within last 100 chars
                for terminator in [".", "!", "?"]:
                    last_occurrence = text.rfind(terminator, current_pos, target_end)
                    if last_occurrence > target_end - 100:
                        target_end = last_occurrence + 1
                        boundary_found = True
                        break
                
                # Priority 2: Whitespace boundary if no sentence end found
                if not boundary_found:
                    last_space = text.rfind(" ", current_pos, target_end)
                    if last_space > current_pos:
                        target_end = last_space + 1

            segments.append(text[current_pos:target_end].strip())
            current_pos = target_end - self.config.chunk_overlap

        return segments
