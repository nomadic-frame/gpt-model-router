"""
Feature Extraction from Requests
"""

import re
from typing import List, Dict, Any
import numpy as np

from src.utils.logging import get_logger

logger = get_logger(__name__)


class FeatureExtractor:
    """Extract features from chat completion requests."""
    
    # Complexity indicators
    CODE_BLOCK_PATTERN = re.compile(r'```[\s\S]*?```|`[^`]+`')
    QUESTION_PATTERN = re.compile(r'\?')
    NUMBER_PATTERN = re.compile(r'\d+')
    URL_PATTERN = re.compile(r'https?://[^\s]+')
    
    # Task type keywords
    CREATIVE_KEYWORDS = ['write', 'create', 'generate', 'story', 'poem', 'creative', 'imagine']
    ANALYTICAL_KEYWORDS = ['analyze', 'compare', 'evaluate', 'assess', 'explain', 'why', 'how']
    TECHNICAL_KEYWORDS = ['code', 'function', 'api', 'debug', 'error', 'programming', 'python', 'javascript']
    CONVERSATIONAL_KEYWORDS = ['hello', 'hi', 'thanks', 'please', 'help', 'what is', 'tell me']
    
    def __init__(self):
        pass
    
    def extract_features(self, messages: List[dict], embedding: np.ndarray) -> Dict[str, Any]:
        """
        Extract comprehensive features from a request.
        
        Returns:
            Dictionary of features for classification
        """
        # Concatenate all content
        full_text = self._concatenate_messages(messages)
        text_lower = full_text.lower()
        
        features = {
            # Embedding (primary feature)
            'embedding': embedding.tolist(),
            'embedding_dim': len(embedding),
            
            # Text statistics
            'total_chars': len(full_text),
            'total_words': len(full_text.split()),
            'avg_word_length': self._avg_word_length(full_text),
            
            # Message statistics
            'num_messages': len(messages),
            'num_user_messages': sum(1 for m in messages if m.get('role') == 'user'),
            'num_assistant_messages': sum(1 for m in messages if m.get('role') == 'assistant'),
            'num_system_messages': sum(1 for m in messages if m.get('role') == 'system'),
            
            # Structural indicators
            'has_code_blocks': bool(self.CODE_BLOCK_PATTERN.search(full_text)),
            'code_block_count': len(self.CODE_BLOCK_PATTERN.findall(full_text)),
            'has_questions': bool(self.QUESTION_PATTERN.search(full_text)),
            'question_count': len(self.QUESTION_PATTERN.findall(full_text)),
            'has_numbers': bool(self.NUMBER_PATTERN.search(full_text)),
            'number_count': len(self.NUMBER_PATTERN.findall(full_text)),
            'has_urls': bool(self.URL_PATTERN.search(full_text)),
            'url_count': len(self.URL_PATTERN.findall(full_text)),
            
            # Task type indicators
            'creative_score': self._keyword_score(text_lower, self.CREATIVE_KEYWORDS),
            'analytical_score': self._keyword_score(text_lower, self.ANALYTICAL_KEYWORDS),
            'technical_score': self._keyword_score(text_lower, self.TECHNICAL_KEYWORDS),
            'conversational_score': self._keyword_score(text_lower, self.CONVERSATIONAL_KEYWORDS),
            
            # Advanced indicators
            'line_count': full_text.count('\n') + 1,
            'sentence_count': len(re.split(r'[.!?]+', full_text)),
            'special_char_ratio': self._special_char_ratio(full_text),
            
            # Token estimate (rough approximation)
            'estimated_tokens': len(full_text) // 4,
        }
        
        return features
    
    def _concatenate_messages(self, messages: List[dict]) -> str:
        """Concatenate all message content."""
        parts = []
        for msg in messages:
            content = msg.get('content', '')
            if content:
                parts.append(str(content))
        return ' '.join(parts)
    
    def _avg_word_length(self, text: str) -> float:
        """Calculate average word length."""
        words = text.split()
        if not words:
            return 0.0
        return sum(len(w) for w in words) / len(words)
    
    def _keyword_score(self, text: str, keywords: List[str]) -> float:
        """Calculate keyword match score (0-1)."""
        if not keywords:
            return 0.0
        matches = sum(1 for kw in keywords if kw in text)
        return matches / len(keywords)
    
    def _special_char_ratio(self, text: str) -> float:
        """Calculate ratio of special characters."""
        if not text:
            return 0.0
        special_chars = len(re.findall(r'[^\w\s]', text))
        return special_chars / len(text)
    
    def extract_simple_features(self, messages: List[dict]) -> Dict[str, Any]:
        """Extract simplified features for quick classification."""
        full_text = self._concatenate_messages(messages)
        text_lower = full_text.lower()
        
        return {
            'total_chars': len(full_text),
            'total_words': len(full_text.split()),
            'has_code_blocks': bool(self.CODE_BLOCK_PATTERN.search(full_text)),
            'has_questions': bool(self.QUESTION_PATTERN.search(full_text)),
            'technical_score': self._keyword_score(text_lower, self.TECHNICAL_KEYWORDS),
            'analytical_score': self._keyword_score(text_lower, self.ANALYTICAL_KEYWORDS),
            'estimated_tokens': len(full_text) // 4,
        }
