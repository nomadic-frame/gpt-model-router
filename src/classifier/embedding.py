"""
Sentence Transformers Embedding Wrapper
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List
import hashlib

from src.utils.logging import get_logger

logger = get_logger(__name__)


class EmbeddingModel:
    """Wrapper for sentence-transformers embedding model."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model: SentenceTransformer | None = None
        self._embedding_cache: dict = {}
        self._max_cache_size = 10000
        
    def load(self) -> None:
        """Load the embedding model."""
        if self.model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            try:
                self.model = SentenceTransformer(self.model_name)
                logger.info(f"Embedding model loaded successfully. Dimension: {self.get_dimension()}")
            except Exception as e:
                logger.error(f"Failed to load embedding model: {e}")
                raise
    
    def is_ready(self) -> bool:
        """Check if model is loaded and ready."""
        return self.model is not None
    
    def get_dimension(self) -> int:
        """Get embedding dimension."""
        if self.model is None:
            return 0
        return self.model.get_sentence_embedding_dimension()
    
    def embed(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        self.load()
        
        # Check cache
        cache_key = hashlib.md5(text.encode()).hexdigest()
        if cache_key in self._embedding_cache:
            return self._embedding_cache[cache_key]
        
        # Generate embedding
        embedding = self.model.encode(text, convert_to_numpy=True)
        
        # Cache result
        if len(self._embedding_cache) < self._max_cache_size:
            self._embedding_cache[cache_key] = embedding
        
        return embedding
    
    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        self.load()
        return self.model.encode(texts, convert_to_numpy=True, batch_size=32)
    
    def embed_request(self, messages: List[dict]) -> np.ndarray:
        """
        Generate embedding for a chat completion request.
        Concatenates all message content for embedding.
        """
        # Concatenate all message content
        text_parts = []
        for msg in messages:
            content = msg.get("content", "")
            role = msg.get("role", "")
            if content:
                text_parts.append(f"{role}: {content}")
        
        full_text = "\n".join(text_parts)
        return self.embed(full_text)
    
    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings."""
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return dot_product / (norm1 * norm2)
    
    def clear_cache(self) -> None:
        """Clear the embedding cache."""
        self._embedding_cache.clear()
        logger.info("Embedding cache cleared")
