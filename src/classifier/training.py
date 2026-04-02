"""
Model Training Pipeline
"""

import numpy as np
from typing import List, Dict, Any
import json
import os

from src.classifier.predictor import TaskClassifier
from src.classifier.embedding import EmbeddingModel
from src.classifier.features import FeatureExtractor
from src.models.routing import ComplexityClass
from src.utils.logging import get_logger

logger = get_logger(__name__)


class TrainingPipeline:
    """Pipeline for training the task classifier."""
    
    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.feature_extractor = FeatureExtractor()
    
    def generate_synthetic_data(self, n_samples: int = 1000) -> tuple:
        """
        Generate synthetic training data.
        
        Returns:
            Tuple of (features_list, labels_list)
        """
        logger.info(f"Generating {n_samples} synthetic training samples...")
        
        simple_examples = [
            "Hello, how are you?",
            "What's the weather like?",
            "Tell me a joke",
            "Hi there!",
            "Thanks for your help",
            "What time is it?",
            "Good morning",
            "Can you help me?",
            "I have a question",
            "Explain this briefly",
        ]
        
        moderate_examples = [
            "Explain how photosynthesis works in plants",
            "What are the main differences between Python and JavaScript?",
            "Write a summary of World War 2",
            "How does a car engine work?",
            "Compare iOS and Android",
            "What is machine learning?",
            "Explain the water cycle",
            "How do vaccines work?",
            "What caused the Great Depression?",
            "Describe the process of making cheese",
        ]
        
        complex_examples = [
            "Write a Python function to implement a red-black tree with insertion and deletion",
            "Analyze the economic impact of climate change on developing nations over the next 50 years",
            "Debug this complex React component that's causing memory leaks: [code]",
            "Design a distributed database system that handles eventual consistency",
            "Explain quantum computing and how it differs from classical computing in detail",
            "Implement a neural network from scratch with backpropagation",
            "Compare and contrast Kantian ethics, utilitarianism, and virtue ethics",
            "Optimize this SQL query that's scanning millions of rows: [code]",
            "Write a comprehensive business plan for a SaaS startup in the AI space",
            "Analyze the geopolitical implications of China's Belt and Road Initiative",
        ]
        
        features_list = []
        labels_list = []
        
        # Simple examples
        n_simple = n_samples // 3
        for text in np.random.choice(simple_examples, n_simple):
            embedding = self.embedding_model.embed(text)
            features = self.feature_extractor.extract_features(
                [{"role": "user", "content": text}],
                embedding
            )
            features_list.append(self._features_to_vector(features))
            labels_list.append(ComplexityClass.SIMPLE.value)
        
        # Moderate examples
        n_moderate = n_samples // 3
        for text in np.random.choice(moderate_examples, n_moderate):
            embedding = self.embedding_model.embed(text)
            features = self.feature_extractor.extract_features(
                [{"role": "user", "content": text}],
                embedding
            )
            features_list.append(self._features_to_vector(features))
            labels_list.append(ComplexityClass.MODERATE.value)
        
        # Complex examples
        n_complex = n_samples - n_simple - n_moderate
        for text in np.random.choice(complex_examples, n_complex):
            embedding = self.embedding_model.embed(text)
            features = self.feature_extractor.extract_features(
                [{"role": "user", "content": text}],
                embedding
            )
            features_list.append(self._features_to_vector(features))
            labels_list.append(ComplexityClass.COMPLEX.value)
        
        X = np.array(features_list)
        y = np.array(labels_list)
        
        # Shuffle
        indices = np.random.permutation(len(y))
        X = X[indices]
        y = y[indices]
        
        logger.info(f"Generated {len(y)} synthetic samples")
        return X, y
    
    def _features_to_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert features dict to numerical vector."""
        return np.array([
            features['total_chars'],
            features['total_words'],
            features['num_messages'],
            int(features['has_code_blocks']),
            features['code_block_count'],
            int(features['has_questions']),
            features['question_count'],
            features['creative_score'],
            features['analytical_score'],
            features['technical_score'],
            features['conversational_score'],
            features['estimated_tokens'],
        ])
    
    async def train_classifier(self, X: np.ndarray, y: np.ndarray) -> TaskClassifier:
        """Train and return a new classifier."""
        classifier = TaskClassifier()
        metrics = await classifier.train(X, y)
        logger.info(f"Training complete: {metrics}")
        return classifier
    
    async def run_full_training(self, n_samples: int = 1000, save_path: str | None = None) -> Dict[str, Any]:
        """Run the full training pipeline."""
        # Generate data
        X, y = self.generate_synthetic_data(n_samples)
        
        # Train
        classifier = await self.train_classifier(X, y)
        
        # Save
        await classifier.save(save_path)
        
        return {
            'n_samples': len(y),
            'model_path': save_path or classifier.MODEL_PATH,
            'classes': list(set(y))
        }
