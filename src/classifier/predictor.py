"""
Task Complexity Classifier using Logistic Regression
"""

import pickle
import os
from typing import Dict, Any, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import json

from src.models.routing import ComplexityClass
from src.classifier.embedding import EmbeddingModel
from src.classifier.features import FeatureExtractor
from src.config import settings
from src.utils.logging import get_logger

logger = get_logger(__name__)


class TaskClassifier:
    """
    Logistic regression classifier for task complexity prediction.
    Uses embeddings + engineered features for classification.
    """
    
    MODEL_PATH = "./ml/models/classifier_v1.pkl"
    
    def __init__(self):
        self.model: LogisticRegression | None = None
        self.scaler: StandardScaler | None = None
        self.feature_extractor = FeatureExtractor()
        self.classes = [ComplexityClass.SIMPLE, ComplexityClass.MODERATE, ComplexityClass.COMPLEX]
        self._is_trained = False
    
    async def load(self) -> None:
        """Load the classifier model."""
        if os.path.exists(self.MODEL_PATH):
            try:
                with open(self.MODEL_PATH, 'rb') as f:
                    data = pickle.load(f)
                    self.model = data['model']
                    self.scaler = data['scaler']
                    self._is_trained = True
                logger.info("Classifier model loaded successfully")
            except Exception as e:
                logger.warning(f"Failed to load classifier model: {e}. Will use rule-based fallback.")
                self._init_default_model()
        else:
            logger.info("No trained classifier found. Using rule-based fallback.")
            self._init_default_model()
    
    def _init_default_model(self) -> None:
        """Initialize a rule-based fallback classifier."""
        # Create a simple logistic regression with default weights
        self.model = LogisticRegression(max_iter=1000)
        # We'll use heuristics instead of the model
        self.scaler = StandardScaler()
        self._is_trained = False
    
    def is_ready(self) -> bool:
        """Check if classifier is ready."""
        return self.model is not None
    
    def classify(self, embedding: np.ndarray, messages: List[dict]) -> Tuple[ComplexityClass, float, str]:
        """
        Classify task complexity.
        
        Returns:
            Tuple of (complexity_class, confidence, rationale)
        """
        features = self.feature_extractor.extract_features(messages, embedding)
        
        if self._is_trained and self.model:
            # Use trained model
            return self._classify_with_model(features)
        else:
            # Use rule-based fallback
            return self._classify_rule_based(features)
    
    def _classify_with_model(self, features: Dict[str, Any]) -> Tuple[ComplexityClass, float, str]:
        """Classify using trained model."""
        # Prepare feature vector
        X = self._features_to_vector(features)
        X_scaled = self.scaler.transform([X])
        
        # Predict
        prediction = self.model.predict(X_scaled)[0]
        probabilities = self.model.predict_proba(X_scaled)[0]
        confidence = float(np.max(probabilities))
        
        complexity = ComplexityClass(prediction)
        rationale = f"Model prediction with confidence {confidence:.2f}"
        
        return complexity, confidence, rationale
    
    def _classify_rule_based(self, features: Dict[str, Any]) -> Tuple[ComplexityClass, float, str]:
        """
        Rule-based classification fallback.
        Uses heuristics to determine complexity.
        """
        score = 0
        indicators = []
        
        # Text length
        if features['estimated_tokens'] > 500:
            score += 2
            indicators.append("long context")
        elif features['estimated_tokens'] > 100:
            score += 1
            indicators.append("moderate context")
        
        # Code blocks
        if features['has_code_blocks']:
            score += 2
            indicators.append("contains code")
        
        # Questions (multiple questions suggest complexity)
        if features['question_count'] > 2:
            score += 1
            indicators.append("multiple questions")
        
        # Technical score
        if features['technical_score'] > 0.3:
            score += 2
            indicators.append("technical content")
        elif features['technical_score'] > 0.1:
            score += 1
            indicators.append("somewhat technical")
        
        # Analytical score
        if features['analytical_score'] > 0.3:
            score += 1
            indicators.append("analytical content")
        
        # Determine class based on score
        if score >= 4:
            complexity = ComplexityClass.COMPLEX
            confidence = min(0.6 + score * 0.05, 0.95)
        elif score >= 2:
            complexity = ComplexityClass.MODERATE
            confidence = min(0.7 + score * 0.05, 0.9)
        else:
            complexity = ComplexityClass.SIMPLE
            confidence = min(0.8 + (2 - score) * 0.05, 0.95)
        
        rationale = f"Rule-based: {', '.join(indicators)}" if indicators else "Simple conversational query"
        
        return complexity, confidence, rationale
    
    def _features_to_vector(self, features: Dict[str, Any]) -> np.ndarray:
        """Convert features dict to numerical vector."""
        # Use a subset of key features
        vector = [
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
        ]
        return np.array(vector)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance if model is trained."""
        if not self._is_trained or self.model is None:
            return {}
        
        feature_names = [
            'total_chars', 'total_words', 'num_messages',
            'has_code_blocks', 'code_block_count', 'has_questions',
            'question_count', 'creative_score', 'analytical_score',
            'technical_score', 'conversational_score', 'estimated_tokens'
        ]
        
        importance = self.model.coef_[0]  # For binary, use first class
        return dict(zip(feature_names, importance.tolist()))
    
    async def save(self, path: str | None = None) -> None:
        """Save the classifier model."""
        if path is None:
            path = self.MODEL_PATH
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        data = {
            'model': self.model,
            'scaler': self.scaler,
            'classes': self.classes
        }
        
        with open(path, 'wb') as f:
            pickle.dump(data, f)
        
        logger.info(f"Classifier model saved to {path}")
    
    async def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """
        Train the classifier.
        
        Args:
            X: Feature matrix (n_samples, n_features)
            y: Target labels (n_samples,)
        
        Returns:
            Training metrics
        """
        # Initialize model and scaler
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            multi_class='multinomial'
        )
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train
        self.model.fit(X_scaled, y)
        self._is_trained = True
        
        # Calculate accuracy
        train_accuracy = self.model.score(X_scaled, y)
        
        logger.info(f"Classifier trained. Accuracy: {train_accuracy:.4f}")
        
        return {
            'train_accuracy': train_accuracy,
            'n_samples': len(y),
            'n_features': X.shape[1],
            'classes': list(self.model.classes_)
        }
