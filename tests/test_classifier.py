"""Tests for classifier."""
import pytest
from src.classifier.predictor import TaskClassifier


def test_classifier_creation():
    """Test classifier can be created."""
    classifier = TaskClassifier()
    assert classifier is not None


def test_classify_simple_task():
    """Test classification of simple query."""
    classifier = TaskClassifier()
    result = classifier.classify("What is 2+2?")
    assert result.complexity in ["simple", "moderate", "complex"]
    assert 0 <= result.confidence <= 1
