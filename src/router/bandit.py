"""
Contextual Bandit Implementation (LinUCB Algorithm)
"""

import json
import os
import numpy as np
from typing import Dict, List, Tuple
import random

from src.utils.logging import get_logger

logger = get_logger(__name__)


class ContextualBandit:
    """
    Contextual Bandit using LinUCB (Linear Upper Confidence Bound) algorithm.
    Balances exploration and exploitation for provider selection.
    """
    
    def __init__(
        self,
        n_providers: int = 3,
        feature_dim: int = 10,
        exploration: float = 0.1,
        alpha: float = 1.0
    ):
        self.n_providers = n_providers
        self.feature_dim = feature_dim
        self.exploration = exploration
        self.alpha = alpha  # UCB exploration parameter
        
        # Provider names (indices)
        self.providers = ['openai', 'deepseek', 'anthropic']
        
        # LinUCB parameters per provider
        # A matrix (d x d) and b vector (d)
        self.A: Dict[str, np.ndarray] = {}
        self.A_inv: Dict[str, np.ndarray] = {}
        self.b: Dict[str, np.ndarray] = {}
        self.theta: Dict[str, np.ndarray] = {}
        
        # Statistics
        self.counts: Dict[str, int] = {p: 0 for p in self.providers}
        self.rewards: Dict[str, float] = {p: 0.0 for p in self.providers}
        
        self._initialize_matrices()
    
    def _initialize_matrices(self):
        """Initialize LinUCB matrices."""
        for provider in self.providers:
            self.A[provider] = np.eye(self.feature_dim)
            self.A_inv[provider] = np.eye(self.feature_dim)
            self.b[provider] = np.zeros(self.feature_dim)
            self.theta[provider] = np.zeros(self.feature_dim)
    
    async def select(self, context: np.ndarray) -> str:
        """
        Select a provider based on context.
        
        Args:
            context: Feature vector representing the task
        
        Returns:
            Selected provider name
        """
        # Epsilon-greedy exploration
        if random.random() < self.exploration:
            provider = random.choice(self.providers)
            logger.debug(f"Exploration: selected {provider}")
            return provider
        
        # UCB-based selection
        ucb_scores = {}
        
        for provider in self.providers:
            # Calculate UCB score
            theta = self.theta[provider]
            A_inv = self.A_inv[provider]
            
            # Expected reward
            expected_reward = np.dot(theta, context)
            
            # Confidence interval
            confidence = self.alpha * np.sqrt(np.dot(context, np.dot(A_inv, context)))
            
            # UCB score
            ucb_scores[provider] = expected_reward + confidence
        
        # Select provider with highest UCB score
        best_provider = max(ucb_scores, key=ucb_scores.get)
        logger.debug(f"Exploitation: selected {best_provider} with score {ucb_scores[best_provider]:.4f}")
        
        return best_provider
    
    async def update(self, provider: str, reward: float, context: np.ndarray | None = None):
        """
        Update bandit with observed reward.
        
        Args:
            provider: The provider that was selected
            reward: The observed reward (0-1, higher is better)
            context: The context vector (optional, uses default if not provided)
        """
        if provider not in self.providers:
            logger.warning(f"Unknown provider: {provider}")
            return
        
        # Default context if not provided
        if context is None:
            context = np.ones(self.feature_dim) / self.feature_dim
        
        # Ensure context is right shape
        context = np.array(context)
        if len(context) != self.feature_dim:
            # Pad or truncate
            if len(context) < self.feature_dim:
                context = np.pad(context, (0, self.feature_dim - len(context)))
            else:
                context = context[:self.feature_dim]
        
        # Update A and b
        self.A[provider] += np.outer(context, context)
        self.b[provider] += reward * context
        
        # Update A_inv efficiently using Sherman-Morrison formula
        # For simplicity, we recompute inverse
        try:
            self.A_inv[provider] = np.linalg.inv(self.A[provider])
        except np.linalg.LinAlgError:
            logger.warning(f"Singular matrix for {provider}, using pseudoinverse")
            self.A_inv[provider] = np.linalg.pinv(self.A[provider])
        
        # Update theta
        self.theta[provider] = np.dot(self.A_inv[provider], self.b[provider])
        
        # Update statistics
        self.counts[provider] += 1
        self.rewards[provider] += reward
        
        logger.debug(f"Updated {provider}: reward={reward:.4f}, count={self.counts[provider]}")
    
    async def load(self, path: str) -> bool:
        """Load bandit state from file."""
        if not os.path.exists(path):
            logger.info(f"No saved bandit state found at {path}")
            return False
        
        try:
            with open(path, 'r') as f:
                data = json.load(f)
            
            self.providers = data.get('providers', self.providers)
            self.exploration = data.get('exploration', self.exploration)
            self.alpha = data.get('alpha', self.alpha)
            
            # Load matrices
            for provider in self.providers:
                if provider in data.get('A', {}):
                    self.A[provider] = np.array(data['A'][provider])
                    self.A_inv[provider] = np.array(data['A_inv'][provider])
                    self.b[provider] = np.array(data['b'][provider])
                    self.theta[provider] = np.array(data['theta'][provider])
            
            self.counts = data.get('counts', self.counts)
            self.rewards = data.get('rewards', self.rewards)
            
            logger.info(f"Bandit state loaded from {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load bandit state: {e}")
            self._initialize_matrices()
            return False
    
    async def save(self, path: str) -> bool:
        """Save bandit state to file."""
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            data = {
                'providers': self.providers,
                'feature_dim': self.feature_dim,
                'exploration': self.exploration,
                'alpha': self.alpha,
                'A': {p: self.A[p].tolist() for p in self.providers},
                'A_inv': {p: self.A_inv[p].tolist() for p in self.providers},
                'b': {p: self.b[p].tolist() for p in self.providers},
                'theta': {p: self.theta[p].tolist() for p in self.providers},
                'counts': self.counts,
                'rewards': self.rewards
            }
            
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)
            
            logger.info(f"Bandit state saved to {path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save bandit state: {e}")
            return False
    
    def get_statistics(self) -> Dict:
        """Get bandit statistics."""
        stats = {
            'providers': {},
            'exploration_rate': self.exploration,
            'total_selections': sum(self.counts.values())
        }
        
        for provider in self.providers:
            avg_reward = self.rewards[provider] / max(self.counts[provider], 1)
            stats['providers'][provider] = {
                'count': self.counts[provider],
                'avg_reward': round(avg_reward, 4),
                'selection_rate': self.counts[provider] / max(sum(self.counts.values()), 1)
            }
        
        return stats
    
    def set_exploration(self, rate: float):
        """Set exploration rate."""
        self.exploration = max(0.0, min(1.0, rate))
        logger.info(f"Exploration rate set to {self.exploration}")
