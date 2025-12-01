"""Base agent interface for reinforcement learning."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch


class BaseAgent(ABC):
    """Abstract base class for RL agents."""

    def __init__(self, action_space: int, config: Dict[str, Any], device: torch.device):
        """Initialize the agent."""
        self.action_space = action_space
        self.config = config
        self.device = device

        self.epsilon = config.exploration.initial_eps
        self.epsilon_schedule = config.exploration.type

        # Track statistics
        self.reward_history: List[float] = []
        self.length_history: List[int] = []

    @abstractmethod
    def act(self, state: np.ndarray, training: bool = True) -> int:
        """Select action given current state."""
        pass

    @abstractmethod
    def remember(self, state: np.ndarray, action: int, reward: float,
                 next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay buffer."""
        pass

    @abstractmethod
    def learn(self) -> Dict[str, float]:
        """Perform learning update."""
        pass

    def update_epsilon(self) -> None:
        """Update exploration rate according to schedule."""
        if self.epsilon_schedule == 'linear':
            progress = min(len(self.reward_history) / self.config.exploration.exploration_steps, 1.0)
            self.epsilon = self.config.exploration.final_eps + (
                self.config.exploration.initial_eps - self.config.exploration.final_eps
            ) * (1 - progress)
        elif self.epsilon_schedule == 'exponential':
            decay_rate = (self.config.exploration.final_eps /
                         self.config.exploration.initial_eps) ** (
                1 / self.config.exploration.exploration_steps)
            self.epsilon = max(self.config.exploration.final_eps,
                             self.epsilon * decay_rate)

        # Ensure epsilon doesn't go below minimum
        self.epsilon = max(self.epsilon, self.config.exploration.final_eps)

    def save(self, path: str) -> None:
        """Save agent state."""
        checkpoint = {
            'config': self.config,
            'epsilon': self.epsilon,
            'reward_history': self.reward_history,
            'length_history': self.length_history,
        }
        torch.save(checkpoint, path)

    def load(self, path: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(path)
        self.epsilon = checkpoint.get('epsilon', self.epsilon)
        self.reward_history = checkpoint.get('reward_history', [])
        self.length_history = checkpoint.get('length_history', [])

    @property
    def training_steps(self) -> int:
        """Get total training steps."""
        return len(self.reward_history)

    def get_stats(self) -> Dict[str, Any]:
        """Get agent statistics."""
        if not self.reward_history:
            return {
                'mean_reward': 0.0,
                'std_reward': 0.0,
                'max_reward': 0.0,
                'mean_length': 0.0,
                'epsilon': self.epsilon,
                'training_steps': self.training_steps
            }

        return {
            'mean_reward': np.mean(self.reward_history[-100:]),
            'std_reward': np.std(self.reward_history[-100:]),
            'max_reward': max(self.reward_history),
            'mean_length': np.mean(self.length_history[-100:]),
            'epsilon': self.epsilon,
            'training_steps': self.training_steps
        }
