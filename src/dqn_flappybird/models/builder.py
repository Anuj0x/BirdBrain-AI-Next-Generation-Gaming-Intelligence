"""Model builder utilities for DQN-FlappyBird."""

from typing import Dict, Any, Tuple, Optional

from omegaconf import DictConfig

from .dqn import DQNNetwork, DuelingDQNNetwork


def build_model(config: DictConfig, num_actions: int) -> DQNNetwork:
    """Build neural network model based on configuration.

    Args:
        config: Model configuration from YAML
        num_actions: Number of possible actions

    Returns:
        Neural network model
    """
    input_shape = tuple(config.input_shape)

    if getattr(config, 'architecture', 'dqn').lower() == 'dueling':
        model = DuelingDQNNetwork(
            input_shape=input_shape,
            num_actions=num_actions,
            hidden_dims=getattr(config.features, 'hidden_dims', [32, 64, 64])
        )
    else:
        # Standard DQN
        classifier_dims = getattr(config.classifier, 'hidden_dims', [512])

        model = DQNNetwork(
            input_shape=input_shape,
            num_actions=num_actions,
            hidden_dims=getattr(config.features, 'hidden_dims', [32, 64, 64]),
            classifier_dims=classifier_dims
        )

    return model
