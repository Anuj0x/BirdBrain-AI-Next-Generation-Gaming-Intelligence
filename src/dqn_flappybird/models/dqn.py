"""Modern DQN Network Architectures for Flappy Bird."""

from typing import Tuple, List, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


class DQNNetwork(nn.Module):
    """Modern CNN Architecture for Deep Q-Learning."""

    def __init__(self,
                 input_shape: Tuple[int, ...],
                 num_actions: int,
                 hidden_dims: List[int] = [32, 64, 64],
                 classifier_dims: List[int] = [512]):
        """Initialize DQN Network.

        Args:
            input_shape: Input tensor shape (C, H, W)
            num_actions: Number of possible actions
            hidden_dims: Hidden layer dimensions for CNN
            classifier_dims: Hidden layer dimensions for classifier
        """
        super(DQNNetwork, self).__init__()

        self.input_shape = input_shape
        self.num_actions = num_actions

        # Feature extraction layers
        self.features = self._build_features(hidden_dims)

        # Compute feature size dynamically
        feature_size = self._get_feature_size()

        # Classifier layers
        self.classifier = self._build_classifier(feature_size, classifier_dims, num_actions)

        # Initialize weights
        self._initialize_weights()

    def _build_features(self, hidden_dims: List[int]) -> nn.Sequential:
        """Build convolutional feature extraction layers."""
        layers = []
        in_channels = self.input_shape[0]

        for i, out_channels in enumerate(hidden_dims):
            layers.extend([
                nn.Conv2d(in_channels, out_channels,
                         kernel_size=3, stride=1, padding=1,
                         bias=False),  # Bias=False when using BN
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])

            # Add pooling every other layer
            if i % 2 == 1:
                layers.append(nn.MaxPool2d(2))

            in_channels = out_channels

        # Global average pooling
        layers.append(nn.AdaptiveAvgPool2d((7, 7)))
        return nn.Sequential(*layers)

    def _build_classifier(self, feature_size: int,
                         hidden_dims: List[int],
                         num_actions: int) -> nn.Sequential:
        """Build classification layers."""
        layers = []
        in_features = feature_size

        for out_features in hidden_dims:
            layers.extend([
                nn.Linear(in_features, out_features, bias=False),
                nn.BatchNorm1d(out_features),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            ])
            in_features = out_features

        # Output layer
        layers.append(nn.Linear(in_features, num_actions))
        return nn.Sequential(*layers)

    def _get_feature_size(self) -> int:
        """Compute output size of feature extractor."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, *self.input_shape)
            features = self.features(dummy_input)
            return features.numel() // features.size(0)

    def _initialize_weights(self) -> None:
        """Initialize network weights using modern techniques."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                # Kaiming initialization for conv layers
                init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, nn.BatchNorm2d):
                # BatchNorm initialization
                init.constant_(module.weight, 1)
                init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                # Xavier initialization for linear layers
                init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through network."""
        # Ensure input is float
        x = x.float()

        # Feature extraction
        features = self.features(x)

        # Flatten
        features = features.view(features.size(0), -1)

        # Classification
        output = self.classifier(features)
        return output


class DuelingDQNNetwork(nn.Module):
    """Dueling DQN Architecture separating value and advantage streams."""

    def __init__(self,
                 input_shape: Tuple[int, ...],
                 num_actions: int,
                 hidden_dims: List[int] = [32, 64, 64],
                 value_dims: List[int] = [512],
                 advantage_dims: List[int] = [512]):
        """Initialize Dueling DQN Network.

        Args:
            input_shape: Input tensor shape (C, H, W)
            num_actions: Number of possible actions
            hidden_dims: Hidden layer dimensions for shared CNN
            value_dims: Hidden layer dimensions for value stream
            advantage_dims: Hidden layer dimensions for advantage stream
        """
        super(DuelingDQNNetwork, self).__init__()

        self.input_shape = input_shape
        self.num_actions = num_actions

        # Shared feature extraction
        self.features = self._build_features(hidden_dims)
        feature_size = self._get_feature_size()

        # Value stream
        self.value_stream = self._build_stream(feature_size, value_dims, 1)

        # Advantage stream
        self.advantage_stream = self._build_stream(feature_size, advantage_dims, num_actions)

        # Initialize weights
        self._initialize_weights()

    def _build_features(self, hidden_dims: List[int]) -> nn.Sequential:
        """Build shared convolutional feature layers."""
        layers = []
        in_channels = self.input_shape[0]

        for i, out_channels in enumerate(hidden_dims):
            layers.extend([
                nn.Conv2d(in_channels, out_channels,
                         kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ])

            if i % 2 == 1:
                layers.append(nn.MaxPool2d(2))

            in_channels = out_channels

        layers.append(nn.AdaptiveAvgPool2d((7, 7)))
        return nn.Sequential(*layers)

    def _build_stream(self, input_size: int,
                     hidden_dims: List[int],
                     output_size: int) -> nn.Sequential:
        """Build value or advantage stream."""
        layers = []
        in_features = input_size

        for out_features in hidden_dims:
            layers.extend([
                nn.Linear(in_features, out_features, bias=False),
                nn.LayerNorm(out_features),
                nn.ReLU(inplace=True),
                nn.Dropout(0.2),
            ])
            in_features = out_features

        layers.append(nn.Linear(in_features, output_size))
        return nn.Sequential(*layers)

    def _get_feature_size(self) -> int:
        """Compute feature size after convolution."""
        with torch.no_grad():
            dummy_input = torch.zeros(1, *self.input_shape)
            features = self.features(dummy_input)
            return features.numel() // features.size(0)

    def _initialize_weights(self) -> None:
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(module, (nn.BatchNorm2d, nn.LayerNorm)):
                init.constant_(module.weight, 1)
                init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with dueling architecture."""
        x = x.float()

        # Shared feature extraction
        features = self.features(x)
        features = features.view(features.size(0), -1)

        # Value and advantage streams
        value = self.value_stream(features)  # (batch, 1)
        advantage = self.advantage_stream(features)  # (batch, num_actions)

        # Combine streams: Q = V + (A - mean(A))
        q_values = value + (advantage - advantage.mean(dim=1, keepdim=True))

        return q_values


class ResidualBlock(nn.Module):
    """Residual block for deeper networks."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super(ResidualBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut connection
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        out += self.shortcut(residual)
        out = self.relu(out)

        return out
