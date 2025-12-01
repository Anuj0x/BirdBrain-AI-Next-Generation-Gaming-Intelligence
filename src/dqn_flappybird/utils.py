"""Utility functions and helpers for DQN-FlappyBird."""

import os
import random
from pathlib import Path
from typing import Optional, Union, Tuple, Any

import numpy as np
import torch


def get_device(device: str = "auto") -> torch.device:
    """Get the appropriate device for training/inference."""
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    return torch.device(device)


def set_seed(seed: Optional[int] = None) -> None:
    """Set random seeds for reproducibility."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def preprocess_image(image: np.ndarray,
                    size: Tuple[int, int] = (84, 84),
                    grayscale: bool = True) -> np.ndarray:
    """Preprocess image for neural network input."""
    import cv2

    # Resize
    image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)

    # Convert to grayscale if needed
    if grayscale and len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        image = np.expand_dims(image, axis=-1)

    # Normalize
    image = image.astype(np.float32) / 255.0

    return image


def create_stacked_frames(frames: list, stack_size: int = 4) -> np.ndarray:
    """Stack multiple frames for temporal context."""
    if len(frames) < stack_size:
        # Pad with first frame
        first_frame = frames[0]
        while len(frames) < stack_size:
            frames.insert(0, first_frame)

    # Stack frames
    stacked = np.concatenate(frames[-stack_size:], axis=-1)
    return stacked


class RunningAverage:
    """Running average calculator."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.values = []

    def update(self, value: float) -> float:
        """Add value and return current average."""
        self.values.append(value)
        if len(self.values) > self.window_size:
            self.values.pop(0)
        return np.mean(self.values)

    def get_average(self) -> float:
        """Get current running average."""
        return np.mean(self.values) if self.values else 0.0

    def reset(self) -> None:
        """Reset the running average."""
        self.values.clear()


def save_checkpoint(model: torch.nn.Module,
                   optimizer: torch.optim.Optimizer,
                   episode: int,
                   rewards: list,
                   path: Union[str, Path]) -> None:
    """Save training checkpoint."""
    checkpoint = {
        'episode': episode,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'rewards': rewards,
        'timestamp': str(Path(path).stat().st_mtime) if Path(path).exists() else None,
    }
    torch.save(checkpoint, path)


def load_checkpoint(path: Union[str, Path],
                   model: torch.nn.Module,
                   optimizer: Optional[torch.optim.Optimizer] = None) -> dict:
    """Load training checkpoint."""
    checkpoint = torch.load(path)

    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    return {
        'episode': checkpoint['episode'],
        'rewards': checkpoint.get('rewards', []),
    }


def linear_schedule(start_e: float, end_e: float, duration: int, t: int) -> float:
    """Linear schedule for epsilon decay."""
    return start_e + (end_e - start_e) * min(t / duration, 1.0)


def exponential_schedule(start_e: float, end_e: float, decay_rate: float, t: int) -> float:
    """Exponential schedule for epsilon decay."""
    return max(end_e, start_e * (decay_rate ** t))


def compute_huber_loss(x: torch.Tensor, y: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Compute Huber loss (smooth L1 loss)."""
    abs_diff = torch.abs(x - y)
    quadratic = torch.clamp(abs_diff, max=delta)
    linear = abs_diff - quadratic
    return 0.5 * quadratic ** 2 + delta * linear


def soft_update(target: torch.nn.Module, source: torch.nn.Module, tau: float) -> None:
    """Soft update target network parameters."""
    for target_param, param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * param.data + (1.0 - tau) * target_param.data)


def hard_update(target: torch.nn.Module, source: torch.nn.Module) -> None:
    """Hard update target network parameters."""
    target.load_state_dict(source.state_dict())
