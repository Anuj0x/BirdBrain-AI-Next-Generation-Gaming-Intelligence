"""Flappy Bird Environment Wrapper."""

from typing import Dict, Any, Optional, Tuple, List
import os
import numpy as np
import gymnasium as gym
from gymnasium import spaces

# Disable pygame display
os.environ["SDL_VIDEODRIVER"] = "dummy"

try:
    from ple.games.flappybird import FlappyBird as PLEFlappyBird
    from ple import PLE
    PLE_AVAILABLE = True
except ImportError:
    PLE_AVAILABLE = False


class FlappyBirdEnv(gym.Env):
    """Modern Flappy Bird environment wrapper using Gymnasium interface."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    def __init__(self, config: Dict[str, Any]):
        """Initialize Flappy Bird environment."""
        super().__init__()

        if not PLE_AVAILABLE:
            raise ImportError("PLE (PyGame Learning Environment) is required. Install with: pip install ple")

        # Environment configuration
        self.config = config
        self.screen_width = 84
        self.screen_height = 84

        # Action space: 0 = no flap, 1 = flap
        self.action_space = spaces.Discrete(2)

        # Observation space: stacked grayscale frames
        self.observation_space = spaces.Box(
            low=0, high=1,
            shape=(4, self.screen_height, self.screen_width),
            dtype=np.float32
        )

        # Initialize PLE environment
        reward_values = self.config.get('reward_shaping', {
            'positive': 1.0,
            'tick': 0.1,
            'loss': -1.0
        })

        game = PLEFlappyBird()
        self.env = PLE(
            game,
            display_screen=False,
            reward_values=reward_values,
            fps=30,
            frame_skip=1,
            num_steps=1
        )

        # Frame stacking
        self.frame_stack = []
        self.max_stack_size = 4

        # Episode tracking
        self.episode_reward = 0
        self.episode_length = 0

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment and return initial observation."""
        super().reset(seed=seed)

        # Reset PLE environment
        self.env.reset_game()

        # Initial action to start the game (no flap)
        self.env.act(0)

        # Get initial screen
        initial_screen = self._preprocess_screen(self.env.getScreenGrayscale())
        state = self._get_stacked_frames(initial_screen)

        # Reset episode tracking
        self.episode_reward = 0
        self.episode_length = 0

        info = {
            'episode': {'r': 0, 'l': 0, 't': 0},
        }

        return state, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute action and return next observation, reward, done, info."""
        # Convert action to PLE format (action 0 = no flap, action 1 = flap)
        ple_action = 119 if action == 1 else 0  # 119 is the flap action in PLE

        # Execute action
        reward = self.env.act(ple_action)

        # Get new screen
        screen = self._preprocess_screen(self.env.getScreenGrayscale())

        # Update frame stack
        next_state = self._get_stacked_frames(screen)

        # Check if episode is done
        done = self.env.game_over()
        truncated = self.episode_length >= self.config.get('max_episode_steps', 10000)

        # Update episode statistics
        self.episode_reward += reward
        self.episode_length += 1

        # Additional info
        info = {
            'episode': {
                'r': self.episode_reward,
                'l': self.episode_length,
                't': self.episode_length
            },
            'game_over': done,
        }

        return next_state, reward, done, truncated, info

    def render(self) -> Optional[np.ndarray]:
        """Render the environment."""
        if self.config.get('render_mode') == "rgb_array":
            return self.env.getScreenRGB()
        return None

    def close(self):
        """Close the environment."""
        pass  # PLE handles cleanup automatically

    def _preprocess_screen(self, screen: np.ndarray) -> np.ndarray:
        """Preprocess game screen for neural network input."""
        import cv2

        # Resize to network input size
        screen = cv2.resize(screen, (self.screen_width, self.screen_height),
                           interpolation=cv2.INTER_LINEAR)

        # Convert to grayscale if needed
        if len(screen.shape) == 3:
            screen = cv2.cvtColor(screen, cv2.COLOR_RGB2GRAY)

        # Ensure single channel
        if len(screen.shape) == 2:
            screen = np.expand_dims(screen, axis=-1)

        # Normalize to [0, 1]
        screen = screen.astype(np.float32) / 255.0

        return screen

    def _get_stacked_frames(self, frame: np.ndarray) -> np.ndarray:
        """Maintain stack of frames for temporal context."""
        # Add new frame to stack
        self.frame_stack.append(frame)

        # Limit stack size
        if len(self.frame_stack) > self.max_stack_size:
            self.frame_stack.pop(0)

        # Stack frames (channel dimension)
        if len(self.frame_stack) < self.max_stack_size:
            # Pad with first frame if not enough frames
            first_frame = self.frame_stack[0]
            while len(self.frame_stack) < self.max_stack_size:
                self.frame_stack.insert(0, first_frame.copy())

        # Stack along channel dimension
        stacked = np.concatenate(self.frame_stack, axis=-1)

        # Transpose to (C, H, W) format
        return stacked.transpose(2, 0, 1)
