"""Modern Double Q-Learning Training Script for Flappy Bird."""

import logging
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from gymnasium import Env
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR

from . import agents, envs, models, utils

console = Console()
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
def set_seeds(seed: Optional[int] = None) -> None:
    """Set random seeds for reproducibility."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class DQNTrainer:
    """Modern DQN Trainer with comprehensive features."""

    def __init__(self, config: DictConfig):
        """Initialize trainer with configuration."""
        self.config = config
        self.device = utils.get_device(config.device)

        # Setup paths
        self.log_dir = Path(config.paths.log_dir)
        self.model_dir = Path(config.paths.model_dir)
        self.video_dir = Path(config.paths.video_dir)
        self.checkpoint_dir = Path(config.paths.checkpoint_dir)

        # Create directories
        for path in [self.log_dir, self.model_dir, self.video_dir, self.checkpoint_dir]:
            path.mkdir(exist_ok=True, parents=True)

        # Setup logging
        self.setup_logging()
        logger.info(f"Configuration:\n{OmegaConf.to_yaml(config)}")

        # Initialize components
        self.env = envs.FlappyBirdEnv(config.env)
        self.agent = agents.DoubleDQNAgent(config, self.env.action_space.n, self.device)

        # Setup TensorBoard
        if config.logging.tensorboard:
            self.writer = SummaryWriter(str(self.log_dir))

        # Training state
        self.episode = 0
        self.total_steps = 0
        self.best_score = float('-inf')

    def setup_logging(self) -> None:
        """Setup logging configuration."""
        logging.basicConfig(
            level=logging.INFO if not self.config.debug else logging.DEBUG,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_dir / 'training.log'),
                logging.StreamHandler()
            ]
        )

    def train(self) -> Dict[str, Any]:
        """Main training loop."""
        console.print("[bold blue]🚀 Starting DQN Training[/bold blue]")

        progress = Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            console=console,
        )

        with progress:
            main_task = progress.add_task("Training...", total=self.config.training.total_timesteps)

            while self.total_steps < self.config.training.total_timesteps:
                episode_reward, episode_length, episode_info = self._run_episode(progress)

                # Update progress
                progress.update(main_task, advance=episode_length)
                self._log_episode(episode_reward, episode_length, episode_info)

                # Periodic evaluation
                if self.episode % self.config.logging.eval_freq == 0:
                    self._evaluate(progress)

                # Periodic saving
                if self.episode % self.config.logging.save_freq == 0:
                    self._save_checkpoint()

                self.episode += 1

        console.print("[bold green]✅ Training Complete![/bold green]")
        return self._get_training_stats()

    def _run_episode(self, progress) -> Tuple[float, int, Dict[str, Any]]:
        """Run single training episode."""
        obs, info = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        episode_info = {}

        done = False
        while not done and episode_length < self.config.env.max_episode_steps:
            # Agent action
            action = self.agent.act(obs)

            # Environment step
            next_obs, reward, terminated, truncated, step_info = self.env.step(action)
            done = terminated or truncated

            # Store experience
            self.agent.remember(obs, action, reward, next_obs, done)

            # Learn if training should start
            if self.total_steps >= self.config.training.learning_starts:
                self.agent.learn()

            # Update state
            obs = next_obs
            episode_reward += reward
            episode_length += 1
            self.total_steps += 1

            # Update episode info
            episode_info.update(step_info)

        return episode_reward, episode_length, episode_info

    def _log_episode(self, reward: float, length: int, info: Dict[str, Any]) -> None:
        """Log episode results."""
        # Update best score
        if reward > self.best_score:
            self.best_score = reward

        # Log to console periodically
        if self.episode % self.config.logging.log_freq == 0:
            avg_reward = np.mean(self.agent.reward_history[-100:])
            avg_length = np.mean(self.agent.length_history[-100:])
            epsilon = self.agent.epsilon

            console.print(".2f"
                         ".2f"
                         ".4f")

        # Log to TensorBoard
        if self.config.logging.tensorboard:
            self.writer.add_scalar('train/episode_reward', reward, self.episode)
            self.writer.add_scalar('train/episode_length', length, self.episode)
            self.writer.add_scalar('train/epsilon', self.agent.epsilon, self.episode)
            self.writer.add_scalar('train/best_score', self.best_score, self.episode)

    def _evaluate(self, progress) -> Dict[str, float]:
        """Evaluate current policy."""
        eval_task = progress.add_task("Evaluating...", total=self.config.logging.eval_episodes)

        rewards = []
        lengths = []

        for _ in range(self.config.logging.eval_episodes):
            reward, length, _ = self._run_evaluation_episode()
            rewards.append(reward)
            lengths.append(length)
            progress.update(eval_task, advance=1)

        progress.remove_task(eval_task)

        eval_reward = np.mean(rewards)
        eval_length = np.mean(lengths)

        console.print(".2f"
                     ".2f")

        if self.config.logging.tensorboard:
            self.writer.add_scalar('eval/mean_reward', eval_reward, self.episode)
            self.writer.add_scalar('eval/mean_length', eval_length, self.episode)

        return {'eval_reward': eval_reward, 'eval_length': eval_length}

    def _run_evaluation_episode(self) -> Tuple[float, int, Dict[str, Any]]:
        """Run single evaluation episode (no exploration)."""
        obs, info = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        episode_info = {}

        done = False
        while not done and episode_length < self.config.env.max_episode_steps:
            action = self.agent.act(obs, training=False)
            obs, reward, terminated, truncated, step_info = self.env.step(action)
            done = terminated or truncated

            episode_reward += reward
            episode_length += 1
            episode_info.update(step_info)

        return episode_reward, episode_length, episode_info

    def _save_checkpoint(self) -> None:
        """Save training checkpoint."""
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{self.episode:06d}.pt"
        self.agent.save(checkpoint_path)
        logger.info(f"Saved checkpoint: {checkpoint_path}")

    def _get_training_stats(self) -> Dict[str, Any]:
        """Get final training statistics."""
        return {
            'total_episodes': self.episode,
            'total_steps': self.total_steps,
            'best_score': self.best_score,
            'final_eval_reward': self._evaluate(progress=None)['eval_reward'] if self.config.logging.eval_episodes > 0 else None,
        }


@hydra.main(config_path="../configs", config_name="default", version_base=None)
def main(config: DictConfig) -> None:
    """Main entry point."""
    try:
        # Set seeds
        set_seeds(config.seed)

        # Create trainer and run
        trainer = DQNTrainer(config)
        stats = trainer.train()

        # Print final results
        console.print("\n[bold green]📊 Final Results:[/bold green]")
        for key, value in stats.items():
            if value is not None:
                console.print(".2f")

    except Exception as e:
        logger.error(f"Training failed: {e}", exc_info=True)
        raise
    finally:
        # Cleanup
        if hasattr(trainer, 'env'):
            trainer.env.close()


if __name__ == "__main__":
    main()
