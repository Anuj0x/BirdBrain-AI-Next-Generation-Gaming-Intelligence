"""Double DQN Agent Implementation."""

from typing import Dict, Any, Optional, Tuple, List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from .base_agent import BaseAgent
from ..models.builder import build_model
from ..buffers.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from ..utils import soft_update, compute_huber_loss


class DoubleDQNAgent(BaseAgent):
    """Modern Double DQN Agent with advanced features."""

    def __init__(self, config: Dict[str, Any], num_actions: int, device: torch.device):
        """Initialize Double DQN Agent."""
        super().__init__(num_actions, config, device)

        # Build neural networks
        self.q_network = build_model(config.model, num_actions).to(device)
        self.target_network = build_model(config.model, num_actions).to(device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        # Setup optimizer and scheduler
        self.optimizer = self._build_optimizer()
        self.lr_scheduler = self._build_scheduler()

        # Setup replay buffer
        if getattr(config.buffer, 'prioritized', False):
            self.replay_buffer = PrioritizedReplayBuffer(
                capacity=config.buffer.size,
                alpha=config.buffer.alpha,
                beta=config.buffer.beta,
                beta_increment=getattr(config.buffer, 'beta_increment', 1e-6)
            )
        else:
            self.replay_buffer = ReplayBuffer(capacity=config.buffer.size)

        # Training parameters
        self.gamma = config.training.discount_factor
        self.batch_size = config.training.batch_size
        self.target_update_freq = config.training.target_update_freq
        self.grad_clip = config.training.gradient_clipping

        # Loss function
        loss_fn = getattr(config.training, 'loss_fn', 'mse')
        if loss_fn == 'huber':
            self.criterion = lambda x, y: compute_huber_loss(x, y, getattr(config.training, 'loss_delta', 1.0))
        elif loss_fn == 'smooth_l1':
            self.criterion = nn.SmoothL1Loss()
        else:  # mse
            self.criterion = nn.MSELoss()

        # Target network update parameters
        self.tau = getattr(config.training, 'tau', 1.0)  # 1.0 for hard update, <1.0 for soft update
        self.steps_since_target_update = 0

        # Training step counter
        self.train_step = 0

    def _build_optimizer(self) -> optim.Optimizer:
        """Build optimizer from config."""
        optimizer_config = self.config.training.optimizer
        optimizer_type = optimizer_config.type.lower()

        if optimizer_type == 'adam':
            return optim.Adam(
                self.q_network.parameters(),
                lr=optimizer_config.lr,
                eps=getattr(optimizer_config, 'eps', 1e-8),
                weight_decay=getattr(optimizer_config, 'weight_decay', 0)
            )
        elif optimizer_type == 'adamw':
            return optim.AdamW(
                self.q_network.parameters(),
                lr=optimizer_config.lr,
                eps=getattr(optimizer_config, 'eps', 1e-8),
                weight_decay=getattr(optimizer_config, 'weight_decay', 1e-2),
                betas=getattr(optimizer_config, 'betas', [0.9, 0.999])
            )
        elif optimizer_type == 'rmsprop':
            return optim.RMSprop(
                self.q_network.parameters(),
                lr=optimizer_config.lr,
                momentum=getattr(optimizer_config, 'momentum', 0.0),
                eps=getattr(optimizer_config, 'eps', 1e-8),
                weight_decay=getattr(optimizer_config, 'weight_decay', 0)
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

    def _build_scheduler(self) -> Optional[CosineAnnealingLR]:
        """Build learning rate scheduler."""
        scheduler_config = getattr(self.config.training, 'lr_scheduler', None)
        if scheduler_config is None:
            return None

        scheduler_type = scheduler_config.type.lower()
        if scheduler_type == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=getattr(scheduler_config, 'T_max', 100000),
                eta_min=getattr(scheduler_config, 'eta_min', 1e-6)
            )
        elif scheduler_type == 'cosine_with_warmup':
            # Custom cosine with warmup (simplified)
            warmup_steps = getattr(scheduler_config, 'warmup_steps', 1000)
            T_max = getattr(scheduler_config, 'T_max', 100000)
            return CosineAnnealingLR(self.optimizer, T_max=T_max)

        return None

    def act(self, state: np.ndarray, training: bool = True) -> int:
        """Select action using epsilon-greedy policy."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_space)

        # Convert state to tensor
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        # Get Q-values
        with torch.no_grad():
            q_values = self.q_network(state_tensor)

        # Select action with highest Q-value
        action = q_values.argmax(dim=1).item()
        return action

    def remember(self, state: np.ndarray, action: int, reward: float,
                 next_state: np.ndarray, done: bool) -> None:
        """Store experience in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def learn(self) -> Dict[str, float]:
        """Perform one learning step."""
        if len(self.replay_buffer) < self.batch_size:
            return {}

        # Sample batch
        if hasattr(self.replay_buffer, 'sample_prioritized'):
            batch = self.replay_buffer.sample(self.batch_size)
            states, actions, rewards, next_states, dones, indices, weights = batch
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            batch = self.replay_buffer.sample(self.batch_size)
            states, actions, rewards, next_states, dones = batch
            weights = torch.ones(self.batch_size, device=self.device)

        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        current_q_values = self.q_network(states)
        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target Q values (Double DQN)
        with torch.no_grad():
            # Use online network to select actions
            next_actions = self.q_network(next_states).argmax(dim=1, keepdim=True)

            # Use target network to evaluate actions
            next_q_values = self.target_network(next_states)
            next_q = next_q_values.gather(1, next_actions).squeeze(1)

        # Compute target Q-values
        target_q = rewards + (1 - dones) * self.gamma * next_q

        # Compute loss
        td_errors = target_q - current_q
        if hasattr(self.replay_buffer, 'sample_prioritized'):
            loss = (weights * self.criterion(current_q, target_q)).mean()
        else:
            loss = self.criterion(current_q, target_q)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping
        if self.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), self.grad_clip)

        self.optimizer.step()

        # Update priorities if using prioritized replay
        if hasattr(self.replay_buffer, 'update_priorities'):
            priorities = (torch.abs(td_errors) + 1e-6).detach().cpu().numpy()
            self.replay_buffer.update_priorities(indices, priorities)

        # Update target network
        self.steps_since_target_update += 1
        if self.steps_since_target_update >= self.target_update_freq:
            if self.tau < 1.0:
                # Soft update
                soft_update(self.target_network, self.q_network, self.tau)
            else:
                # Hard update
                self.target_network.load_state_dict(self.q_network.state_dict())
            self.steps_since_target_update = 0

        # Update learning rate scheduler
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        # Update epsilon
        self.update_epsilon()

        self.train_step += 1

        return {
            'loss': loss.item(),
            'q_mean': current_q.mean().item(),
            'q_max': current_q.max().item(),
            'q_min': current_q.min().item(),
            'epsilon': self.epsilon,
            'lr': self.optimizer.param_groups[0]['lr']
        }

    def save(self, path: str) -> None:
        """Save agent state."""
        super().save(path)

        checkpoint = {
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'lr_scheduler': self.lr_scheduler.state_dict() if self.lr_scheduler else None,
            'train_step': self.train_step,
            'steps_since_target_update': self.steps_since_target_update,
        }

        # Save full checkpoint
        full_checkpoint = {**torch.load(path), **checkpoint}
        torch.save(full_checkpoint, path)

    def load(self, path: str) -> None:
        """Load agent state."""
        super().load(path)

        checkpoint = torch.load(path)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])

        if self.lr_scheduler and checkpoint.get('lr_scheduler'):
            self.lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])

        self.train_step = checkpoint.get('train_step', 0)
        self.steps_since_target_update = checkpoint.get('steps_since_target_update', 0)
