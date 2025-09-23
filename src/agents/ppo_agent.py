"""
Reinforcement Learning Agent for Railway Traffic Control

This module implements a sophisticated RL agent that uses Graph Neural Networks
for state representation and learns optimal train dispatching policies through
interaction with the railway simulation environment.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass
import logging
from collections import deque
import random

# RL specific imports
import gymnasium as gym
from torch.distributions import Categorical, Normal
from torch.utils.tensorboard import SummaryWriter

# Our modules
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from models.railway_gnn import HeterogeneousRailwayGNN, GraphConfig, RailwayGraphBuilder
from simulation.railway_env import RailwayEnvironment
from models.data_loader import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class RLConfig:
    """Configuration for RL agent training"""
    # Network architecture
    gnn_config: GraphConfig = None
    policy_hidden_dims: List[int] = None
    value_hidden_dims: List[int] = None
    
    # Training parameters
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coeff: float = 0.5
    entropy_coeff: float = 0.01
    max_grad_norm: float = 0.5
    
    # Training schedule
    episodes_per_update: int = 10
    epochs_per_update: int = 4
    batch_size: int = 64
    max_episodes: int = 1000
    
    # Experience replay
    buffer_size: int = 10000
    
    # Exploration
    initial_epsilon: float = 1.0
    final_epsilon: float = 0.01
    epsilon_decay: int = 500
    
    # Logging
    log_interval: int = 10
    save_interval: int = 100
    
    def __post_init__(self):
        if self.gnn_config is None:
            self.gnn_config = GraphConfig()
        if self.policy_hidden_dims is None:
            self.policy_hidden_dims = [256, 128]
        if self.value_hidden_dims is None:
            self.value_hidden_dims = [256, 128]


class PolicyNetwork(nn.Module):
    """
    Policy network that takes GNN embeddings and outputs action probabilities
    """
    
    def __init__(self, config: RLConfig, action_dim: int):
        super().__init__()
        self.config = config
        
        # GNN for state representation
        self.gnn = HeterogeneousRailwayGNN(config.gnn_config)
        
        # Calculate input dimension from GNN output
        # Global embedding + concatenated node embeddings
        gnn_output_dim = config.gnn_config.output_dim  # Global embedding
        gnn_output_dim += config.gnn_config.output_dim  # Train embeddings (max 5 trains)
        gnn_output_dim += config.gnn_config.output_dim // 2  # Station embeddings
        gnn_output_dim += config.gnn_config.output_dim // 2  # Track embeddings
        
        # Policy head
        policy_layers = []
        prev_dim = gnn_output_dim
        
        for hidden_dim in config.policy_hidden_dims:
            policy_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        policy_layers.append(nn.Linear(prev_dim, action_dim))
        self.policy_head = nn.Sequential(*policy_layers)
        
        # Action dimension for multi-discrete actions
        self.action_dim = action_dim
        
    def forward(self, hetero_data) -> Dict[str, torch.Tensor]:
        """
        Forward pass through GNN and policy network
        
        Args:
            hetero_data: Heterogeneous graph data
            
        Returns:
            Dict containing action logits and embeddings
        """
        # Get GNN embeddings
        gnn_output = self.gnn(hetero_data)
        
        # Flatten and concatenate all embeddings
        embeddings = []
        
        # Global embedding
        if 'global' in gnn_output:
            embeddings.append(gnn_output['global'].flatten())
        
        # Train embeddings (aggregate if multiple trains)
        if 'train' in gnn_output:
            train_emb = torch.mean(gnn_output['train'], dim=0, keepdim=True)
            embeddings.append(train_emb.flatten())
        
        # Station embeddings (aggregate)
        if 'station' in gnn_output:
            station_emb = torch.mean(gnn_output['station'], dim=0, keepdim=True)
            embeddings.append(station_emb.flatten())
        
        # Track embeddings (aggregate)
        if 'track_segment' in gnn_output:
            track_emb = torch.mean(gnn_output['track_segment'], dim=0, keepdim=True)
            embeddings.append(track_emb.flatten())
        
        # Concatenate all embeddings
        if embeddings:
            state_representation = torch.cat(embeddings, dim=0).unsqueeze(0)
        else:
            # Fallback if no embeddings
            state_representation = torch.zeros(1, self.config.gnn_config.output_dim * 3)
        
        # Generate action logits
        action_logits = self.policy_head(state_representation)
        
        # Check for NaN values and clamp if needed
        if torch.isnan(action_logits).any():
            action_logits = torch.zeros_like(action_logits)
        
        # Clamp extreme values to prevent overflow
        action_logits = torch.clamp(action_logits, -10, 10)
        
        return {
            'action_logits': action_logits,
            'state_representation': state_representation,
            'gnn_embeddings': gnn_output
        }
    
    def get_action(self, hetero_data, deterministic: bool = False):
        """
        Get action from policy network
        
        Args:
            hetero_data: Graph data
            deterministic: Whether to use deterministic policy
            
        Returns:
            Tuple of (action, log_prob, entropy)
        """
        output = self.forward(hetero_data)
        action_logits = output['action_logits']
        
        # Create action distribution
        action_dist = Categorical(logits=action_logits)
        
        if deterministic:
            action = torch.argmax(action_logits, dim=-1)
        else:
            action = action_dist.sample()
        
        log_prob = action_dist.log_prob(action)
        entropy = action_dist.entropy()
        
        return action, log_prob, entropy


class ValueNetwork(nn.Module):
    """
    Value network that estimates state values from GNN embeddings
    """
    
    def __init__(self, config: RLConfig):
        super().__init__()
        self.config = config
        
        # GNN for state representation (shared with policy)
        self.gnn = HeterogeneousRailwayGNN(config.gnn_config)
        
        # Calculate input dimension (same as policy network)
        gnn_output_dim = config.gnn_config.output_dim * 3
        
        # Value head
        value_layers = []
        prev_dim = gnn_output_dim
        
        for hidden_dim in config.value_hidden_dims:
            value_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim
        
        value_layers.append(nn.Linear(prev_dim, 1))
        self.value_head = nn.Sequential(*value_layers)
        
    def forward(self, hetero_data):
        """
        Forward pass to estimate state value
        
        Args:
            hetero_data: Heterogeneous graph data
            
        Returns:
            State value estimate
        """
        # Get GNN embeddings
        gnn_output = self.gnn(hetero_data)
        
        # Flatten and concatenate (same as policy network)
        embeddings = []
        
        if 'global' in gnn_output:
            embeddings.append(gnn_output['global'].flatten())
        if 'train' in gnn_output:
            train_emb = torch.mean(gnn_output['train'], dim=0, keepdim=True)
            embeddings.append(train_emb.flatten())
        if 'station' in gnn_output:
            station_emb = torch.mean(gnn_output['station'], dim=0, keepdim=True)
            embeddings.append(station_emb.flatten())
        if 'track_segment' in gnn_output:
            track_emb = torch.mean(gnn_output['track_segment'], dim=0, keepdim=True)
            embeddings.append(track_emb.flatten())
        
        if embeddings:
            state_representation = torch.cat(embeddings, dim=0).unsqueeze(0)
        else:
            state_representation = torch.zeros(1, self.config.gnn_config.output_dim * 3)
        
        # Estimate value
        value = self.value_head(state_representation)
        return value.squeeze()


@dataclass
class Experience:
    """Container for RL experience tuples"""
    hetero_data: Any
    action: int
    reward: float
    next_hetero_data: Any
    done: bool
    log_prob: float
    value: float


class ExperienceBuffer:
    """
    Buffer for storing and sampling RL experiences
    """
    
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        
    def add(self, experience: Experience):
        """Add experience to buffer"""
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Experience]:
        """Sample batch of experiences"""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))
    
    def clear(self):
        """Clear buffer"""
        self.buffer.clear()
    
    def __len__(self):
        return len(self.buffer)


class PPOAgent:
    """
    Proximal Policy Optimization agent with GNN-based state representation
    """
    
    def __init__(self, config: RLConfig, env: RailwayEnvironment):
        self.config = config
        self.env = env
        
        # Get action space dimension and setup action handling
        if hasattr(env.action_space, 'nvec'):
            # Multi-discrete action space
            self.multi_discrete = True
            self.nvec = env.action_space.nvec
            self.action_dim = int(np.prod(env.action_space.nvec))
        else:
            self.multi_discrete = False
            self.nvec = None
            self.action_dim = env.action_space.n
        
        # Networks
        self.policy_net = PolicyNetwork(config, self.action_dim)
        self.value_net = ValueNetwork(config)
        
        # Optimizers
        self.policy_optimizer = torch.optim.Adam(
            self.policy_net.parameters(), 
            lr=config.learning_rate
        )
        self.value_optimizer = torch.optim.Adam(
            self.value_net.parameters(), 
            lr=config.learning_rate
        )
        
        # Experience buffer
        self.buffer = ExperienceBuffer(config.buffer_size)
        
        # Graph builder
        self.graph_builder = RailwayGraphBuilder(config.gnn_config)
        
        # Training state
        self.episode = 0
        self.total_steps = 0
        self.best_reward = float('-inf')
        
        # Logging
        self.writer = SummaryWriter('logs/ppo_training')
        
    def get_hetero_data(self, obs):
        """Convert environment observation to heterogeneous graph data"""
        # For now, use current network state
        # In practice, this would extract graph structure from observation
        return self.graph_builder.build_hetero_data(self.env.network)
    
    def convert_action(self, action_int: int):
        """Convert single integer action to multi-discrete format if needed"""
        if not self.multi_discrete:
            return action_int
        
        # Convert single integer to multi-discrete actions
        actions = []
        remaining = action_int
        
        for n in reversed(self.nvec):
            actions.append(remaining % n)
            remaining = remaining // n
        
        return list(reversed(actions))
    
    def select_action(self, hetero_data, deterministic: bool = False):
        """Select action using policy network"""
        self.policy_net.eval()
        with torch.no_grad():
            action, log_prob, entropy = self.policy_net.get_action(
                hetero_data, deterministic
            )
        self.policy_net.train()
        
        action_int = action.item() if torch.is_tensor(action) else action
        return action_int, log_prob.item(), entropy.item()
    
    def compute_gae(self, rewards: List[float], values: List[float], 
                    next_values: List[float], dones: List[bool]) -> Tuple[List[float], List[float]]:
        """
        Compute Generalized Advantage Estimation
        
        Args:
            rewards: List of rewards
            values: List of state values
            next_values: List of next state values  
            dones: List of done flags
            
        Returns:
            Tuple of (advantages, returns)
        """
        advantages = []
        returns = []
        
        gae = 0
        for i in reversed(range(len(rewards))):
            if i == len(rewards) - 1:
                next_value = 0 if dones[i] else next_values[i]
            else:
                next_value = values[i + 1]
            
            delta = rewards[i] + self.config.gamma * next_value - values[i]
            gae = delta + self.config.gamma * self.config.gae_lambda * gae
            advantages.insert(0, gae)
            returns.insert(0, gae + values[i])
        
        return advantages, returns
    
    def update_policy(self, experiences: List[Experience]):
        """Update policy and value networks using PPO"""
        
        # Extract data from experiences
        hetero_data_list = [exp.hetero_data for exp in experiences]
        actions = torch.tensor([exp.action for exp in experiences], dtype=torch.long)
        old_log_probs = torch.tensor([exp.log_prob for exp in experiences])
        rewards = [exp.reward for exp in experiences]
        dones = [exp.done for exp in experiences]
        
        # Compute values for all states
        values = []
        next_values = []
        
        for i, exp in enumerate(experiences):
            # Current state value
            value = self.value_net(exp.hetero_data)
            values.append(value.item())
            
            # Next state value
            if i < len(experiences) - 1:
                next_value = self.value_net(experiences[i + 1].hetero_data)
                next_values.append(next_value.item())
            else:
                next_values.append(0.0)
        
        # Compute advantages and returns
        advantages, returns = self.compute_gae(rewards, values, next_values, dones)
        
        # Convert to tensors
        advantages = torch.tensor(advantages, dtype=torch.float32)
        returns = torch.tensor(returns, dtype=torch.float32)
        
        # Normalize advantages (only if we have multiple experiences)
        if len(advantages) > 1:
            adv_std = advantages.std()
            if adv_std > 1e-8:
                advantages = (advantages - advantages.mean()) / adv_std
            else:
                advantages = advantages - advantages.mean()
        
        # PPO update
        for epoch in range(self.config.epochs_per_update):
            # Sample batch
            batch_indices = torch.randperm(len(experiences))[:self.config.batch_size]
            
            batch_advantages = advantages[batch_indices]
            batch_returns = returns[batch_indices]
            batch_actions = actions[batch_indices]
            batch_old_log_probs = old_log_probs[batch_indices]
            
            # Policy loss
            policy_losses = []
            value_losses = []
            
            for idx in batch_indices:
                hetero_data = hetero_data_list[idx]
                
                # Get current policy output
                policy_output = self.policy_net(hetero_data)
                action_logits = policy_output['action_logits']
                action_dist = Categorical(logits=action_logits)
                
                new_log_prob = action_dist.log_prob(batch_actions[idx])
                entropy = action_dist.entropy()
                
                # Policy ratio
                ratio = torch.exp(new_log_prob - batch_old_log_probs[idx])
                
                # Clipped surrogate loss
                surr1 = ratio * batch_advantages[idx]
                surr2 = torch.clamp(ratio, 1 - self.config.clip_ratio, 
                                   1 + self.config.clip_ratio) * batch_advantages[idx]
                policy_loss = -torch.min(surr1, surr2) - self.config.entropy_coeff * entropy
                policy_losses.append(policy_loss)
                
                # Value loss
                current_value = self.value_net(hetero_data)
                value_loss = F.mse_loss(current_value, batch_returns[idx])
                value_losses.append(value_loss)
            
            # Update networks
            if policy_losses:
                policy_loss = torch.stack(policy_losses).mean()
                self.policy_optimizer.zero_grad()
                policy_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.policy_net.parameters(), 
                    self.config.max_grad_norm
                )
                self.policy_optimizer.step()
            
            if value_losses:
                value_loss = torch.stack(value_losses).mean()
                self.value_optimizer.zero_grad()
                value_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    self.value_net.parameters(),
                    self.config.max_grad_norm
                )
                self.value_optimizer.step()
        
        # Log metrics
        if policy_losses and value_losses:
            self.writer.add_scalar('Loss/Policy', policy_loss.item(), self.total_steps)
            self.writer.add_scalar('Loss/Value', value_loss.item(), self.total_steps)
    
    def train_episode(self):
        """Train for one episode"""
        obs, info = self.env.reset()
        hetero_data = self.get_hetero_data(obs)
        
        episode_experiences = []
        episode_reward = 0
        episode_steps = 0
        
        while True:
            # Select action
            action, log_prob, entropy = self.select_action(hetero_data)
            
            # Convert action for environment
            env_action = self.convert_action(action)
            
            # Take action in environment
            next_obs, reward, done, truncated, info = self.env.step(env_action)
            next_hetero_data = self.get_hetero_data(next_obs)
            
            # Store experience
            experience = Experience(
                hetero_data=hetero_data,
                action=action,
                reward=reward,
                next_hetero_data=next_hetero_data,
                done=done or truncated,
                log_prob=log_prob,
                value=0.0  # Will be computed during update
            )
            episode_experiences.append(experience)
            
            episode_reward += reward
            episode_steps += 1
            self.total_steps += 1
            
            if done or truncated:
                break
            
            hetero_data = next_hetero_data
        
        # Update policy if we have enough experiences
        if len(episode_experiences) > 0:
            self.update_policy(episode_experiences)
        
        # Update episode counter
        self.episode += 1
        
        # Log episode metrics
        self.writer.add_scalar('Episode/Reward', episode_reward, self.episode)
        self.writer.add_scalar('Episode/Steps', episode_steps, self.episode)
        
        # Track best reward
        if episode_reward > self.best_reward:
            self.best_reward = episode_reward
            self.save_models('best_model')
        
        return episode_reward, episode_steps
    
    def train(self):
        """Main training loop"""
        logger.info(f"Starting PPO training for {self.config.max_episodes} episodes")
        
        for episode in range(self.config.max_episodes):
            episode_reward, episode_steps = self.train_episode()
            
            # Logging
            if episode % self.config.log_interval == 0:
                logger.info(
                    f"Episode {episode}: Reward={episode_reward:.2f}, "
                    f"Steps={episode_steps}, Best={self.best_reward:.2f}"
                )
            
            # Save models periodically
            if episode % self.config.save_interval == 0:
                self.save_models(f'checkpoint_{episode}')
        
        logger.info("Training completed!")
        self.save_models('final_model')
    
    def save_models(self, prefix: str):
        """Save trained models"""
        import os
        models_dir = 'models'
        os.makedirs(models_dir, exist_ok=True)
        
        torch.save({
            'policy_state_dict': self.policy_net.state_dict(),
            'value_state_dict': self.value_net.state_dict(),
            'policy_optimizer': self.policy_optimizer.state_dict(),
            'value_optimizer': self.value_optimizer.state_dict(),
            'episode': self.episode,
            'best_reward': self.best_reward,
        }, f'{models_dir}/{prefix}.pt')
    
    def load_models(self, path: str):
        """Load trained models"""
        checkpoint = torch.load(path)
        self.policy_net.load_state_dict(checkpoint['policy_state_dict'])
        self.value_net.load_state_dict(checkpoint['value_state_dict'])
        self.policy_optimizer.load_state_dict(checkpoint['policy_optimizer'])
        self.value_optimizer.load_state_dict(checkpoint['value_optimizer'])
        self.episode = checkpoint['episode']
        self.best_reward = checkpoint['best_reward']


def create_rl_agent(env: RailwayEnvironment) -> PPOAgent:
    """
    Factory function to create a PPO agent with default configuration
    
    Args:
        env: Railway simulation environment
        
    Returns:
        Configured PPO agent
    """
    # Create GNN configuration
    gnn_config = GraphConfig(
        train_embed_dim=64,
        station_embed_dim=48,
        track_embed_dim=32,
        hidden_dim=128,
        gnn_layers=2,
        attention_heads=4,
        output_dim=64
    )
    
    # Create RL configuration
    rl_config = RLConfig(
        gnn_config=gnn_config,
        policy_hidden_dims=[256, 128],
        value_hidden_dims=[256, 128],
        learning_rate=3e-4,
        max_episodes=1000,
        episodes_per_update=10
    )
    
    return PPOAgent(rl_config, env)


if __name__ == "__main__":
    # Test RL agent
    from models.data_loader import DataLoader
    from simulation.railway_env import RailwayEnvironment
    
    print("Testing RL Agent Implementation")
    print("=" * 35)
    
    # Create environment
    loader = DataLoader()
    network = loader.load_complete_network()
    env = RailwayEnvironment(network)
    
    # Create agent
    agent = create_rl_agent(env)
    
    print(f"✓ Created PPO agent")
    print(f"  - Policy parameters: {sum(p.numel() for p in agent.policy_net.parameters()):,}")
    print(f"  - Value parameters: {sum(p.numel() for p in agent.value_net.parameters()):,}")
    print(f"  - Action dimension: {agent.action_dim}")
    
    # Test one episode
    episode_reward, episode_steps = agent.train_episode()
    print(f"✓ Completed test episode: reward={episode_reward:.2f}, steps={episode_steps}")
    
    print("✓ RL Agent implementation test completed!")