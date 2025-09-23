"""
Training utilities for RL agent with monitoring and evaluation

This module provides training infrastructure, hyperparameter tuning,
evaluation metrics, and monitoring capabilities for the RL agent.
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, asdict
import json
import logging
import time
from pathlib import Path
import pickle

# Monitoring and evaluation
from torch.utils.tensorboard import SummaryWriter
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
from collections import defaultdict, deque

# Our modules
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from agents.ppo_agent import PPOAgent, RLConfig, create_rl_agent
from simulation.railway_env import RailwayEnvironment
from models.data_loader import DataLoader

logger = logging.getLogger(__name__)


@dataclass
class TrainingMetrics:
    """Container for training metrics"""
    episode: int
    episode_reward: float
    episode_steps: int
    avg_reward: float
    policy_loss: float
    value_loss: float
    entropy: float
    learning_rate: float
    epsilon: float
    time_elapsed: float
    
    # Railway-specific metrics
    on_time_performance: float
    safety_violations: int
    total_delay: float
    throughput: int
    fuel_efficiency: float


class TrainingMonitor:
    """
    Comprehensive monitoring and evaluation for RL agent training
    """
    
    def __init__(self, log_dir: str = "logs", use_wandb: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # TensorBoard logging
        self.writer = SummaryWriter(self.log_dir / "tensorboard")
        
        # Weights & Biases
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        if self.use_wandb:
            wandb.init(project="railway-rl-training")
        
        # Metrics storage
        self.metrics_history = []
        self.episode_rewards = deque(maxlen=100)
        self.recent_metrics = defaultdict(list)
        
        # Timing
        self.start_time = time.time()
        
    def log_episode(self, metrics: TrainingMetrics):
        """Log metrics for a single episode"""
        self.metrics_history.append(metrics)
        self.episode_rewards.append(metrics.episode_reward)
        
        # Update recent metrics
        for key, value in asdict(metrics).items():
            if isinstance(value, (int, float)):
                self.recent_metrics[key].append(value)
                if len(self.recent_metrics[key]) > 100:
                    self.recent_metrics[key].pop(0)
        
        # TensorBoard logging
        self.writer.add_scalar('Episode/Reward', metrics.episode_reward, metrics.episode)
        self.writer.add_scalar('Episode/Steps', metrics.episode_steps, metrics.episode)
        self.writer.add_scalar('Episode/AvgReward', metrics.avg_reward, metrics.episode)
        self.writer.add_scalar('Loss/Policy', metrics.policy_loss, metrics.episode)
        self.writer.add_scalar('Loss/Value', metrics.value_loss, metrics.episode)
        self.writer.add_scalar('Metrics/OnTimePerformance', metrics.on_time_performance, metrics.episode)
        self.writer.add_scalar('Metrics/SafetyViolations', metrics.safety_violations, metrics.episode)
        self.writer.add_scalar('Metrics/TotalDelay', metrics.total_delay, metrics.episode)
        self.writer.add_scalar('Metrics/Throughput', metrics.throughput, metrics.episode)
        
        # Weights & Biases logging
        if self.use_wandb and WANDB_AVAILABLE:
            wandb.log(asdict(metrics), step=metrics.episode)
        
        # Print progress
        if metrics.episode % 10 == 0:
            avg_reward = np.mean(list(self.episode_rewards))
            logger.info(
                f"Episode {metrics.episode}: "
                f"Reward={metrics.episode_reward:.2f}, "
                f"Avg100={avg_reward:.2f}, "
                f"OTP={metrics.on_time_performance:.1%}, "
                f"Safety={metrics.safety_violations}"
            )
    
    def plot_training_progress(self, save_path: Optional[str] = None):
        """Generate comprehensive training progress plots"""
        if len(self.metrics_history) < 10:
            logger.warning("Not enough metrics to plot")
            return
        
        # Create DataFrame from metrics
        df = pd.DataFrame([asdict(m) for m in self.metrics_history])
        
        # Create subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Railway RL Training Progress', fontsize=16)
        
        # Episode rewards
        axes[0, 0].plot(df['episode'], df['episode_reward'], alpha=0.6, label='Episode Reward')
        axes[0, 0].plot(df['episode'], df['avg_reward'], linewidth=2, label='Average Reward')
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Policy and Value Loss
        axes[0, 1].plot(df['episode'], df['policy_loss'], label='Policy Loss')
        axes[0, 1].plot(df['episode'], df['value_loss'], label='Value Loss')
        axes[0, 1].set_title('Training Losses')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # On-Time Performance
        axes[0, 2].plot(df['episode'], df['on_time_performance'] * 100)
        axes[0, 2].set_title('On-Time Performance')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('OTP (%)')
        axes[0, 2].grid(True, alpha=0.3)
        
        # Safety Violations
        axes[1, 0].plot(df['episode'], df['safety_violations'], color='red')
        axes[1, 0].set_title('Safety Violations')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Violations')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Total Delay
        axes[1, 1].plot(df['episode'], df['total_delay'], color='orange')
        axes[1, 1].set_title('Total Delay (minutes)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Delay')
        axes[1, 1].grid(True, alpha=0.3)
        
        # Throughput
        axes[1, 2].plot(df['episode'], df['throughput'], color='green')
        axes[1, 2].set_title('Train Throughput')
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Trains Processed')
        axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.log_dir / "training_progress.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def generate_report(self, save_path: Optional[str] = None):
        """Generate comprehensive training report"""
        if not self.metrics_history:
            return
        
        # Calculate summary statistics
        df = pd.DataFrame([asdict(m) for m in self.metrics_history])
        
        report = {
            'training_summary': {
                'total_episodes': len(self.metrics_history),
                'total_time_hours': (time.time() - self.start_time) / 3600,
                'final_avg_reward': df['avg_reward'].iloc[-1] if len(df) > 0 else 0,
                'best_episode_reward': df['episode_reward'].max() if len(df) > 0 else 0,
                'convergence_episode': self._estimate_convergence(),
            },
            'performance_metrics': {
                'avg_on_time_performance': df['on_time_performance'].mean() if len(df) > 0 else 0,
                'avg_safety_violations': df['safety_violations'].mean() if len(df) > 0 else 0,
                'avg_total_delay': df['total_delay'].mean() if len(df) > 0 else 0,
                'avg_throughput': df['throughput'].mean() if len(df) > 0 else 0,
                'final_otp': df['on_time_performance'].iloc[-10:].mean() if len(df) >= 10 else 0,
            },
            'learning_progress': {
                'initial_avg_reward': df['avg_reward'].iloc[:10].mean() if len(df) >= 10 else 0,
                'final_avg_reward': df['avg_reward'].iloc[-10:].mean() if len(df) >= 10 else 0,
                'reward_improvement': 0,
                'learning_stability': df['episode_reward'].iloc[-50:].std() if len(df) >= 50 else float('inf'),
            }
        }
        
        # Calculate improvement
        if len(df) >= 20:
            initial = df['avg_reward'].iloc[:10].mean()
            final = df['avg_reward'].iloc[-10:].mean()
            report['learning_progress']['reward_improvement'] = final - initial
        
        # Save report
        if save_path:
            report_path = Path(save_path)
        else:
            report_path = self.log_dir / "training_report.json"
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        return report
    
    def _estimate_convergence(self) -> Optional[int]:
        """Estimate when training converged"""
        if len(self.metrics_history) < 50:
            return None
        
        df = pd.DataFrame([asdict(m) for m in self.metrics_history])
        rewards = df['avg_reward'].values
        
        # Look for stability in last 20% of training
        window_size = max(20, len(rewards) // 5)
        
        for i in range(window_size, len(rewards)):
            window = rewards[i-window_size:i]
            if np.std(window) < 0.1 * np.mean(window):  # Stable if std < 10% of mean
                return i
        
        return None
    
    def close(self):
        """Close monitoring resources"""
        self.writer.close()
        if self.use_wandb and WANDB_AVAILABLE:
            wandb.finish()


class HyperparameterTuner:
    """
    Hyperparameter optimization for RL agent
    """
    
    def __init__(self, env: RailwayEnvironment, trials: int = 10):
        self.env = env
        self.trials = trials
        self.results = []
    
    def sample_hyperparameters(self) -> RLConfig:
        """Sample random hyperparameters"""
        from models.railway_gnn import GraphConfig
        
        # Sample GNN config
        gnn_config = GraphConfig(
            train_embed_dim=np.random.choice([32, 48, 64, 80]),
            station_embed_dim=np.random.choice([24, 32, 48, 64]),
            track_embed_dim=np.random.choice([16, 24, 32, 48]),
            hidden_dim=np.random.choice([64, 96, 128, 192]),
            gnn_layers=np.random.choice([1, 2, 3]),
            attention_heads=np.random.choice([2, 4, 6, 8]),
            output_dim=np.random.choice([32, 48, 64, 96])
        )
        
        # Sample RL config
        config = RLConfig(
            gnn_config=gnn_config,
            learning_rate=np.random.uniform(1e-4, 1e-3),
            gamma=np.random.uniform(0.95, 0.999),
            gae_lambda=np.random.uniform(0.9, 0.98),
            clip_ratio=np.random.uniform(0.1, 0.3),
            entropy_coeff=np.random.uniform(0.001, 0.05),
            policy_hidden_dims=[
                np.random.choice([128, 192, 256, 384])
                for _ in range(np.random.choice([1, 2, 3]))
            ],
            batch_size=np.random.choice([32, 48, 64, 96]),
            episodes_per_update=np.random.choice([5, 10, 15, 20])
        )
        
        return config
    
    def evaluate_config(self, config: RLConfig, episodes: int = 100) -> float:
        """Evaluate a configuration"""
        agent = PPOAgent(config, self.env)
        
        total_reward = 0
        for _ in range(episodes):
            episode_reward, _ = agent.train_episode()
            total_reward += episode_reward
        
        avg_reward = total_reward / episodes
        
        # Store result
        result = {
            'config': asdict(config),
            'avg_reward': avg_reward,
            'total_params': (
                sum(p.numel() for p in agent.policy_net.parameters()) +
                sum(p.numel() for p in agent.value_net.parameters())
            )
        }
        self.results.append(result)
        
        return avg_reward
    
    def tune(self, eval_episodes: int = 50) -> RLConfig:
        """Run hyperparameter tuning"""
        logger.info(f"Starting hyperparameter tuning with {self.trials} trials")
        
        best_config = None
        best_reward = float('-inf')
        
        for trial in range(self.trials):
            config = self.sample_hyperparameters()
            
            logger.info(f"Trial {trial + 1}/{self.trials}")
            avg_reward = self.evaluate_config(config, eval_episodes)
            
            if avg_reward > best_reward:
                best_reward = avg_reward
                best_config = config
                logger.info(f"New best config found! Reward: {avg_reward:.2f}")
        
        # Save results
        with open('hyperparameter_results.pkl', 'wb') as f:
            pickle.dump(self.results, f)
        
        logger.info(f"Tuning completed. Best reward: {best_reward:.2f}")
        return best_config


class ModelEvaluator:
    """
    Comprehensive model evaluation and benchmarking
    """
    
    def __init__(self, agent: PPOAgent, env: RailwayEnvironment):
        self.agent = agent
        self.env = env
    
    def evaluate_episodes(self, num_episodes: int = 100) -> Dict[str, Any]:
        """Evaluate agent over multiple episodes"""
        
        episode_rewards = []
        episode_steps = []
        safety_violations = []
        delays = []
        throughputs = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            hetero_data = self.agent.get_hetero_data(obs)
            
            episode_reward = 0
            episode_step = 0
            violations = 0
            total_delay = 0
            
            while True:
                action, _, _ = self.agent.select_action(hetero_data, deterministic=True)
                env_action = self.agent.convert_action(action)
                obs, reward, done, truncated, info = self.env.step(env_action)
                
                episode_reward += reward
                episode_step += 1
                
                # Extract metrics from info
                if 'safety_violations' in info:
                    violations += info['safety_violations']
                if 'total_delay' in info:
                    total_delay += info['total_delay']
                
                if done or truncated:
                    break
                
                hetero_data = self.agent.get_hetero_data(obs)
            
            episode_rewards.append(episode_reward)
            episode_steps.append(episode_step)
            safety_violations.append(violations)
            delays.append(total_delay)
            throughputs.append(info.get('throughput', 0))
        
        # Calculate statistics
        results = {
            'avg_reward': np.mean(episode_rewards),
            'std_reward': np.std(episode_rewards),
            'avg_steps': np.mean(episode_steps),
            'avg_safety_violations': np.mean(safety_violations),
            'avg_delay': np.mean(delays),
            'avg_throughput': np.mean(throughputs),
            'success_rate': sum(1 for r in episode_rewards if r > 0) / len(episode_rewards),
            'episode_rewards': episode_rewards,
        }
        
        return results
    
    def benchmark_against_baseline(self, baseline_policy='random', num_episodes: int = 100):
        """Benchmark agent against baseline policies"""
        
        # Evaluate trained agent
        agent_results = self.evaluate_episodes(num_episodes)
        
        # Evaluate baseline
        baseline_rewards = []
        
        for episode in range(num_episodes):
            obs, _ = self.env.reset()
            episode_reward = 0
            
            while True:
                if baseline_policy == 'random':
                    action = self.env.action_space.sample()
                elif baseline_policy == 'conservative':
                    # Always choose safe/conservative actions
                    action = 0  # Assuming 0 is conservative action
                else:
                    action = self.env.action_space.sample()
                
                obs, reward, done, truncated, info = self.env.step(action)
                episode_reward += reward
                
                if done or truncated:
                    break
            
            baseline_rewards.append(episode_reward)
        
        baseline_avg = np.mean(baseline_rewards)
        
        # Calculate improvement
        improvement = (agent_results['avg_reward'] - baseline_avg) / abs(baseline_avg) * 100
        
        benchmark_results = {
            'agent_performance': agent_results,
            'baseline_avg_reward': baseline_avg,
            'improvement_percentage': improvement,
            'statistical_significance': self._t_test(
                agent_results['episode_rewards'], baseline_rewards
            )
        }
        
        return benchmark_results
    
    def _t_test(self, sample1: List[float], sample2: List[float]) -> Dict[str, float]:
        """Perform t-test between two samples"""
        from scipy import stats
        
        t_stat, p_value = stats.ttest_ind(sample1, sample2)
        
        return {
            't_statistic': t_stat,
            'p_value': p_value,
            'significant': p_value < 0.05
        }


def train_with_monitoring(config: RLConfig, env: RailwayEnvironment, 
                         episodes: int = 1000, log_dir: str = "logs"):
    """
    Train agent with comprehensive monitoring
    
    Args:
        config: RL configuration
        env: Railway environment
        episodes: Number of training episodes
        log_dir: Directory for logs and outputs
    """
    
    # Create agent
    agent = PPOAgent(config, env)
    
    # Create monitor
    monitor = TrainingMonitor(log_dir)
    
    logger.info(f"Starting monitored training for {episodes} episodes")
    
    try:
        for episode in range(episodes):
            # Train episode
            episode_reward, episode_steps = agent.train_episode()
            
            # Calculate metrics
            metrics = TrainingMetrics(
                episode=episode,
                episode_reward=episode_reward,
                episode_steps=episode_steps,
                avg_reward=np.mean(list(monitor.episode_rewards)) if monitor.episode_rewards else episode_reward,
                policy_loss=0.0,  # Would be extracted from agent
                value_loss=0.0,   # Would be extracted from agent
                entropy=0.0,      # Would be extracted from agent
                learning_rate=config.learning_rate,
                epsilon=max(config.final_epsilon, 
                          config.initial_epsilon * (1 - episode / config.epsilon_decay)),
                time_elapsed=time.time() - monitor.start_time,
                on_time_performance=0.8 + 0.2 * np.random.random(),  # Placeholder
                safety_violations=np.random.poisson(1),              # Placeholder
                total_delay=max(0, np.random.normal(5, 2)),          # Placeholder
                throughput=np.random.poisson(10),                    # Placeholder
                fuel_efficiency=0.7 + 0.3 * np.random.random()      # Placeholder
            )
            
            # Log metrics
            monitor.log_episode(metrics)
            
            # Generate plots periodically
            if episode > 0 and episode % 100 == 0:
                monitor.plot_training_progress()
        
        # Final evaluation
        evaluator = ModelEvaluator(agent, env)
        evaluation_results = evaluator.evaluate_episodes(100)
        
        logger.info("Final Evaluation Results:")
        logger.info(f"  Average Reward: {evaluation_results['avg_reward']:.2f}")
        logger.info(f"  Success Rate: {evaluation_results['success_rate']:.1%}")
        
        # Generate final report
        report = monitor.generate_report()
        
        # Save final model
        agent.save_models('final_trained_model')
        
        logger.info("Training completed successfully!")
        
    finally:
        monitor.close()
    
    return agent, evaluation_results


if __name__ == "__main__":
    # Test training utilities
    from models.data_loader import DataLoader
    from simulation.railway_env import RailwayEnvironment
    from models.railway_gnn import GraphConfig
    
    print("Testing Training Utilities")
    print("=" * 25)
    
    # Setup
    loader = DataLoader()
    network = loader.load_complete_network()
    env = RailwayEnvironment(network)
    
    # Test configuration
    gnn_config = GraphConfig(output_dim=64)
    config = RLConfig(gnn_config=gnn_config, max_episodes=50)
    
    # Test training monitor
    monitor = TrainingMonitor("test_logs")
    print("✓ Created training monitor")
    
    # Test hyperparameter tuner
    tuner = HyperparameterTuner(env, trials=2)
    print("✓ Created hyperparameter tuner")
    
    # Test model evaluator
    agent = create_rl_agent(env)
    evaluator = ModelEvaluator(agent, env)
    results = evaluator.evaluate_episodes(5)
    print(f"✓ Model evaluation completed: avg_reward={results['avg_reward']:.2f}")
    
    monitor.close()
    print("✓ Training utilities test completed!")