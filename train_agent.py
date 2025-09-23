"""
Main training script for Railway Traffic Control RL Agent

This script provides the main entry point for training the RL agent with
comprehensive monitoring, evaluation, and model management capabilities.
"""

import argparse
import logging
import json
import torch
from pathlib import Path
import sys
import os

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.agents.ppo_agent import PPOAgent, RLConfig, create_rl_agent
from src.agents.training_utils import (
    TrainingMonitor, HyperparameterTuner, ModelEvaluator,
    train_with_monitoring
)
from src.models.railway_gnn import GraphConfig
from src.models.data_loader import DataLoader
from src.simulation.railway_env import RailwayEnvironment

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(
        description="Train RL Agent for Railway Traffic Control"
    )
    
    # Training parameters
    parser.add_argument('--episodes', type=int, default=1000,
                       help='Number of training episodes')
    parser.add_argument('--learning-rate', type=float, default=3e-4,
                       help='Learning rate for optimizer')
    parser.add_argument('--batch-size', type=int, default=64,
                       help='Batch size for training')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')
    
    # GNN parameters
    parser.add_argument('--gnn-layers', type=int, default=2,
                       help='Number of GNN layers')
    parser.add_argument('--hidden-dim', type=int, default=128,
                       help='Hidden dimension for GNN')
    parser.add_argument('--output-dim', type=int, default=64,
                       help='Output dimension for GNN')
    parser.add_argument('--attention-heads', type=int, default=4,
                       help='Number of attention heads')
    
    # Policy network parameters
    parser.add_argument('--policy-layers', type=str, default='256,128',
                       help='Policy network layer sizes (comma-separated)')
    parser.add_argument('--value-layers', type=str, default='256,128',
                       help='Value network layer sizes (comma-separated)')
    
    # Training options
    parser.add_argument('--load-model', type=str, default=None,
                       help='Path to load pre-trained model')
    parser.add_argument('--save-dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--log-dir', type=str, default='logs',
                       help='Directory for logs')
    parser.add_argument('--config-file', type=str, default=None,
                       help='JSON config file to load parameters')
    
    # Hyperparameter tuning
    parser.add_argument('--tune-hyperparams', action='store_true',
                       help='Run hyperparameter tuning before training')
    parser.add_argument('--tune-trials', type=int, default=10,
                       help='Number of hyperparameter tuning trials')
    
    # Evaluation
    parser.add_argument('--evaluate-only', action='store_true',
                       help='Only evaluate existing model (no training)')
    parser.add_argument('--eval-episodes', type=int, default=100,
                       help='Number of episodes for evaluation')
    
    # Environment options
    parser.add_argument('--env-config', type=str, default=None,
                       help='Environment configuration file')
    parser.add_argument('--scenario', type=str, default='standard',
                       choices=['standard', 'rush_hour', 'disruption'],
                       help='Training scenario')
    
    # Monitoring
    parser.add_argument('--use-wandb', action='store_true',
                       help='Use Weights & Biases for monitoring')
    parser.add_argument('--no-monitoring', action='store_true',
                       help='Disable detailed monitoring')
    
    return parser.parse_args()


def load_config_from_file(config_path: str) -> dict:
    """Load configuration from JSON file"""
    with open(config_path, 'r') as f:
        return json.load(f)


def create_config_from_args(args) -> RLConfig:
    """Create RLConfig from command line arguments"""
    
    # Parse layer dimensions
    policy_layers = [int(x.strip()) for x in args.policy_layers.split(',')]
    value_layers = [int(x.strip()) for x in args.value_layers.split(',')]
    
    # Create GNN config
    gnn_config = GraphConfig(
        train_embed_dim=64,
        station_embed_dim=48,
        track_embed_dim=32,
        hidden_dim=args.hidden_dim,
        gnn_layers=args.gnn_layers,
        attention_heads=args.attention_heads,
        output_dim=args.output_dim
    )
    
    # Create RL config
    config = RLConfig(
        gnn_config=gnn_config,
        policy_hidden_dims=policy_layers,
        value_hidden_dims=value_layers,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        batch_size=args.batch_size,
        max_episodes=args.episodes,
        log_interval=10,
        save_interval=100
    )
    
    return config


def setup_environment(args) -> RailwayEnvironment:
    """Setup railway environment based on arguments"""
    
    logger.info(f"Setting up railway environment for scenario: {args.scenario}")
    
    # Load railway network
    loader = DataLoader()
    network = loader.load_complete_network()
    
    # Create environment
    env = RailwayEnvironment({})  # Empty config
    env.load_network(network)
    
    # Configure scenario-specific settings
    if args.scenario == 'rush_hour':
        # Increase train frequency and demand
        logger.info("Configuring rush hour scenario")
        # Would modify environment parameters here
        
    elif args.scenario == 'disruption':
        # Add disruptions and delays
        logger.info("Configuring disruption scenario")
        # Would add disruption parameters here
        
    return env


def run_hyperparameter_tuning(env: RailwayEnvironment, args) -> RLConfig:
    """Run hyperparameter tuning"""
    logger.info(f"Starting hyperparameter tuning with {args.tune_trials} trials")
    
    tuner = HyperparameterTuner(env, trials=args.tune_trials)
    best_config = tuner.tune(eval_episodes=50)
    
    # Save best configuration
    config_path = Path(args.save_dir) / "best_hyperparams.json"
    config_path.parent.mkdir(exist_ok=True)
    
    # Convert to dict for JSON serialization
    config_dict = {
        'gnn_config': {
            'train_embed_dim': best_config.gnn_config.train_embed_dim,
            'station_embed_dim': best_config.gnn_config.station_embed_dim,
            'track_embed_dim': best_config.gnn_config.track_embed_dim,
            'hidden_dim': best_config.gnn_config.hidden_dim,
            'gnn_layers': best_config.gnn_config.gnn_layers,
            'attention_heads': best_config.gnn_config.attention_heads,
            'output_dim': best_config.gnn_config.output_dim,
        },
        'learning_rate': best_config.learning_rate,
        'gamma': best_config.gamma,
        'batch_size': best_config.batch_size,
        'policy_hidden_dims': best_config.policy_hidden_dims,
        'value_hidden_dims': best_config.value_hidden_dims
    }
    
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    
    logger.info(f"Best hyperparameters saved to {config_path}")
    return best_config


def train_agent(config: RLConfig, env: RailwayEnvironment, args):
    """Train the RL agent"""
    logger.info("Starting agent training")
    
    # Create directories
    Path(args.save_dir).mkdir(exist_ok=True)
    Path(args.log_dir).mkdir(exist_ok=True)
    
    if args.no_monitoring:
        # Simple training without detailed monitoring
        agent = PPOAgent(config, env)
        
        if args.load_model:
            logger.info(f"Loading model from {args.load_model}")
            agent.load_models(args.load_model)
        
        # Training loop
        for episode in range(config.max_episodes):
            episode_reward, episode_steps = agent.train_episode()
            
            if episode % config.log_interval == 0:
                logger.info(
                    f"Episode {episode}: "
                    f"Reward={episode_reward:.2f}, "
                    f"Steps={episode_steps}, "
                    f"Best={agent.best_reward:.2f}"
                )
            
            if episode % config.save_interval == 0:
                agent.save_models(f"checkpoint_{episode}")
        
        # Save final model
        agent.save_models("final_model")
        
        return agent
    
    else:
        # Training with comprehensive monitoring
        agent, evaluation_results = train_with_monitoring(
            config, env, args.episodes, args.log_dir
        )
        
        # Save final model to specified directory
        final_path = Path(args.save_dir) / "final_model.pt"
        torch.save({
            'policy_state_dict': agent.policy_net.state_dict(),
            'value_state_dict': agent.value_net.state_dict(),
            'config': config,
            'evaluation_results': evaluation_results
        }, final_path)
        
        logger.info(f"Final model saved to {final_path}")
        return agent


def evaluate_agent(agent: PPOAgent, env: RailwayEnvironment, args):
    """Evaluate trained agent"""
    logger.info(f"Evaluating agent over {args.eval_episodes} episodes")
    
    evaluator = ModelEvaluator(agent, env)
    
    # Standard evaluation
    results = evaluator.evaluate_episodes(args.eval_episodes)
    
    # Benchmark against baselines
    benchmark_results = evaluator.benchmark_against_baseline(
        baseline_policy='random', 
        num_episodes=args.eval_episodes
    )
    
    # Log results
    logger.info("Evaluation Results:")
    logger.info(f"  Average Reward: {results['avg_reward']:.3f} ± {results['std_reward']:.3f}")
    logger.info(f"  Average Steps: {results['avg_steps']:.1f}")
    logger.info(f"  Success Rate: {results['success_rate']:.1%}")
    logger.info(f"  Safety Violations: {results['avg_safety_violations']:.2f}")
    logger.info(f"  Average Delay: {results['avg_delay']:.2f} minutes")
    logger.info(f"  Throughput: {results['avg_throughput']:.1f} trains")
    
    logger.info(f"\nBenchmark vs Random Policy:")
    logger.info(f"  Improvement: {benchmark_results['improvement_percentage']:.1f}%")
    logger.info(f"  Statistical Significance: {benchmark_results['statistical_significance']['significant']}")
    
    # Save evaluation report
    eval_report = {
        'standard_evaluation': results,
        'benchmark_results': benchmark_results,
        'configuration': {
            'episodes': args.eval_episodes,
            'scenario': args.scenario
        }
    }
    
    eval_path = Path(args.save_dir) / "evaluation_report.json"
    with open(eval_path, 'w') as f:
        json.dump(eval_report, f, indent=2, default=str)
    
    logger.info(f"Evaluation report saved to {eval_path}")
    
    return results


def main():
    """Main training function"""
    args = parse_args()
    
    logger.info("Starting Railway Traffic Control RL Training")
    logger.info("=" * 50)
    
    # Load configuration from file if specified
    if args.config_file:
        logger.info(f"Loading configuration from {args.config_file}")
        config_dict = load_config_from_file(args.config_file)
        # Would need to parse config_dict into RLConfig
        config = create_config_from_args(args)  # Fallback to args for now
    else:
        config = create_config_from_args(args)
    
    # Setup environment
    env = setup_environment(args)
    logger.info(f"Environment setup complete")
    logger.info(f"  Action Space: {env.action_space}")
    logger.info(f"  Observation Space: {env.observation_space}")
    
    # Hyperparameter tuning
    if args.tune_hyperparams:
        config = run_hyperparameter_tuning(env, args)
    
    # Training or evaluation
    if args.evaluate_only:
        if not args.load_model:
            logger.error("--evaluate-only requires --load-model")
            return
        
        # Load model for evaluation
        agent = PPOAgent(config, env)
        agent.load_models(args.load_model)
        
        # Evaluate
        evaluate_agent(agent, env, args)
        
    else:
        # Train agent
        agent = train_agent(config, env, args)
        
        # Final evaluation
        logger.info("\nRunning final evaluation...")
        evaluate_agent(agent, env, args)
    
    logger.info("Training/Evaluation completed successfully!")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        raise