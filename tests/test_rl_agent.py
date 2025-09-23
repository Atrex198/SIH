"""
Comprehensive test suite for RL agent implementation

This module provides thorough testing of the reinforcement learning components
including the PPO agent, training utilities, and integration with the GNN.
"""

import pytest
import torch
import numpy as np
import tempfile
import shutil
from pathlib import Path
from unittest.mock import Mock, patch
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.agents.ppo_agent import (
    PPOAgent, PolicyNetwork, ValueNetwork, ExperienceBuffer, 
    Experience, RLConfig, create_rl_agent
)
from src.agents.training_utils import (
    TrainingMonitor, HyperparameterTuner, ModelEvaluator,
    TrainingMetrics, train_with_monitoring
)
from src.models.railway_gnn import GraphConfig
from src.models.data_loader import DataLoader
from src.simulation.railway_env import RailwayEnvironment


class TestRLConfig:
    """Test RL configuration"""
    
    def test_default_config(self):
        """Test default configuration creation"""
        config = RLConfig()
        
        assert config.learning_rate == 3e-4
        assert config.gamma == 0.99
        assert config.gae_lambda == 0.95
        assert config.clip_ratio == 0.2
        assert config.max_episodes == 1000
        assert config.gnn_config is not None
        assert config.policy_hidden_dims == [256, 128]
        assert config.value_hidden_dims == [256, 128]
    
    def test_custom_config(self):
        """Test custom configuration"""
        gnn_config = GraphConfig(output_dim=32)
        config = RLConfig(
            gnn_config=gnn_config,
            learning_rate=1e-3,
            max_episodes=500,
            policy_hidden_dims=[128, 64]
        )
        
        assert config.learning_rate == 1e-3
        assert config.max_episodes == 500
        assert config.policy_hidden_dims == [128, 64]
        assert config.gnn_config.output_dim == 32


class TestPolicyNetwork:
    """Test policy network implementation"""
    
    @pytest.fixture
    def setup_network(self):
        """Setup policy network for testing"""
        gnn_config = GraphConfig(
            train_embed_dim=32,
            station_embed_dim=24,
            track_embed_dim=16,
            hidden_dim=64,
            output_dim=32
        )
        rl_config = RLConfig(gnn_config=gnn_config)
        action_dim = 10
        
        network = PolicyNetwork(rl_config, action_dim)
        return network, rl_config
    
    def test_network_creation(self, setup_network):
        """Test policy network creation"""
        network, config = setup_network
        
        assert isinstance(network, PolicyNetwork)
        assert isinstance(network.gnn, torch.nn.Module)
        assert isinstance(network.policy_head, torch.nn.Module)
        assert network.action_dim == 10
        
        # Test parameter count
        total_params = sum(p.numel() for p in network.parameters())
        assert total_params > 0
        print(f"Policy network parameters: {total_params:,}")
    
    def test_forward_pass(self, setup_network):
        """Test forward pass through policy network"""
        network, config = setup_network
        
        # Create sample heterogeneous data
        from src.models.railway_network import RailwayNetwork
        from src.models.data_loader import DataLoader
        
        loader = DataLoader()
        railway_network = loader.load_complete_network()
        hetero_data = railway_network.get_hetero_data()
        
        # Forward pass
        network.eval()
        with torch.no_grad():
            output = network(hetero_data)
        
        assert 'action_logits' in output
        assert 'state_representation' in output
        assert 'gnn_embeddings' in output
        
        action_logits = output['action_logits']
        assert action_logits.shape[-1] == 10  # action_dim
        assert len(action_logits.shape) == 2  # batch_size=1, action_dim
    
    def test_action_selection(self, setup_network):
        """Test action selection"""
        network, config = setup_network
        
        from src.models.data_loader import DataLoader
        loader = DataLoader()
        railway_network = loader.load_complete_network()
        hetero_data = railway_network.get_hetero_data()
        
        # Test deterministic action
        action, log_prob, entropy = network.get_action(hetero_data, deterministic=True)
        assert isinstance(action, int)
        assert 0 <= action < 10
        assert isinstance(log_prob, float)
        assert isinstance(entropy, float)
        
        # Test stochastic action
        action, log_prob, entropy = network.get_action(hetero_data, deterministic=False)
        assert isinstance(action, int)
        assert 0 <= action < 10


class TestValueNetwork:
    """Test value network implementation"""
    
    @pytest.fixture
    def setup_value_network(self):
        """Setup value network"""
        gnn_config = GraphConfig(output_dim=32)
        rl_config = RLConfig(gnn_config=gnn_config)
        network = ValueNetwork(rl_config)
        return network, rl_config
    
    def test_value_network_creation(self, setup_value_network):
        """Test value network creation"""
        network, config = setup_value_network
        
        assert isinstance(network, ValueNetwork)
        assert isinstance(network.gnn, torch.nn.Module)
        assert isinstance(network.value_head, torch.nn.Module)
        
        total_params = sum(p.numel() for p in network.parameters())
        assert total_params > 0
        print(f"Value network parameters: {total_params:,}")
    
    def test_value_estimation(self, setup_value_network):
        """Test value estimation"""
        network, config = setup_value_network
        
        from src.models.data_loader import DataLoader
        loader = DataLoader()
        railway_network = loader.load_complete_network()
        hetero_data = railway_network.get_hetero_data()
        
        network.eval()
        with torch.no_grad():
            value = network(hetero_data)
        
        assert isinstance(value, torch.Tensor)
        assert value.dim() == 0  # scalar value
        assert not torch.isnan(value)
        assert not torch.isinf(value)


class TestExperienceBuffer:
    """Test experience buffer"""
    
    def test_buffer_creation(self):
        """Test buffer creation and basic operations"""
        buffer = ExperienceBuffer(capacity=100)
        
        assert len(buffer) == 0
        assert buffer.capacity == 100
    
    def test_add_experience(self):
        """Test adding experiences"""
        buffer = ExperienceBuffer(capacity=5)
        
        # Create sample experience
        experience = Experience(
            hetero_data={"dummy": "data"},
            action=1,
            reward=0.5,
            next_hetero_data={"dummy": "next_data"},
            done=False,
            log_prob=-0.5,
            value=0.3
        )
        
        buffer.add(experience)
        assert len(buffer) == 1
        
        # Add more experiences
        for i in range(10):
            exp = Experience(
                hetero_data={"dummy": f"data_{i}"},
                action=i,
                reward=i * 0.1,
                next_hetero_data={"dummy": f"next_data_{i}"},
                done=i % 3 == 0,
                log_prob=-i * 0.1,
                value=i * 0.05
            )
            buffer.add(exp)
        
        # Should respect capacity
        assert len(buffer) == 5
    
    def test_sampling(self):
        """Test experience sampling"""
        buffer = ExperienceBuffer(capacity=10)
        
        # Add experiences
        for i in range(10):
            exp = Experience(
                hetero_data={"id": i},
                action=i,
                reward=i * 0.1,
                next_hetero_data={"id": i + 1},
                done=False,
                log_prob=-i * 0.1,
                value=i * 0.05
            )
            buffer.add(exp)
        
        # Sample batch
        batch = buffer.sample(5)
        assert len(batch) == 5
        
        # All should be Experience objects
        for exp in batch:
            assert isinstance(exp, Experience)
        
        # Sample larger than buffer
        batch = buffer.sample(15)
        assert len(batch) == 10  # Should return all available
    
    def test_clear(self):
        """Test buffer clearing"""
        buffer = ExperienceBuffer(capacity=10)
        
        # Add some experiences
        for i in range(5):
            exp = Experience(
                hetero_data={}, action=i, reward=0.0, 
                next_hetero_data={}, done=False, 
                log_prob=0.0, value=0.0
            )
            buffer.add(exp)
        
        assert len(buffer) == 5
        
        buffer.clear()
        assert len(buffer) == 0


class TestPPOAgent:
    """Test PPO agent implementation"""
    
    @pytest.fixture
    def setup_agent(self):
        """Setup PPO agent for testing"""
        # Create simple environment
        loader = DataLoader()
        network = loader.load_complete_network()
        env = RailwayEnvironment(network)
        
        # Create agent
        agent = create_rl_agent(env)
        
        return agent, env
    
    def test_agent_creation(self, setup_agent):
        """Test agent creation"""
        agent, env = setup_agent
        
        assert isinstance(agent, PPOAgent)
        assert isinstance(agent.policy_net, PolicyNetwork)
        assert isinstance(agent.value_net, ValueNetwork)
        assert isinstance(agent.buffer, ExperienceBuffer)
        assert agent.action_dim > 0
        
        # Test optimizers
        assert agent.policy_optimizer is not None
        assert agent.value_optimizer is not None
        
        print(f"Agent created with {agent.action_dim} actions")
    
    def test_hetero_data_conversion(self, setup_agent):
        """Test conversion of observation to heterogeneous data"""
        agent, env = setup_agent
        
        obs, _ = env.reset()
        hetero_data = agent.get_hetero_data(obs)
        
        assert hetero_data is not None
        # Should have our expected node types
        expected_keys = ['train', 'station', 'track_segment']
        # At least some keys should be present
        assert len(hetero_data.keys()) > 0
    
    def test_action_selection(self, setup_agent):
        """Test action selection"""
        agent, env = setup_agent
        
        obs, _ = env.reset()
        hetero_data = agent.get_hetero_data(obs)
        
        # Test action selection
        action, log_prob, entropy = agent.select_action(hetero_data)
        
        assert isinstance(action, int)
        assert 0 <= action < agent.action_dim
        assert isinstance(log_prob, float)
        assert isinstance(entropy, float)
        assert not np.isnan(log_prob)
        assert not np.isnan(entropy)
    
    def test_gae_computation(self, setup_agent):
        """Test Generalized Advantage Estimation"""
        agent, env = setup_agent
        
        # Sample data
        rewards = [0.1, 0.2, 0.3, -0.1, 0.5]
        values = [0.15, 0.25, 0.2, 0.1, 0.4]
        next_values = [0.25, 0.2, 0.1, 0.4, 0.0]
        dones = [False, False, False, False, True]
        
        advantages, returns = agent.compute_gae(rewards, values, next_values, dones)
        
        assert len(advantages) == len(rewards)
        assert len(returns) == len(rewards)
        assert all(isinstance(adv, float) for adv in advantages)
        assert all(isinstance(ret, float) for ret in returns)
    
    def test_train_episode(self, setup_agent):
        """Test training one episode"""
        agent, env = setup_agent
        
        # Run one training episode
        episode_reward, episode_steps = agent.train_episode()
        
        assert isinstance(episode_reward, (int, float))
        assert isinstance(episode_steps, int)
        assert episode_steps > 0
        assert agent.episode == 1
        assert agent.total_steps >= episode_steps
        
        print(f"Episode completed: reward={episode_reward:.2f}, steps={episode_steps}")
    
    @patch('torch.save')
    def test_model_saving(self, mock_save, setup_agent):
        """Test model saving"""
        agent, env = setup_agent
        
        agent.save_models('test_model')
        
        # Check that torch.save was called
        mock_save.assert_called_once()
        
        # Check the saved data structure
        call_args = mock_save.call_args[0]
        saved_data = call_args[0]
        
        assert 'policy_state_dict' in saved_data
        assert 'value_state_dict' in saved_data
        assert 'policy_optimizer' in saved_data
        assert 'value_optimizer' in saved_data
        assert 'episode' in saved_data
        assert 'best_reward' in saved_data


class TestTrainingUtilities:
    """Test training utilities"""
    
    def test_training_metrics(self):
        """Test training metrics dataclass"""
        metrics = TrainingMetrics(
            episode=1,
            episode_reward=0.5,
            episode_steps=100,
            avg_reward=0.3,
            policy_loss=0.1,
            value_loss=0.05,
            entropy=1.2,
            learning_rate=3e-4,
            epsilon=0.1,
            time_elapsed=60.0,
            on_time_performance=0.85,
            safety_violations=2,
            total_delay=5.5,
            throughput=8,
            fuel_efficiency=0.75
        )
        
        assert metrics.episode == 1
        assert metrics.episode_reward == 0.5
        assert metrics.on_time_performance == 0.85
    
    def test_training_monitor(self):
        """Test training monitor"""
        with tempfile.TemporaryDirectory() as temp_dir:
            monitor = TrainingMonitor(log_dir=temp_dir, use_wandb=False)
            
            # Test logging
            metrics = TrainingMetrics(
                episode=1, episode_reward=0.5, episode_steps=100,
                avg_reward=0.3, policy_loss=0.1, value_loss=0.05,
                entropy=1.2, learning_rate=3e-4, epsilon=0.1,
                time_elapsed=60.0, on_time_performance=0.85,
                safety_violations=2, total_delay=5.5, throughput=8,
                fuel_efficiency=0.75
            )
            
            monitor.log_episode(metrics)
            
            assert len(monitor.metrics_history) == 1
            assert len(monitor.episode_rewards) == 1
            assert monitor.episode_rewards[0] == 0.5
            
            monitor.close()
    
    def test_hyperparameter_tuner(self):
        """Test hyperparameter tuner"""
        # Create simple environment
        loader = DataLoader()
        network = loader.load_complete_network()
        env = RailwayEnvironment(network)
        
        tuner = HyperparameterTuner(env, trials=2)
        
        # Test hyperparameter sampling
        config = tuner.sample_hyperparameters()
        assert isinstance(config, RLConfig)
        assert config.gnn_config is not None
        assert config.learning_rate > 0
        assert len(config.policy_hidden_dims) > 0
    
    def test_model_evaluator(self):
        """Test model evaluator"""
        loader = DataLoader()
        network = loader.load_complete_network()
        env = RailwayEnvironment(network)
        agent = create_rl_agent(env)
        
        evaluator = ModelEvaluator(agent, env)
        
        # Test evaluation (short)
        results = evaluator.evaluate_episodes(num_episodes=2)
        
        assert 'avg_reward' in results
        assert 'std_reward' in results
        assert 'avg_steps' in results
        assert 'success_rate' in results
        assert len(results['episode_rewards']) == 2


class TestIntegration:
    """Integration tests"""
    
    def test_end_to_end_training(self):
        """Test complete training pipeline (short version)"""
        # Setup
        loader = DataLoader()
        network = loader.load_complete_network()
        env = RailwayEnvironment(network)
        
        # Create configuration
        gnn_config = GraphConfig(
            train_embed_dim=16,
            station_embed_dim=12,
            track_embed_dim=8,
            hidden_dim=32,
            output_dim=16
        )
        
        config = RLConfig(
            gnn_config=gnn_config,
            policy_hidden_dims=[32, 16],
            value_hidden_dims=[32, 16],
            max_episodes=5,  # Very short for testing
            episodes_per_update=2
        )
        
        # Create agent
        agent = PPOAgent(config, env)
        
        # Train for a few episodes
        initial_episode = agent.episode
        for _ in range(3):
            episode_reward, episode_steps = agent.train_episode()
            assert isinstance(episode_reward, (int, float))
            assert isinstance(episode_steps, int)
            assert episode_steps > 0
        
        # Check training progress
        assert agent.episode == initial_episode + 3
        assert agent.total_steps > 0
        
        print("✓ End-to-end training test passed")
    
    def test_gnn_rl_integration(self):
        """Test GNN and RL integration"""
        loader = DataLoader()
        network = loader.load_complete_network()
        env = RailwayEnvironment(network)
        agent = create_rl_agent(env)
        
        # Test that GNN embeddings flow through the system
        obs, _ = env.reset()
        hetero_data = agent.get_hetero_data(obs)
        
        # Test policy network uses GNN
        policy_output = agent.policy_net(hetero_data)
        assert 'gnn_embeddings' in policy_output
        assert 'action_logits' in policy_output
        
        # Test value network uses GNN  
        value = agent.value_net(hetero_data)
        assert isinstance(value, torch.Tensor)
        
        print("✓ GNN-RL integration test passed")


def run_all_tests():
    """Run all tests with detailed output"""
    print("Running RL Agent Tests")
    print("=" * 25)
    
    # Test classes to run
    test_classes = [
        TestRLConfig,
        TestPolicyNetwork, 
        TestValueNetwork,
        TestExperienceBuffer,
        TestPPOAgent,
        TestTrainingUtilities,
        TestIntegration
    ]
    
    total_tests = 0
    passed_tests = 0
    
    for test_class in test_classes:
        print(f"\n{test_class.__name__}:")
        
        # Get test methods
        test_methods = [method for method in dir(test_class) 
                       if method.startswith('test_')]
        
        for method_name in test_methods:
            total_tests += 1
            try:
                # Create instance and run test
                instance = test_class()
                
                # Handle fixture setup if needed
                if hasattr(instance, method_name):
                    method = getattr(instance, method_name)
                    
                    # Check if method needs fixtures
                    if 'setup_network' in method.__code__.co_varnames:
                        fixture_result = instance.setup_network()
                        method(fixture_result)
                    elif 'setup_value_network' in method.__code__.co_varnames:
                        fixture_result = instance.setup_value_network()
                        method(fixture_result)
                    elif 'setup_agent' in method.__code__.co_varnames:
                        fixture_result = instance.setup_agent()
                        method(fixture_result)
                    else:
                        method()
                    
                    print(f"  ✓ {method_name}")
                    passed_tests += 1
                    
            except Exception as e:
                print(f"  ✗ {method_name}: {str(e)}")
    
    print(f"\nTest Results: {passed_tests}/{total_tests} passed")
    
    if passed_tests == total_tests:
        print("🎉 All tests passed!")
        return True
    else:
        print("❌ Some tests failed")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)