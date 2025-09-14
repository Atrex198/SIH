#!/usr/bin/env python3
"""
Test script for railway simulation environment
"""

import sys
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_simulation_environment():
    """Test the railway simulation environment"""
    print("Testing Railway Simulation Environment")
    print("=" * 50)
    
    try:
        # Import required modules
        from models.data_loader import DataLoader
        from simulation.railway_env import RailwayEnvironment, SimulationConfig
        print("✓ Simulation modules imported successfully")
        
        # Load network
        loader = DataLoader()
        network = loader.load_complete_network()
        print(f"✓ Network loaded: {len(network.trains)} trains")
        
        # Create environment configuration
        config = {
            'simulation': {
                'time_step': 1.0,
                'max_simulation_time': 300.0,  # 5 minutes for testing
                'delay_penalty': -1.0,
                'throughput_reward': 2.0,
                'safety_penalty': -100.0
            }
        }
        
        # Create environment
        env = RailwayEnvironment(config)
        env.load_network(network)
        print("✓ Railway environment created and loaded")
        
        # Test reset
        obs, info = env.reset()
        print(f"✓ Environment reset, observation shape: {obs.shape}")
        print(f"  - Action space: {env.action_space}")
        print(f"  - Observation space: {env.observation_space.shape}")
        
        # Test simulation steps
        total_reward = 0
        for step in range(20):
            # Random action for testing
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            
            total_reward += reward
            
            if step % 5 == 0:
                metrics = info['metrics']
                print(f"Step {step:2d}: "
                      f"reward={reward:6.2f}, "
                      f"delay={metrics['total_delay']:5.1f}min, "
                      f"throughput={metrics['throughput']:4.2f}, "
                      f"conflicts={info['conflicts']}")
            
            if terminated or truncated:
                print(f"Episode terminated at step {step}")
                break
        
        # Get final summary
        summary = env.get_simulation_summary()
        print("\n" + "=" * 50)
        print("SIMULATION COMPLETED SUCCESSFULLY")
        print(f"Total reward: {total_reward:.2f}")
        print(f"Final metrics: {summary['final_metrics']}")
        print(f"Simulation time: {summary['simulation_time']:.1f} seconds")
        
        # Test train states
        print(f"\nTrain final states:")
        for train_id, state in summary['train_states'].items():
            print(f"  {train_id}: pos={state['position']:5.1f}km, "
                  f"speed={state['speed']:4.1f}km/h, "
                  f"delay={state['delay']:4.1f}min")
        
        return True
        
    except Exception as e:
        print(f"✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_simulation_environment()
    sys.exit(0 if success else 1)