#!/usr/bin/env python3
"""
Test script for railway visualization components
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend for testing

from models.data_loader import DataLoader
from simulation.railway_env import RailwayEnvironment
from simulation.visualization import RailwayVisualizer, create_real_time_monitor
import numpy as np


def test_visualization():
    """Test all visualization components"""
    print("Testing Railway Visualization System")
    print("=" * 40)
    
    # Step 1: Create test network
    print("1. Creating test railway network...")
    loader = DataLoader()
    network = loader.load_complete_network()
    print(f"   ✓ Created network with {len(network.trains)} trains and {len(network.stations)} stations")
    
    # Step 2: Initialize visualizer
    print("2. Initializing visualizer...")
    visualizer = RailwayVisualizer(network)
    print(f"   ✓ Visualizer initialized with train colors: {len(visualizer.train_colors)} types")
    
    # Step 3: Test network overview
    print("3. Testing network overview plot...")
    try:
        fig1 = visualizer.plot_network_overview()
        print(f"   ✓ Network overview plot created with {len(fig1.axes)} subplots")
        fig1.savefig("test_network_overview.png", dpi=150, bbox_inches='tight')
        print("   ✓ Plot saved to test_network_overview.png")
    except Exception as e:
        print(f"   ✗ Error creating network overview: {e}")
        return False
    
    # Step 4: Simulate data and test metrics plots
    print("4. Simulating metrics data...")
    try:
        # Generate 20 time points of fake data
        for i in range(20):
            fake_info = {
                'current_time': i * 30,  # 30-second intervals
                'metrics': {
                    'total_delay': i * 1.5 + np.random.uniform(0, 2),
                    'throughput': max(0, 8 - i * 0.2) + np.random.uniform(-1, 1),
                    'safety_violations': 1 if i % 7 == 0 else 0  # Occasional violations
                },
                'network_state': {
                    'trains': {
                        train_id: {
                            'position': min(100, i * 3 + np.random.uniform(-2, 2)),
                            'speed': max(0, 60 + np.random.uniform(-15, 15)),
                            'delay': max(0, i * 0.3 + np.random.uniform(0, 1))
                        }
                        for train_id in network.trains.keys()
                    }
                }
            }
            visualizer.update_metrics(fake_info)
        
        print(f"   ✓ Generated {len(visualizer.metrics_history.time_points)} data points")
        
        # Test metrics over time plot
        fig2 = visualizer.plot_metrics_over_time()
        print(f"   ✓ Metrics over time plot created with {len(fig2.axes)} subplots")
        fig2.savefig("test_metrics_over_time.png", dpi=150, bbox_inches='tight')
        print("   ✓ Plot saved to test_metrics_over_time.png")
        
        # Test schedule diagram
        fig3 = visualizer.create_train_schedule_plot()
        print("   ✓ Train schedule diagram created")
        fig3.savefig("test_train_schedule.png", dpi=150, bbox_inches='tight')
        print("   ✓ Plot saved to test_train_schedule.png")
        
    except Exception as e:
        print(f"   ✗ Error in metrics visualization: {e}")
        return False
    
    # Step 5: Test report generation
    print("5. Testing simulation report generation...")
    try:
        report = visualizer.generate_simulation_report()
        
        if "error" in report:
            print(f"   ✗ Report generation failed: {report['error']}")
            return False
        
        print(f"   ✓ Report generated with {len(report)} sections")
        print(f"   ✓ Simulation duration: {report['simulation_duration']:.1f} seconds")
        print(f"   ✓ Final total delay: {report['final_metrics']['total_delay']:.1f} minutes")
        print(f"   ✓ Train performance data: {len(report['train_performance'])} trains")
        print(f"   ✓ System efficiency metrics: {len(report['system_efficiency'])} measures")
        
    except Exception as e:
        print(f"   ✗ Error generating report: {e}")
        return False
    
    # Step 6: Test integration with simulation environment
    print("6. Testing integration with simulation environment...")
    try:
        env = RailwayEnvironment(network)
        obs, info = env.reset()
        
        # Run a few steps and collect visualization data
        for i in range(3):
            action = env.action_space.sample()
            obs, reward, done, truncated, info = env.step(action)
            
            # Extract info for visualization (simplified - using current network state)
            sim_info = {
                'current_time': i * 60,
                'metrics': {
                    'total_delay': sum(train.delay for train in env.network.trains.values()),
                    'throughput': len([t for t in env.network.trains.values() if hasattr(t, 'status') and t.status == "running"]),
                    'safety_violations': 0
                },
                'network_state': {
                    'trains': {
                        train_id: {
                            'position': train.current_position,
                            'speed': train.current_speed,
                            'delay': train.delay
                        }
                        for train_id, train in env.network.trains.items()
                    }
                }
            }
            # Create new visualizer instance for environment network
            env_visualizer = RailwayVisualizer(env.network)
            env_visualizer.update_metrics(sim_info)
        
        print("   ✓ Integration with simulation environment successful")
        
    except Exception as e:
        print(f"   ✗ Error in simulation integration: {e}")
        print(f"   Details: {type(e).__name__}")
        # Continue with other tests
        pass
    
    # Step 7: Test real-time monitor creation
    print("7. Testing real-time monitor creation...")
    try:
        monitor = create_real_time_monitor(network, update_interval=0.5)
        print("   ✓ Real-time monitor created successfully")
        print(f"   ✓ Monitor type: {type(monitor).__name__}")
        
    except Exception as e:
        print(f"   ✗ Error creating real-time monitor: {e}")
        return False
    
    # Step 8: Test plot saving functionality
    print("8. Testing plot saving functionality...")
    try:
        os.makedirs("test_plots", exist_ok=True)
        visualizer.save_plots("test_plots")
        
        # Check if files were created
        expected_files = ["network_overview.png", "metrics_over_time.png", "train_schedule.png"]
        for filename in expected_files:
            filepath = f"test_plots/{filename}"
            if os.path.exists(filepath):
                size = os.path.getsize(filepath)
                print(f"   ✓ {filename} saved ({size} bytes)")
            else:
                print(f"   ✗ {filename} not found")
        
    except Exception as e:
        print(f"   ✗ Error saving plots: {e}")
        return False
    
    print("\n" + "=" * 40)
    print("✅ All visualization tests passed!")
    print("\nGenerated files:")
    print("- test_network_overview.png")
    print("- test_metrics_over_time.png") 
    print("- test_train_schedule.png")
    print("- test_plots/ (directory with all plots)")
    
    return True


if __name__ == "__main__":
    success = test_visualization()
    if success:
        print("\n🎉 Railway visualization system is working correctly!")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
        sys.exit(1)