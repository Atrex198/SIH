"""
Railway Simulation Visualization

This module provides visualization capabilities for the railway simulation,
including real-time monitoring, what-if analysis, and training progress tracking.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
import logging
from dataclasses import dataclass
import time
from collections import defaultdict

from models.railway_network import RailwayNetwork, Train, TrainType

logger = logging.getLogger(__name__)


@dataclass
class SimulationMetrics:
    """Container for simulation metrics over time"""
    time_points: List[float]
    total_delays: List[float]
    throughput: List[float]
    safety_violations: List[int]
    train_positions: Dict[str, List[float]]
    train_speeds: Dict[str, List[float]]
    train_delays: Dict[str, List[float]]


class RailwayVisualizer:
    """
    Provides visualization capabilities for railway simulation
    """
    
    def __init__(self, network: RailwayNetwork):
        self.network = network
        self.metrics_history = SimulationMetrics(
            time_points=[],
            total_delays=[],
            throughput=[],
            safety_violations=[],
            train_positions={train_id: [] for train_id in network.trains.keys()},
            train_speeds={train_id: [] for train_id in network.trains.keys()},
            train_delays={train_id: [] for train_id in network.trains.keys()}
        )
        
        # Color mapping for different train types
        self.train_colors = {
            TrainType.RAJDHANI: 'red',
            TrainType.SHATABDI: 'blue',
            TrainType.VANDE_BHARAT: 'green',
            TrainType.MAIL_EXPRESS: 'orange',
            TrainType.PASSENGER: 'purple',
            TrainType.FREIGHT: 'brown'
        }
    
    def update_metrics(self, simulation_info: Dict[str, Any]):
        """Update metrics history with current simulation state"""
        current_time = simulation_info['current_time']
        metrics = simulation_info['metrics']
        network_state = simulation_info['network_state']
        
        # Update time series data
        self.metrics_history.time_points.append(current_time)
        self.metrics_history.total_delays.append(metrics['total_delay'])
        self.metrics_history.throughput.append(metrics['throughput'])
        self.metrics_history.safety_violations.append(metrics.get('safety_violations', 0))
        
        # Update train-specific data
        for train_id, train_state in network_state['trains'].items():
            if train_id in self.metrics_history.train_positions:
                self.metrics_history.train_positions[train_id].append(train_state['position'])
                self.metrics_history.train_speeds[train_id].append(train_state['speed'])
                self.metrics_history.train_delays[train_id].append(train_state['delay'])
    
    def plot_network_overview(self, figsize=(12, 8)) -> plt.Figure:
        """Create overview plot of the railway network"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Railway Network Overview', fontsize=16)
        
        # 1. Train positions
        ax1.set_title('Current Train Positions')
        ax1.set_xlabel('Position (km)')
        ax1.set_ylabel('Trains')
        
        y_pos = 0
        train_labels = []
        for train_id, train in self.network.trains.items():
            color = self.train_colors.get(train.train_type, 'gray')
            ax1.scatter(train.current_position, y_pos, 
                       c=color, s=100, alpha=0.7, label=train.train_type.value)
            train_labels.append(f"{train_id} ({train.name})")
            y_pos += 1
        
        ax1.set_yticks(range(len(train_labels)))
        ax1.set_yticklabels(train_labels)
        ax1.grid(True, alpha=0.3)
        
        # Add stations
        for station_id, station in self.network.stations.items():
            ax1.axvline(x=station.position, color='black', linestyle='--', alpha=0.5)
            ax1.text(station.position, len(train_labels), station.name, 
                    rotation=90, ha='right', va='bottom', fontsize=8)
        
        # 2. Track occupancy
        ax2.set_title('Track Segment Status')
        ax2.set_xlabel('Track Segments')
        ax2.set_ylabel('Occupancy Status')
        
        track_names = list(self.network.track_segments.keys())
        occupancy = [1 if self.network.track_segments[track_id].is_occupied else 0 
                    for track_id in track_names]
        
        bars = ax2.bar(range(len(track_names)), occupancy, 
                      color=['red' if occ else 'green' for occ in occupancy])
        ax2.set_xticks(range(len(track_names)))
        ax2.set_xticklabels(track_names, rotation=45)
        ax2.set_ylim(0, 1)
        ax2.set_yticks([0, 1])
        ax2.set_yticklabels(['Free', 'Occupied'])
        
        # 3. Platform availability
        ax3.set_title('Station Platform Availability')
        ax3.set_xlabel('Stations')
        ax3.set_ylabel('Available Platforms')
        
        station_names = list(self.network.stations.keys())
        available_platforms = [len(self.network.stations[station_id].get_available_platforms()) 
                             for station_id in station_names]
        total_platforms = [self.network.stations[station_id].num_platforms 
                          for station_id in station_names]
        
        x_pos = range(len(station_names))
        ax3.bar(x_pos, total_platforms, color='lightblue', alpha=0.7, label='Total')
        ax3.bar(x_pos, available_platforms, color='darkblue', alpha=0.8, label='Available')
        ax3.set_xticks(x_pos)
        ax3.set_xticklabels(station_names)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # 4. Train priorities and delays
        ax4.set_title('Train Priorities vs Current Delays')
        ax4.set_xlabel('Priority Score')
        ax4.set_ylabel('Delay (minutes)')
        
        for train_id, train in self.network.trains.items():
            color = self.train_colors.get(train.train_type, 'gray')
            ax4.scatter(train.get_priority_score(), train.delay, 
                       c=color, s=100, alpha=0.7, label=train.train_type.value)
        
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def plot_metrics_over_time(self, figsize=(14, 10)) -> plt.Figure:
        """Plot simulation metrics over time"""
        if not self.metrics_history.time_points:
            raise ValueError("No metrics data available. Run simulation first.")
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=figsize)
        fig.suptitle('Simulation Metrics Over Time', fontsize=16)
        
        time_points = np.array(self.metrics_history.time_points) / 60  # Convert to minutes
        
        # 1. Total system delay
        ax1.plot(time_points, self.metrics_history.total_delays, 'r-', linewidth=2)
        ax1.set_title('Total System Delay')
        ax1.set_xlabel('Time (minutes)')
        ax1.set_ylabel('Total Delay (minutes)')
        ax1.grid(True, alpha=0.3)
        
        # 2. Throughput
        ax2.plot(time_points, self.metrics_history.throughput, 'g-', linewidth=2)
        ax2.set_title('System Throughput')
        ax2.set_xlabel('Time (minutes)')
        ax2.set_ylabel('Trains per Hour')
        ax2.grid(True, alpha=0.3)
        
        # 3. Train positions
        ax3.set_title('Train Positions Over Time')
        ax3.set_xlabel('Time (minutes)')
        ax3.set_ylabel('Position (km)')
        
        for train_id, positions in self.metrics_history.train_positions.items():
            if positions:  # Only plot if we have data
                train = self.network.trains[train_id]
                color = self.train_colors.get(train.train_type, 'gray')
                ax3.plot(time_points[:len(positions)], positions, 
                        color=color, linewidth=2, alpha=0.7, 
                        label=f"{train_id} ({train.train_type.value})")
        
        ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax3.grid(True, alpha=0.3)
        
        # 4. Individual train delays
        ax4.set_title('Individual Train Delays')
        ax4.set_xlabel('Time (minutes)')
        ax4.set_ylabel('Delay (minutes)')
        
        for train_id, delays in self.metrics_history.train_delays.items():
            if delays:  # Only plot if we have data
                train = self.network.trains[train_id]
                color = self.train_colors.get(train.train_type, 'gray')
                ax4.plot(time_points[:len(delays)], delays, 
                        color=color, linewidth=2, alpha=0.7, 
                        label=f"{train_id}")
        
        ax4.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        return fig
    
    def create_train_schedule_plot(self, figsize=(12, 8)) -> plt.Figure:
        """Create a train schedule visualization (time-distance diagram)"""
        fig, ax = plt.subplots(figsize=figsize)
        
        if not self.metrics_history.time_points:
            ax.text(0.5, 0.5, 'No simulation data available', 
                   ha='center', va='center', transform=ax.transAxes)
            return fig
        
        ax.set_title('Train Schedule Diagram (Time-Distance)', fontsize=14)
        ax.set_xlabel('Time (minutes)')
        ax.set_ylabel('Distance (km)')
        
        time_points = np.array(self.metrics_history.time_points) / 60  # Convert to minutes
        
        # Plot each train's trajectory
        for train_id, positions in self.metrics_history.train_positions.items():
            if positions:
                train = self.network.trains[train_id]
                color = self.train_colors.get(train.train_type, 'gray')
                
                # Plot trajectory
                ax.plot(time_points[:len(positions)], positions, 
                       color=color, linewidth=3, alpha=0.8, 
                       label=f"{train_id} ({train.train_type.value})")
                
                # Mark current position
                if positions:
                    ax.scatter(time_points[len(positions)-1], positions[-1], 
                             color=color, s=100, zorder=5)
        
        # Add station lines
        for station_id, station in self.network.stations.items():
            ax.axhline(y=station.position, color='black', linestyle='--', alpha=0.5)
            ax.text(max(time_points) * 1.02, station.position, station.name, 
                   ha='left', va='center', fontsize=10)
        
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig
    
    def generate_simulation_report(self) -> Dict[str, Any]:
        """Generate comprehensive simulation report"""
        if not self.metrics_history.time_points:
            return {"error": "No simulation data available"}
        
        report = {
            "simulation_duration": self.metrics_history.time_points[-1],
            "total_trains": len(self.network.trains),
            "final_metrics": {
                "total_delay": self.metrics_history.total_delays[-1],
                "final_throughput": self.metrics_history.throughput[-1],
                "safety_violations": sum(self.metrics_history.safety_violations)
            },
            "train_performance": {},
            "system_efficiency": {}
        }
        
        # Analyze individual train performance
        for train_id, train in self.network.trains.items():
            positions = self.metrics_history.train_positions[train_id]
            delays = self.metrics_history.train_delays[train_id]
            
            if positions and delays:
                report["train_performance"][train_id] = {
                    "type": train.train_type.value,
                    "priority": train.get_priority_score(),
                    "distance_covered": positions[-1] if positions else 0,
                    "final_delay": delays[-1] if delays else 0,
                    "max_delay": max(delays) if delays else 0,
                    "avg_delay": np.mean(delays) if delays else 0
                }
        
        # System efficiency analysis
        total_delays = self.metrics_history.total_delays
        throughputs = self.metrics_history.throughput
        
        report["system_efficiency"] = {
            "peak_delay": max(total_delays) if total_delays else 0,
            "avg_delay": np.mean(total_delays) if total_delays else 0,
            "peak_throughput": max(throughputs) if throughputs else 0,
            "avg_throughput": np.mean(throughputs) if throughputs else 0,
            "delay_trend": "increasing" if total_delays and total_delays[-1] > total_delays[0] else "stable"
        }
        
        return report
    
    def save_plots(self, output_dir: str = "logs/plots"):
        """Save all visualization plots to files"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # Network overview
            fig1 = self.plot_network_overview()
            fig1.savefig(f"{output_dir}/network_overview.png", dpi=300, bbox_inches='tight')
            plt.close(fig1)
            
            # Metrics over time
            if self.metrics_history.time_points:
                fig2 = self.plot_metrics_over_time()
                fig2.savefig(f"{output_dir}/metrics_over_time.png", dpi=300, bbox_inches='tight')
                plt.close(fig2)
                
                # Schedule diagram
                fig3 = self.create_train_schedule_plot()
                fig3.savefig(f"{output_dir}/train_schedule.png", dpi=300, bbox_inches='tight')
                plt.close(fig3)
            
            logger.info(f"Plots saved to {output_dir}/")
            
        except Exception as e:
            logger.error(f"Error saving plots: {e}")


def create_real_time_monitor(network: RailwayNetwork, 
                           update_interval: float = 1.0) -> RailwayVisualizer:
    """
    Create a real-time visualization monitor for the simulation
    
    Args:
        network: Railway network to monitor
        update_interval: Update frequency in seconds
    
    Returns:
        RailwayVisualizer instance configured for real-time monitoring
    """
    visualizer = RailwayVisualizer(network)
    
    # Configure matplotlib for interactive mode
    plt.ion()
    
    return visualizer


if __name__ == "__main__":
    # Test visualization
    from models.data_loader import DataLoader
    from simulation.railway_env import RailwayEnvironment
    
    print("Testing Railway Visualization")
    print("=" * 30)
    
    # Load network
    loader = DataLoader()
    network = loader.load_complete_network()
    
    # Create visualizer
    visualizer = RailwayVisualizer(network)
    
    # Test network overview plot
    fig = visualizer.plot_network_overview()
    fig.savefig("test_network_overview.png", dpi=150)
    print("✓ Network overview plot created")
    
    # Simulate some metrics for testing
    for i in range(10):
        fake_info = {
            'current_time': i * 60,  # 1 minute intervals
            'metrics': {
                'total_delay': i * 2,
                'throughput': max(0, 5 - i * 0.5),
                'safety_violations': 0
            },
            'network_state': {
                'trains': {
                    train_id: {
                        'position': i * 5 + np.random.uniform(-1, 1),
                        'speed': 60 + np.random.uniform(-10, 10),
                        'delay': i * 0.5 + np.random.uniform(0, 2)
                    }
                    for train_id in network.trains.keys()
                }
            }
        }
        visualizer.update_metrics(fake_info)
    
    # Test metrics plot
    fig2 = visualizer.plot_metrics_over_time()
    fig2.savefig("test_metrics_over_time.png", dpi=150)
    print("✓ Metrics over time plot created")
    
    # Test report generation
    report = visualizer.generate_simulation_report()
    print("✓ Simulation report generated")
    print(f"Report summary: {len(report)} sections")
    
    plt.close('all')
    print("✓ Visualization test completed")