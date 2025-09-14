"""
Railway Simulation Environment

This module provides a high-fidelity railway simulation environment for:
1. Training reinforcement learning agents
2. What-if analysis for decision support
3. Testing optimization algorithms

The environment integrates with our railway network data models and provides
a gymnasium-compatible interface for RL training.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import logging
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import time
import copy

from models.railway_network import (
    RailwayNetwork, Train, Station, TrackSegment, 
    TrainType, NodeType, EdgeType
)

logger = logging.getLogger(__name__)


@dataclass
class SimulationConfig:
    """Configuration for railway simulation"""
    time_step: float = 1.0          # seconds
    max_simulation_time: float = 3600.0  # 1 hour
    real_time_factor: float = 1.0    # simulation speed multiplier
    
    # Physics parameters
    max_acceleration: float = 0.8    # m/s²
    max_braking: float = 1.2        # m/s²
    safety_buffer: float = 0.5      # km minimum separation
    
    # Reward parameters
    delay_penalty: float = -1.0
    throughput_reward: float = 2.0
    safety_penalty: float = -100.0
    priority_bonus: float = 1.5


class TrainSimulator:
    """
    Simulates individual train movement and physics
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
    
    def update_train_position(self, train: Train, dt: float, target_speed: float = None) -> None:
        """
        Update train position based on physics and constraints
        
        Args:
            train: Train object to update
            dt: Time step in seconds
            target_speed: Desired speed in km/h (if None, use train.target_speed)
        """
        if target_speed is None:
            target_speed = train.target_speed
        
        # Convert speeds to m/s for calculations
        current_speed_ms = train.speed * 1000 / 3600
        target_speed_ms = target_speed * 1000 / 3600
        max_speed_ms = train.max_speed * 1000 / 3600
        
        # Calculate acceleration/deceleration
        speed_diff = target_speed_ms - current_speed_ms
        
        if speed_diff > 0:  # Accelerating
            acceleration = min(train.acceleration, self.config.max_acceleration)
            new_speed_ms = min(current_speed_ms + acceleration * dt, 
                              min(target_speed_ms, max_speed_ms))
        elif speed_diff < 0:  # Braking
            deceleration = min(train.braking_rate, self.config.max_braking)
            new_speed_ms = max(current_speed_ms - deceleration * dt, 
                              max(target_speed_ms, 0))
        else:  # Maintaining speed
            new_speed_ms = current_speed_ms
        
        # Update train speed (convert back to km/h)
        train.speed = new_speed_ms * 3600 / 1000
        
        # Update position (convert speed to km/s for position calculation)
        distance_km = new_speed_ms * dt / 1000
        train.current_position += distance_km
    
    def check_collision_risk(self, train1: Train, train2: Train, 
                           network: RailwayNetwork) -> float:
        """
        Calculate collision risk between two trains
        
        Returns:
            Risk score (0-1, where 1 = immediate collision risk)
        """
        # Simple distance-based risk for now
        distance = abs(train1.current_position - train2.current_position)
        
        if distance < self.config.safety_buffer:
            return 1.0  # High risk
        elif distance < self.config.safety_buffer * 2:
            return (self.config.safety_buffer * 2 - distance) / self.config.safety_buffer
        else:
            return 0.0  # No risk
    
    def calculate_travel_time(self, start_pos: float, end_pos: float, 
                            train: Train) -> float:
        """
        Estimate travel time between positions for a train
        """
        distance_km = abs(end_pos - start_pos)
        if distance_km == 0:
            return 0.0
        
        # Simple estimation - can be enhanced with acceleration profiles
        avg_speed_kmh = min(train.target_speed, train.max_speed) * 0.8  # 80% of max for realism
        travel_time_hours = distance_km / avg_speed_kmh
        return travel_time_hours * 3600  # convert to seconds


class DisruptionGenerator:
    """
    Generates realistic railway disruptions for training and testing
    """
    
    def __init__(self, config: SimulationConfig):
        self.config = config
        self.disruptions = []
    
    def generate_random_disruption(self, network: RailwayNetwork, 
                                 current_time: float) -> Optional[Dict[str, Any]]:
        """
        Generate a random disruption event
        
        Returns:
            Disruption dictionary or None if no disruption
        """
        # Disruption probability (adjustable based on realism needs)
        disruption_prob = 0.001  # Very low probability per time step
        
        if np.random.random() > disruption_prob:
            return None
        
        disruption_types = [
            'train_breakdown', 'track_maintenance', 'signal_failure', 
            'weather_delay', 'passenger_incident'
        ]
        
        disruption_type = np.random.choice(disruption_types)
        
        if disruption_type == 'train_breakdown':
            # Random train breakdown
            train_id = np.random.choice(list(network.trains.keys()))
            duration = np.random.uniform(300, 1800)  # 5-30 minutes
            
            return {
                'type': 'train_breakdown',
                'train_id': train_id,
                'start_time': current_time,
                'duration': duration,
                'description': f'Train {train_id} breakdown'
            }
        
        elif disruption_type == 'track_maintenance':
            # Random track maintenance
            track_id = np.random.choice(list(network.track_segments.keys()))
            duration = np.random.uniform(600, 3600)  # 10-60 minutes
            
            return {
                'type': 'track_maintenance',
                'track_id': track_id,
                'start_time': current_time,
                'duration': duration,
                'speed_limit': 30.0,  # km/h reduced speed
                'description': f'Track {track_id} maintenance'
            }
        
        return None
    
    def apply_disruption(self, disruption: Dict[str, Any], 
                        network: RailwayNetwork) -> None:
        """Apply a disruption to the network"""
        if disruption['type'] == 'train_breakdown':
            train_id = disruption['train_id']
            if train_id in network.trains:
                # Stop the train
                network.trains[train_id].target_speed = 0.0
                logger.info(f"Applied train breakdown to {train_id}")
        
        elif disruption['type'] == 'track_maintenance':
            track_id = disruption['track_id']
            if track_id in network.track_segments:
                # Reduce track speed limit
                network.track_segments[track_id].max_speed = disruption['speed_limit']
                logger.info(f"Applied track maintenance to {track_id}")


class RailwayEnvironment(gym.Env):
    """
    Gymnasium-compatible railway environment for RL training
    """
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        
        self.config = SimulationConfig(**config.get('simulation', {}))
        self.network: Optional[RailwayNetwork] = None
        self.train_simulator = TrainSimulator(self.config)
        self.disruption_generator = DisruptionGenerator(self.config)
        
        # Simulation state
        self.current_time = 0.0
        self.episode_step = 0
        self.max_steps = int(self.config.max_simulation_time / self.config.time_step)
        
        # Metrics tracking
        self.metrics = {
            'total_delay': 0.0,
            'trains_completed': 0,
            'safety_violations': 0,
            'throughput': 0.0
        }
        
        # Action and observation spaces (will be set when network is loaded)
        self.action_space = None
        self.observation_space = None
        
        logger.info("Railway environment initialized")
    
    def load_network(self, network: RailwayNetwork):
        """Load railway network into the environment"""
        self.network = network
        self._setup_spaces()
        logger.info(f"Network loaded with {len(network.trains)} trains")
    
    def _setup_spaces(self):
        """Setup action and observation spaces based on network"""
        if not self.network:
            return
        
        num_trains = len(self.network.trains)
        num_conflicts = 10  # Maximum expected conflicts at any time
        
        # Action space: Priority decisions for conflicts
        # Each action is a choice between trains for right-of-way
        self.action_space = spaces.MultiDiscrete([2] * num_conflicts)
        
        # Observation space: Network state vector
        # [train_positions, train_speeds, train_delays, track_occupancy, ...]
        obs_dim = (
            num_trains * 4 +        # train: position, speed, delay, priority
            len(self.network.track_segments) * 2 +  # track: occupancy, speed_limit
            len(self.network.stations) * 2 +        # station: available_platforms, total_platforms
            4                       # global: current_time, total_delay, throughput, conflicts
        )
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )
    
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None):
        """Reset environment to initial state"""
        super().reset(seed=seed)
        
        if not self.network:
            raise ValueError("Network not loaded. Call load_network() first.")
        
        # Reset simulation state
        self.current_time = 0.0
        self.episode_step = 0
        
        # Reset metrics
        self.metrics = {
            'total_delay': 0.0,
            'trains_completed': 0,
            'safety_violations': 0,
            'throughput': 0.0
        }
        
        # Reset trains to initial positions
        for train in self.network.trains.values():
            train.current_position = 0.0  # Start at first station
            train.speed = 0.0
            train.delay = 0.0
            train.current_station_idx = 0
        
        # Reset track occupancy
        for track in self.network.track_segments.values():
            track.release()
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def step(self, action):
        """Execute one simulation step"""
        if not self.network:
            raise ValueError("Network not loaded")
        
        # Apply actions (conflict resolutions)
        self._apply_actions(action)
        
        # Update train physics
        self._update_trains()
        
        # Check for disruptions
        disruption = self.disruption_generator.generate_random_disruption(
            self.network, self.current_time
        )
        if disruption:
            self.disruption_generator.apply_disruption(disruption, self.network)
        
        # Update metrics
        self._update_metrics()
        
        # Advance time
        self.current_time += self.config.time_step
        self.episode_step += 1
        
        # Get new observation and reward
        observation = self._get_observation()
        reward = self._calculate_reward()
        terminated = self._check_termination()
        truncated = self.episode_step >= self.max_steps
        info = self._get_info()
        
        return observation, reward, terminated, truncated, info
    
    def _apply_actions(self, action):
        """Apply RL agent actions to resolve conflicts"""
        conflicts = self.network.get_conflicts()
        
        for i, (train1_id, train2_id, resource_id) in enumerate(conflicts[:len(action)]):
            if i >= len(action):
                break
            
            # Action 0: prioritize train1, Action 1: prioritize train2
            if action[i] == 0:
                self._give_priority(train1_id, train2_id, resource_id)
            else:
                self._give_priority(train2_id, train1_id, resource_id)
    
    def _give_priority(self, priority_train_id: str, yield_train_id: str, 
                      resource_id: str):
        """Give priority to one train over another for a resource"""
        if (priority_train_id in self.network.trains and 
            yield_train_id in self.network.trains):
            
            # Simple priority implementation: slow down yielding train
            self.network.trains[yield_train_id].target_speed *= 0.5
            
            # Log the decision
            logger.debug(f"Priority given to {priority_train_id} over {yield_train_id} "
                        f"for resource {resource_id}")
    
    def _update_trains(self):
        """Update all train positions and states"""
        for train in self.network.trains.values():
            # Calculate target speed based on track constraints
            target_speed = self._calculate_target_speed(train)
            
            # Update physics
            self.train_simulator.update_train_position(
                train, self.config.time_step, target_speed
            )
            
            # Update delay based on schedule
            self._update_train_delay(train)
    
    def _calculate_target_speed(self, train: Train) -> float:
        """Calculate target speed for a train based on current constraints"""
        # Find current track segment
        current_track = None
        for track in self.network.track_segments.values():
            if (track.start_position <= train.current_position <= track.end_position or
                track.end_position <= train.current_position <= track.start_position):
                current_track = track
                break
        
        if not current_track:
            return train.target_speed
        
        # Apply track speed limit
        track_limit = current_track.max_speed
        
        # Apply safety constraints (simple headway)
        safety_limit = self._calculate_safety_speed_limit(train)
        
        return min(train.target_speed, track_limit, safety_limit)
    
    def _calculate_safety_speed_limit(self, train: Train) -> float:
        """Calculate speed limit based on safety constraints"""
        # Check distance to nearest train ahead
        min_distance = float('inf')
        
        for other_train in self.network.trains.values():
            if other_train.id == train.id:
                continue
            
            # Simple distance check (can be enhanced for realistic headway calculation)
            distance = abs(other_train.current_position - train.current_position)
            if other_train.current_position > train.current_position:  # Train ahead
                min_distance = min(min_distance, distance)
        
        # If train ahead is too close, reduce speed
        if min_distance < self.config.safety_buffer * 2:
            return train.speed * 0.5  # Reduce to half speed
        elif min_distance < self.config.safety_buffer * 4:
            return train.speed * 0.8  # Slightly reduce speed
        else:
            return train.max_speed  # Full speed allowed
    
    def _update_train_delay(self, train: Train):
        """Update train delay based on schedule"""
        # Simple delay calculation - can be enhanced with actual schedules
        expected_position = self.current_time / 3600 * 60  # Assume 60 km/h average
        actual_position = train.current_position
        
        if actual_position < expected_position:
            train.delay += (expected_position - actual_position) / 60 * self.config.time_step
    
    def _update_metrics(self):
        """Update simulation metrics"""
        total_delay = sum(train.delay for train in self.network.trains.values())
        self.metrics['total_delay'] = total_delay
        
        # Count completed trains (reached end of route)
        completed = sum(1 for train in self.network.trains.values() 
                       if train.current_position >= 60)  # Assuming 60km section
        self.metrics['trains_completed'] = completed
        
        # Calculate throughput
        if self.current_time > 0:
            self.metrics['throughput'] = completed / (self.current_time / 3600)
    
    def _get_observation(self) -> np.ndarray:
        """Get current observation vector"""
        obs = []
        
        # Train features
        for train in self.network.trains.values():
            obs.extend([
                train.current_position / 100.0,  # Normalize position
                train.speed / 120.0,             # Normalize speed
                train.delay / 60.0,              # Normalize delay
                train.get_priority_score() / 100.0  # Normalize priority
            ])
        
        # Track features
        for track in self.network.track_segments.values():
            obs.extend([
                1.0 if track.is_occupied else 0.0,
                track.max_speed / 120.0
            ])
        
        # Station features
        for station in self.network.stations.values():
            available = len(station.get_available_platforms())
            obs.extend([
                available / station.num_platforms,
                station.num_platforms / 10.0  # Normalize
            ])
        
        # Global features
        obs.extend([
            self.current_time / self.config.max_simulation_time,
            self.metrics['total_delay'] / 100.0,  # Normalize
            self.metrics['throughput'] / 10.0,     # Normalize
            len(self.network.get_conflicts()) / 10.0  # Normalize
        ])
        
        return np.array(obs, dtype=np.float32)
    
    def _calculate_reward(self) -> float:
        """Calculate reward for current state"""
        reward = 0.0
        
        # Penalty for delays
        total_delay = self.metrics['total_delay']
        reward += total_delay * self.config.delay_penalty
        
        # Reward for throughput
        throughput = self.metrics['throughput']
        reward += throughput * self.config.throughput_reward
        
        # Penalty for safety violations
        safety_violations = self._count_safety_violations()
        reward += safety_violations * self.config.safety_penalty
        
        # Bonus for high-priority train performance
        priority_bonus = self._calculate_priority_bonus()
        reward += priority_bonus * self.config.priority_bonus
        
        return reward
    
    def _count_safety_violations(self) -> int:
        """Count current safety violations"""
        violations = 0
        trains = list(self.network.trains.values())
        
        for i, train1 in enumerate(trains):
            for train2 in trains[i+1:]:
                distance = abs(train1.current_position - train2.current_position)
                if distance < self.config.safety_buffer:
                    violations += 1
        
        return violations
    
    def _calculate_priority_bonus(self) -> float:
        """Calculate bonus based on high-priority train performance"""
        bonus = 0.0
        
        for train in self.network.trains.values():
            if train.train_type in [TrainType.RAJDHANI, TrainType.SHATABDI, TrainType.VANDE_BHARAT]:
                # Bonus for keeping high-priority trains on time
                if train.delay < 5.0:  # Less than 5 minutes delay
                    bonus += 1.0
                else:
                    bonus -= train.delay / 10.0  # Penalty for delays
        
        return bonus
    
    def _check_termination(self) -> bool:
        """Check if episode should terminate"""
        # Terminate if all trains completed or major safety violation
        all_completed = all(train.current_position >= 60 
                           for train in self.network.trains.values())
        
        major_safety_violation = self._count_safety_violations() > 2
        
        return all_completed or major_safety_violation
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional info dictionary"""
        return {
            'metrics': self.metrics.copy(),
            'current_time': self.current_time,
            'conflicts': len(self.network.get_conflicts()),
            'network_state': self.network.get_network_state()
        }
    
    def render(self, mode='human'):
        """Render the environment (placeholder for visualization)"""
        if mode == 'human':
            print(f"Time: {self.current_time:.1f}s, "
                  f"Delay: {self.metrics['total_delay']:.1f}min, "
                  f"Throughput: {self.metrics['throughput']:.2f} trains/h")
    
    def get_simulation_summary(self) -> Dict[str, Any]:
        """Get comprehensive simulation summary"""
        return {
            'final_metrics': self.metrics,
            'simulation_time': self.current_time,
            'episode_steps': self.episode_step,
            'train_states': {
                train_id: {
                    'position': train.current_position,
                    'speed': train.speed,
                    'delay': train.delay,
                    'priority': train.get_priority_score()
                }
                for train_id, train in self.network.trains.items()
            }
        }


def create_railway_environment(config: Dict[str, Any]) -> RailwayEnvironment:
    """
    Factory function to create configured railway environment
    """
    env = RailwayEnvironment(config)
    return env


if __name__ == "__main__":
    # Test the simulation environment
    from models.data_loader import DataLoader
    
    print("Testing Railway Simulation Environment")
    print("=" * 40)
    
    # Load sample network
    loader = DataLoader()
    network = loader.load_complete_network()
    
    # Create environment
    config = {
        'simulation': {
            'time_step': 1.0,
            'max_simulation_time': 600.0,  # 10 minutes for testing
        }
    }
    
    env = create_railway_environment(config)
    env.load_network(network)
    
    # Test episode
    obs, info = env.reset()
    print(f"✓ Environment reset, observation shape: {obs.shape}")
    
    # Run a few steps
    for step in range(10):
        action = env.action_space.sample()  # Random action
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % 5 == 0:
            print(f"Step {step}: reward={reward:.2f}, "
                  f"delay={info['metrics']['total_delay']:.1f}min")
        
        if terminated or truncated:
            break
    
    print("✓ Simulation environment test completed")
    summary = env.get_simulation_summary()
    print(f"Final summary: {summary['final_metrics']}")