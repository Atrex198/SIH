"""
Configuration management for the AI Train Traffic Control System
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any

def load_config(config_path: str = "configs/default.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file"""
    config_file = Path(__file__).parent.parent / config_path
    
    if config_file.exists():
        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)
    else:
        # Default configuration
        config = {
            "railway": {
                "section_length": 100,  # km
                "num_stations": 5,
                "track_segments": 20,
                "max_trains": 10
            },
            "simulation": {
                "time_step": 1,  # seconds
                "simulation_length": 3600,  # 1 hour
                "headway_min": 120,  # 2 minutes minimum separation
            },
            "ai": {
                "gnn_hidden_dim": 64,
                "gnn_num_layers": 3,
                "rl_algorithm": "PPO",
                "learning_rate": 0.0003,
                "batch_size": 32
            },
            "optimization": {
                "max_solve_time": 30,  # seconds
                "solver": "ortools"
            }
        }
    
    return config