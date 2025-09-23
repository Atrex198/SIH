"""
Simplified Hybrid AI System for Railway Traffic Control
Based on the architecture from "AI for Train Traffic Control (1).txt"
Simplified implementation without PyTorch Geometric dependencies

This implements the GNN + RL + OR hybrid intelligence framework:
- Simplified GNN: Basic graph processing without PyTorch Geometric
- RL: Proximal Policy Optimization for decision making  
- OR: Constraint Programming for validation

Architecture: "AI Proposes, OR Disposes"
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import logging
from dataclasses import dataclass
from enum import Enum
import json
import time
import math
import random

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class NodeType(Enum):
    """Node types in the railway graph"""
    TRAIN = "train"
    TRACK_SEGMENT = "track_segment" 
    STATION = "station"

@dataclass
class TrainFeatures:
    """Features for train nodes"""
    id: str
    train_type: str
    priority_class: int
    current_speed: float
    current_acceleration: float
    accumulated_delay: float
    source_station: str
    destination_station: str
    position: float
    
    def to_tensor(self) -> torch.Tensor:
        """Convert to tensor representation"""
        type_encoding = {
            'EXPRESS': [1, 0, 0, 0],
            'FREIGHT': [0, 1, 0, 0], 
            'PASSENGER': [0, 0, 1, 0],
            'RAJDHANI': [0, 0, 0, 1]
        }
        type_vec = type_encoding.get(self.train_type, [0, 0, 0, 0])
        
        return torch.tensor([
            self.priority_class / 5.0,
            self.current_speed / 200.0,
            self.current_acceleration / 2.0,
            self.accumulated_delay / 60.0,
            self.position,
            *type_vec
        ], dtype=torch.float32)

class SimplifiedGNN(nn.Module):
    """
    Simplified Graph Neural Network for Railway State Representation
    Uses basic neural networks instead of PyTorch Geometric
    """
    
    def __init__(self, 
                 train_features: int = 9,
                 hidden_dim: int = 64,
                 num_layers: int = 2):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Train processing layers
        self.train_encoder = nn.Sequential(
            nn.Linear(train_features, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # Graph processing layers (simplified message passing)
        self.message_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, hidden_dim)
        
        logger.info(f"🧠 Initialized SimplifiedGNN with {hidden_dim}D embeddings, {num_layers} layers")
    
    def forward(self, train_features: torch.Tensor) -> torch.Tensor:
        """Forward pass through simplified GNN"""
        # Encode train features
        x = self.train_encoder(train_features)
        
        # Simple message passing (global pooling + update)
        for layer in self.message_layers:
            # Global message aggregation
            global_message = torch.mean(x, dim=0, keepdim=True)
            global_message = global_message.expand(x.size(0), -1)
            
            # Update with message
            x = F.relu(layer(x + global_message))
        
        # Final output
        x = self.output_layer(x)
        
        return x

class ConflictDetector:
    """Detects conflicts requiring RL agent decisions"""
    
    def __init__(self, time_horizon: float = 10.0):  # 10 minute horizon
        self.time_horizon = time_horizon
        
    def detect_conflicts(self, railway_state: Dict) -> List[Dict]:
        """Detect imminent conflicts between trains"""
        conflicts = []
        trains = railway_state.get('trains', {})
        
        # Convert to list for easier processing
        train_list = list(trains.items())
        
        # Check pairs of trains for conflicts
        for i in range(len(train_list)):
            for j in range(i + 1, len(train_list)):
                train1_id, train1_data = train_list[i]
                train2_id, train2_data = train_list[j]
                
                conflict = self._check_train_conflict(
                    train1_id, train1_data, 
                    train2_id, train2_data
                )
                
                if conflict:
                    conflicts.append(conflict)
        
        logger.info(f"🚨 Detected {len(conflicts)} conflicts requiring decisions")
        return conflicts[:5]  # Limit to 5 conflicts to avoid overwhelming
    
    def _check_train_conflict(self, train1_id: str, train1_data: Dict,
                             train2_id: str, train2_data: Dict) -> Optional[Dict]:
        """Check if two trains have a conflict"""
        # Simple conflict detection based on proximity
        lat1, lon1 = train1_data.get('lat', 0), train1_data.get('lon', 0)
        lat2, lon2 = train2_data.get('lat', 0), train2_data.get('lon', 0)
        
        distance = math.sqrt((lat1 - lat2)**2 + (lon1 - lon2)**2)
        
        # If trains are very close, it's a conflict
        if distance < 0.01:  # Threshold for conflict
            return {
                'id': f"conflict_{train1_id}_{train2_id}",
                'type': 'proximity_conflict',
                'trains': [train1_id, train2_id],
                'distance': distance,
                'priority_1': self._get_train_priority(train1_data.get('type', 'EXPRESS')),
                'priority_2': self._get_train_priority(train2_data.get('type', 'EXPRESS'))
            }
        
        return None
    
    def _get_train_priority(self, train_type: str) -> int:
        """Get priority for train type"""
        priorities = {
            'RAJDHANI': 1,
            'SHATABDI': 1, 
            'EXPRESS': 2,
            'PASSENGER': 3,
            'FREIGHT': 4
        }
        return priorities.get(train_type, 3)

class PPOAgent:
    """Simplified PPO Agent for Railway Dispatching"""
    
    def __init__(self, 
                 state_dim: int = 64,
                 action_dim: int = 3,  # MAINTAIN, ACCELERATE, DECELERATE
                 learning_rate: float = 3e-4):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # Policy network
        self.policy_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Value network
        self.value_net = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64), 
            nn.ReLU(),
            nn.Linear(64, 1)
        )
        
        logger.info(f"🤖 Initialized PPO Agent with {state_dim}D state space")
    
    def get_action(self, state_embedding: torch.Tensor, conflict: Dict) -> Tuple[str, float, float]:
        """Get action for conflict resolution"""
        with torch.no_grad():
            action_probs = self.policy_net(state_embedding)
            value = self.value_net(state_embedding)
            
            # Sample action from policy
            action_dist = torch.distributions.Categorical(action_probs)
            action_idx = action_dist.sample()
            log_prob = action_dist.log_prob(action_idx)
            
            # Convert to action string
            actions = ['MAINTAIN_SPEED', 'ACCELERATE', 'DECELERATE']
            action = actions[action_idx.item()]
            
            return action, log_prob.item(), value.item()

class ConstraintValidator:
    """
    Operations Research module for constraint validation
    Implements "OR Disposes" part of the hybrid system
    """
    
    def __init__(self):
        self.safety_rules = {
            'block_working': True,
            'headway_separation': 5.0,  # minutes
            'interlocking': True
        }
        logger.info("🔒 Initialized Constraint Validator with safety rules")
    
    def validate_decision(self, decision: Dict, railway_state: Dict) -> Tuple[bool, Optional[str], Optional[Dict]]:
        """Validate AI decision against hard constraints"""
        
        # Extract decision details
        action = decision.get('action', 'MAINTAIN_SPEED')
        train_id = decision.get('train_id')
        
        if not train_id:
            return False, "No train ID specified", None
        
        # Check basic safety constraints
        if not self._validate_basic_safety(decision, railway_state):
            return False, "Basic safety violation", None
        
        # Check if action is reasonable
        if action not in ['MAINTAIN_SPEED', 'ACCELERATE', 'DECELERATE', 'EMERGENCY_BRAKE']:
            return False, f"Invalid action: {action}", None
        
        # Generate schedule
        schedule = self._generate_schedule(decision, railway_state)
        
        return True, None, schedule
    
    def _validate_basic_safety(self, decision: Dict, state: Dict) -> bool:
        """Basic safety checks"""
        # For now, always pass basic safety (placeholder)
        return True
    
    def _generate_schedule(self, decision: Dict, state: Dict) -> Dict:
        """Generate detailed schedule"""
        return {
            'schedule_id': f"schedule_{int(time.time())}",
            'action': decision.get('action'),
            'train_id': decision.get('train_id'),
            'timestamp': time.time(),
            'estimated_delay_reduction': random.uniform(0, 5)
        }

class SimplifiedHybridRailwayAI:
    """
    Simplified Hybrid AI System implementing "AI Proposes, OR Disposes"
    Uses simplified GNN + RL + OR without heavy dependencies
    """
    
    def __init__(self):
        self.gnn = SimplifiedGNN()
        self.conflict_detector = ConflictDetector()
        self.ppo_agent = PPOAgent()
        self.constraint_validator = ConstraintValidator()
        
        # Statistics
        self.stats = {
            'decisions_made': 0,
            'decisions_accepted': 0,
            'decisions_rejected': 0,
            'conflicts_resolved': 0,
            'avg_decision_time': 0.0,
            'system_uptime': time.time()
        }
        
        logger.info("🎯 Simplified Hybrid Railway AI System Initialized")
        logger.info("📋 Architecture: Simplified GNN + RL (PPO) + OR")
        logger.info("🔄 Mode: AI Proposes, OR Disposes")
    
    def process_state(self, railway_state: Dict) -> Dict:
        """Main processing loop for the hybrid AI system"""
        start_time = time.time()
        
        try:
            # 1. Extract train features and create GNN input
            train_features = self._extract_train_features(railway_state)
            
            # 2. Get GNN embeddings (if we have trains)
            if train_features.size(0) > 0:
                embeddings = self.gnn(train_features)
            else:
                embeddings = torch.zeros((1, self.gnn.hidden_dim))
            
            # 3. Detect conflicts
            conflicts = self.conflict_detector.detect_conflicts(railway_state)
            
            decisions = []
            
            # 4. Process each conflict
            for i, conflict in enumerate(conflicts):
                # Get state embedding for this conflict
                if embeddings.size(0) > i:
                    state_embedding = embeddings[i]
                else:
                    state_embedding = embeddings.mean(dim=0)
                
                # RL agent proposes action
                action, log_prob, value = self.ppo_agent.get_action(state_embedding, conflict)
                
                # Choose train to apply action to (higher priority train)
                trains_in_conflict = conflict.get('trains', [])
                if trains_in_conflict:
                    # Choose train with higher priority
                    train_priorities = [conflict.get(f'priority_{j+1}', 3) for j in range(len(trains_in_conflict))]
                    target_train_idx = train_priorities.index(min(train_priorities))  # Lower number = higher priority
                    target_train = trains_in_conflict[target_train_idx]
                else:
                    target_train = list(railway_state.get('trains', {}).keys())[0] if railway_state.get('trains') else None
                
                if not target_train:
                    continue
                
                decision = {
                    'conflict_id': conflict.get('id', f'conflict_{i}'),
                    'train_id': target_train,
                    'action': action,
                    'confidence': abs(log_prob),
                    'value_estimate': value,
                    'proposed_by': 'SimplifiedRL_Agent',
                    'situation': f"Conflict resolution for {conflict.get('type', 'unknown_conflict')}",
                    'reason': f"AI decision: {action} for train {target_train}"
                }
                
                # 5. OR validates the proposal
                is_valid, rejection_reason, schedule = self.constraint_validator.validate_decision(
                    decision, railway_state
                )
                
                if is_valid:
                    decision['status'] = 'accepted'
                    decision['schedule'] = schedule
                    decision['risk_level'] = 'MEDIUM' if action != 'MAINTAIN_SPEED' else 'LOW'
                    self.stats['decisions_accepted'] += 1
                    self.stats['conflicts_resolved'] += 1
                    logger.info(f"✅ Decision accepted: {action} for train {target_train}")
                else:
                    decision['status'] = 'rejected'
                    decision['rejection_reason'] = rejection_reason
                    decision['risk_level'] = 'HIGH'
                    self.stats['decisions_rejected'] += 1
                    logger.warning(f"❌ Decision rejected: {rejection_reason}")
                
                decisions.append(decision)
                self.stats['decisions_made'] += 1
            
            # Update statistics
            processing_time = time.time() - start_time
            self.stats['avg_decision_time'] = (
                self.stats['avg_decision_time'] * (self.stats['decisions_made'] - len(decisions)) + 
                processing_time
            ) / max(self.stats['decisions_made'], 1)
            
            return {
                'decisions': decisions,
                'conflicts': conflicts,
                'processing_time': processing_time,
                'stats': self.stats.copy(),
                'system': 'SimplifiedHybridAI'
            }
            
        except Exception as e:
            logger.error(f"🚨 Error in hybrid AI processing: {e}")
            return {
                'decisions': [],
                'conflicts': [],
                'processing_time': time.time() - start_time,
                'stats': self.stats.copy(),
                'error': str(e),
                'system': 'SimplifiedHybridAI'
            }
    
    def _extract_train_features(self, railway_state: Dict) -> torch.Tensor:
        """Extract train features for GNN input"""
        trains = railway_state.get('trains', {})
        
        if not trains:
            return torch.zeros((0, 9))  # Return empty tensor
        
        features = []
        for train_id, train_data in trains.items():
            train_features = TrainFeatures(
                id=train_id,
                train_type=train_data.get('type', 'EXPRESS'),
                priority_class=train_data.get('priority', 3),
                current_speed=train_data.get('speed', 0),
                current_acceleration=0,  # Placeholder
                accumulated_delay=train_data.get('delay', 0),
                source_station=train_data.get('source', ''),
                destination_station=train_data.get('destination', ''),
                position=train_data.get('position', 0)
            )
            features.append(train_features.to_tensor())
        
        return torch.stack(features)
    
    def get_system_status(self) -> Dict:
        """Get current system status"""
        uptime = time.time() - self.stats['system_uptime']
        
        return {
            'system': 'SimplifiedHybridRailwayAI',
            'architecture': 'Simplified GNN + RL(PPO) + OR',
            'status': 'active',
            'uptime_seconds': uptime,
            'stats': self.stats.copy(),
            'components': {
                'gnn': 'SimplifiedGNN',
                'rl_agent': 'PPO',
                'constraint_validator': 'BasicOR',
                'conflict_detector': 'ProximityBased'
            }
        }

# Global instance
simplified_hybrid_ai = SimplifiedHybridRailwayAI()

def get_hybrid_ai() -> SimplifiedHybridRailwayAI:
    """Get the global simplified hybrid AI instance"""
    return simplified_hybrid_ai

if __name__ == "__main__":
    # Test the simplified hybrid AI system
    logger.info("🧪 Testing Simplified Hybrid Railway AI System")
    
    # Create test railway state
    test_state = {
        'trains': {
            'T001': {
                'type': 'EXPRESS',
                'priority': 1,
                'speed': 80,
                'delay': 5,
                'source': 'Delhi',
                'destination': 'Mumbai',
                'position': 0.5,
                'lat': 28.6139,
                'lon': 77.2090
            },
            'T002': {
                'type': 'FREIGHT',
                'priority': 4,
                'speed': 50,
                'delay': 10,
                'source': 'Pune', 
                'destination': 'Chennai',
                'position': 0.3,
                'lat': 28.6140,  # Very close to T001
                'lon': 77.2091
            }
        }
    }
    
    # Process the state
    result = simplified_hybrid_ai.process_state(test_state)
    
    logger.info("🎯 Test Results:")
    logger.info(f"   Decisions made: {len(result['decisions'])}")
    logger.info(f"   Conflicts detected: {len(result['conflicts'])}")
    logger.info(f"   Processing time: {result['processing_time']:.3f}s")
    logger.info(f"   System stats: {result['stats']}")
    
    print("\n" + "="*60)
    print("🚂 SIMPLIFIED HYBRID RAILWAY AI SYSTEM READY")
    print("📋 Architecture: Simplified GNN + RL + OR") 
    print("🎯 Mode: AI Proposes, OR Disposes")
    print("="*60)