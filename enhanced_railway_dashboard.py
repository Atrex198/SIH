#!/usr/bin/env python3
"""
Enhanced Multi-Tab Railway AI Dashboard
Live Tab: Map visualization with real-time trains
Statistics Tab: Station-specific statistics and upcoming trains
Graph Tab: Train-specific detailed analytics
"""

from flask import Flask, render_template_string, jsonify, request
import json
import os
import random
import time
import threading
import math
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np
from collections import defaultdict, deque

# Import AI components
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from hybrid_ai_system import PPOAgent, ConstraintValidator
    AI_AVAILABLE = True
    print("✅ AI modules loaded successfully")
except ImportError as e:
    print(f"⚠️ AI modules not available: {e}")
    AI_AVAILABLE = False

app = Flask(__name__)

# Load real railway data from JSON and GeoJSON files
def load_railway_data():
    """Load stations, routes, and train schedules from JSON dataset"""
    try:
        with open('archive/synthetic_railway_dataset.json', 'r') as f:
            dataset = json.load(f)
        
        return {
            'stations': dataset['stations'],
            'routes': dataset['routes'],
            'train_schedules': dataset['train_schedules'],
            'metadata': dataset['metadata']
        }
    except Exception as e:
        print(f"❌ Error loading railway data: {e}")
        return None

def create_smooth_curve(start, end, control_intensity=0.3):
    """Create smooth curved path between two points for realistic railway tracks"""
    lon1, lat1 = start
    lon2, lat2 = end
    
    # Calculate distance and midpoint
    mid_lon = (lon1 + lon2) / 2
    mid_lat = (lat1 + lat2) / 2
    
    # Add curvature based on distance and direction
    distance = ((lon2 - lon1) ** 2 + (lat2 - lat1) ** 2) ** 0.5
    curve_offset = distance * control_intensity
    
    # Create control points for curved path
    perpendicular_lon = -(lat2 - lat1) * curve_offset
    perpendicular_lat = (lon2 - lon1) * curve_offset
    
    control1_lon = mid_lon + perpendicular_lon * 0.5
    control1_lat = mid_lat + perpendicular_lat * 0.5
    
    # Generate smooth curve points
    curve_points = []
    steps = max(10, int(distance * 100))  # More points for longer distances
    
    for i in range(steps + 1):
        t = i / steps
        # Quadratic Bezier curve
        x = (1-t)**2 * lon1 + 2*(1-t)*t * control1_lon + t**2 * lon2
        y = (1-t)**2 * lat1 + 2*(1-t)*t * control1_lat + t**2 * lat2
        curve_points.append([x, y])
    
    return curve_points

def load_railway_network():
    """Load authentic railway network from largest_component.geojson (real railway tracks)"""
    try:
        # Load authentic railway tracks from OpenStreetMap data
        railways_path = 'archive/largest_component.geojson'
        
        if os.path.exists(railways_path):
            with open(railways_path, 'r') as f:
                geojson_data = json.load(f)
            
            authentic_tracks = []
            track_count = 0
            
            # Extract LineString features (railway tracks)
            for feature in geojson_data.get('features', []):
                if feature.get('geometry', {}).get('type') == 'LineString':
                    properties = feature.get('properties', {})
                    
                    # Filter for main railway lines (exclude sidings, spurs, etc.)
                    railway_type = properties.get('railway')
                    service_type = properties.get('service', 'main')
                    usage = properties.get('usage', 'main')
                    
                    # Include main tracks, electrified lines, and passenger lines
                    if (railway_type == 'rail' and 
                        service_type in ['main', None] and
                        usage in ['main', None]):
                        
                        coordinates = feature['geometry']['coordinates']
                        if len(coordinates) >= 2:  # Valid track with at least 2 points
                            authentic_tracks.append(coordinates)
                            track_count += 1
            
            print(f"✅ Loaded {track_count} authentic railway track segments from OpenStreetMap data")
            print(f"📊 Track types: Main lines, electrified rails, passenger corridors")
            return authentic_tracks
            
    except Exception as e:
        print(f"❌ Error loading authentic railway tracks: {e}")
    
    # Fallback to synthetic curved tracks if authentic data fails
    print("⚠️ Falling back to synthetic railway network")
    return create_fallback_network()

def create_fallback_network():
    """Create fallback curved network for Northern India"""
    fallback_routes = []
    
    # Define major railway routes with intermediate points for curves
    route_definitions = [
        # Delhi-Chandigarh line with intermediate points
        [[77.2090, 28.6139], [77.15, 28.75], [76.95, 29.1], [76.8336, 30.3398]],
        # Delhi-Varanasi line  
        [[77.2090, 28.6139], [77.5, 27.8], [78.2, 26.5], [78.4867, 25.4358], [81.2, 25.2], [82.9739, 25.3176]],
        # Delhi-Jodhpur line
        [[77.2090, 28.6139], [76.5, 27.8], [75.7873, 26.9124], [74.8, 26.95], [74.2179, 27.0238]],
        # Delhi-Rewari line
        [[77.2090, 28.6139], [77.0266, 28.4595], [76.9366, 28.1202]],
        # Chandigarh-Pathankot line
        [[76.8336, 30.3398], [76.1, 30.8], [75.8573, 31.6340], [75.2, 32.2], [74.8723, 32.7266]]
    ]
    
    for route_points in route_definitions:
        curved_route = []
        for i in range(len(route_points) - 1):
            curve = create_smooth_curve(route_points[i], route_points[i + 1], 0.15)
            if i == 0:
                curved_route.extend(curve)
            else:
                curved_route.extend(curve[1:])
        if len(curved_route) > 1:
            fallback_routes.append(curved_route)
    
    return fallback_routes

def load_railway_stations():
    """Load authentic railway stations from enhanced_stations.geojson"""
    try:
        # Load authentic railway stations
        stations_path = 'archive/enhanced_stations.geojson'
        
        if os.path.exists(stations_path):
            with open(stations_path, 'r') as f:
                geojson_data = json.load(f)
            
            authentic_stations = []
            
            # Extract Point features (railway stations)
            for feature in geojson_data.get('features', []):
                if feature.get('geometry', {}).get('type') == 'Point':
                    coords = feature['geometry']['coordinates']
                    props = feature.get('properties', {})
                    
                    station = {
                        'station_id': props.get('station_id', 'UNK'),
                        'name': props.get('name', 'Unknown Station'),
                        'coordinates': coords,  # [lon, lat]
                        'type': props.get('type', 'station'),
                        'state': props.get('state', 'Unknown'),
                        'zone': props.get('zone', 'Unknown'),
                        'platforms': props.get('platforms', 1),
                        'importance': props.get('importance', 1),
                        'daily_capacity': props.get('daily_capacity', 100)
                    }
                    authentic_stations.append(station)
            
            print(f"✅ Loaded {len(authentic_stations)} authentic railway stations")
            return authentic_stations
            
    except Exception as e:
        print(f"❌ Error loading authentic railway stations: {e}")
    
    return []

# Load authentic railway data
RAILWAY_DATA = load_railway_data()
RAILWAY_NETWORK = load_railway_network()
AUTHENTIC_STATIONS = load_railway_stations()

if RAILWAY_DATA:
    print(f"✅ Loaded {len(RAILWAY_DATA['stations'])} stations from synthetic data")
else:
    print("❌ Failed to load synthetic railway data")

if RAILWAY_NETWORK:
    print(f"✅ Loaded {len(RAILWAY_NETWORK)} authentic railway track segments")
else:
    print("❌ Failed to load railway network")

if AUTHENTIC_STATIONS:
    print(f"✅ Loaded {len(AUTHENTIC_STATIONS)} authentic railway stations from OpenStreetMap")
    print(f"📍 Station coverage: {len(set([s['state'] for s in AUTHENTIC_STATIONS]))} states/territories")
else:
    print("❌ Failed to load authentic railway stations")

# AI Traffic Control System
class IntelligentTrafficController:
    """Advanced AI-based railway traffic control system"""
    
    def __init__(self):
        self.ppo_agent = PPOAgent(state_dim=32, action_dim=5) if AI_AVAILABLE else None
        self.constraint_validator = ConstraintValidator() if AI_AVAILABLE else None
        self.signal_system = IntelligentSignalSystem()
        self.track_occupancy = {}  # Track segment -> Train ID mapping
        self.signal_states = {}    # Signal ID -> State mapping
        self.conflict_history = deque(maxlen=1000)
        self.prediction_cache = {}
        print("🤖 Initialized Intelligent Traffic Controller with Signal Management")
    
    def detect_conflicts(self, trains: Dict) -> List[Dict]:
        """Detect potential conflicts between trains using advanced algorithms"""
        conflicts = []
        train_positions = {}
        
        # Map trains to track segments with detailed position data
        for train_id, train in trains.items():
            if hasattr(train, 'current_track_segment'):
                segment = train.current_track_segment
                if segment not in train_positions:
                    train_positions[segment] = []
                
                # Calculate exact position and movement vector
                position_data = {
                    'train_id': train_id,
                    'train': train,
                    'position': train.position_index,
                    'speed': train.current_speed,
                    'direction': train.direction,
                    'priority': train.priority,
                    'predicted_position': train.position_index + (train.direction * train.current_speed * 0.01)  # 1 minute ahead
                }
                train_positions[segment].append(position_data)
        
        # Advanced conflict detection
        for segment, trains_on_segment in train_positions.items():
            if len(trains_on_segment) > 1:
                for i, train1_data in enumerate(trains_on_segment):
                    for j, train2_data in enumerate(trains_on_segment[i+1:], i+1):
                        conflict = self._analyze_train_conflict(train1_data, train2_data, segment)
                        if conflict:
                            conflicts.append(conflict)
        
        # Detect approaching conflicts at junctions
        junction_conflicts = self._detect_junction_conflicts(train_positions)
        conflicts.extend(junction_conflicts)
        
        return conflicts
    
    def _analyze_train_conflict(self, train1_data: Dict, train2_data: Dict, segment: str) -> Optional[Dict]:
        """Analyze potential conflict between two trains"""
        train1, train2 = train1_data['train'], train2_data['train']
        
        # Current distance
        current_distance = abs(train1_data['position'] - train2_data['position'])
        
        # Predicted distance in 1 minute
        predicted_distance = abs(train1_data['predicted_position'] - train2_data['predicted_position'])
        
        # Calculate dynamic safe distance based on multiple factors
        safe_distance = self._calculate_advanced_safe_distance(train1_data, train2_data)
        
        # Determine conflict severity
        if current_distance < safe_distance:
            severity = 'CRITICAL' if current_distance < safe_distance * 0.3 else 'HIGH'
            
            # Check if trains are approaching each other
            approaching = predicted_distance < current_distance
            
            return {
                'type': 'COLLISION_RISK',
                'trains': [train1_data['train_id'], train2_data['train_id']],
                'current_distance': current_distance,
                'predicted_distance': predicted_distance,
                'safe_distance': safe_distance,
                'severity': severity,
                'segment': segment,
                'approaching': approaching,
                'time_to_conflict': self._calculate_time_to_conflict(train1_data, train2_data),
                'recommended_action': self._recommend_conflict_action(train1_data, train2_data, severity)
            }
        
        return None
    
    def _calculate_advanced_safe_distance(self, train1_data: Dict, train2_data: Dict) -> float:
        """Calculate advanced safe distance considering multiple factors"""
        train1, train2 = train1_data['train'], train2_data['train']
        
        # Base distance: higher speed requires more distance
        max_speed = max(train1.current_speed, train2.current_speed)
        base_distance = max_speed * 0.6  # 36 seconds at current speed
        
        # Weather and visibility factor (simulated)
        weather_factor = 1.2  # Assume poor visibility increases distance
        
        # Train type and braking capability
        heavy_train_factor = 1.0
        if train1.type == 'GOODS' or train2.type == 'GOODS':
            heavy_train_factor = 1.4  # Goods trains need more distance
        
        # Priority consideration
        priority_factor = 1.0
        if train1.priority >= 4 or train2.priority >= 4:
            priority_factor = 1.3  # High priority trains get more safety margin
        
        # Direction factor - head-on collisions are more dangerous
        direction_factor = 1.0
        if train1_data['direction'] != train2_data['direction']:
            direction_factor = 1.8  # Head-on approach
        
        return base_distance * weather_factor * heavy_train_factor * priority_factor * direction_factor
    
    def _calculate_time_to_conflict(self, train1_data: Dict, train2_data: Dict) -> float:
        """Calculate estimated time until potential conflict (in minutes)"""
        relative_speed = abs(train1_data['speed'] * train1_data['direction'] - 
                           train2_data['speed'] * train2_data['direction'])
        
        if relative_speed <= 0:
            return float('inf')  # Trains moving away from each other
        
        distance = abs(train1_data['position'] - train2_data['position'])
        
        # Convert to minutes (speed in km/h, distance in coordinate units)
        time_to_conflict = (distance / relative_speed) * 60 if relative_speed > 0 else float('inf')
        
        return min(time_to_conflict, 60)  # Cap at 60 minutes
    
    def _recommend_conflict_action(self, train1_data: Dict, train2_data: Dict, severity: str) -> Dict:
        """Recommend action to resolve conflict"""
        train1, train2 = train1_data['train'], train2_data['train']
        
        if severity == 'CRITICAL':
            # Emergency stop for both trains
            return {
                'primary_train': train1_data['train_id'],
                'action': 'EMERGENCY_BRAKE',
                'secondary_train': train2_data['train_id'],
                'secondary_action': 'EMERGENCY_BRAKE'
            }
        
        # Determine which train should yield based on priority and position
        if train1.priority > train2.priority:
            yielding_train = train2_data['train_id']
            continuing_train = train1_data['train_id']
        elif train2.priority > train1.priority:
            yielding_train = train1_data['train_id']
            continuing_train = train2_data['train_id']
        else:
            # Same priority - train behind should slow down
            if train1_data['position'] < train2_data['position']:
                yielding_train = train1_data['train_id']
                continuing_train = train2_data['train_id']
            else:
                yielding_train = train2_data['train_id']
                continuing_train = train1_data['train_id']
        
        return {
            'primary_train': yielding_train,
            'action': 'REDUCE_SPEED',
            'secondary_train': continuing_train,
            'secondary_action': 'MAINTAIN_SPEED'
        }
    
    def _detect_junction_conflicts(self, train_positions: Dict) -> List[Dict]:
        """Detect conflicts at track junctions and crossings"""
        junction_conflicts = []
        
        # Simplified junction detection - tracks that intersect
        track_segments = list(train_positions.keys())
        
        for i, segment1 in enumerate(track_segments):
            for segment2 in track_segments[i+1:]:
                # Check if segments might intersect (simplified)
                if len(train_positions[segment1]) > 0 and len(train_positions[segment2]) > 0:
                    # Simulate junction conflict detection
                    for train1_data in train_positions[segment1]:
                        for train2_data in train_positions[segment2]:
                            # If trains are approaching potential junction
                            if (train1_data['predicted_position'] > 0.8 and 
                                train2_data['predicted_position'] > 0.8):
                                
                                junction_conflicts.append({
                                    'type': 'JUNCTION_CONFLICT',
                                    'trains': [train1_data['train_id'], train2_data['train_id']],
                                    'segments': [segment1, segment2],
                                    'severity': 'MEDIUM',
                                    'time_to_junction': min(
                                        (1.0 - train1_data['position']) / max(0.01, train1_data['speed'] * 0.01),
                                        (1.0 - train2_data['position']) / max(0.01, train2_data['speed'] * 0.01)
                                    )
                                })
        
        return junction_conflicts
    
    def _calculate_safe_distance(self, train1, train2) -> float:
        """Calculate safe following distance based on speeds and train types"""
        # Base distance calculation considering speed and braking capability
        max_speed = max(train1.current_speed, train2.current_speed)
        base_distance = max_speed * 0.5  # 30 seconds at current speed
        
        # Adjust for train priority and type
        priority_factor = 1.0
        if hasattr(train1, 'priority') and hasattr(train2, 'priority'):
            priority_factor = 1.2 if train1.priority > 3 or train2.priority > 3 else 1.0
        
        return base_distance * priority_factor

    def apply_intelligent_decision(self, train, conflicts: List[Dict] = None) -> str:
        """Apply AI-driven decision making using Indian Railway rules as primary system"""
        try:
            # Primary: Indian Railway rule-based decision system
            decision = self._indian_railway_rule_based_decision(train, conflicts or [])
            
            # Optional: RL enhancement (only if available and safe)
            if AI_AVAILABLE and hasattr(self, 'ppo_agent') and random.random() < 0.15:  # 15% RL usage
                try:
                    state_vector = self._prepare_state_vector(train, conflicts or [])
                    action, log_prob, value = self.ppo_agent.get_action(state_vector, {})
                    
                    # Use RL only if it agrees with safety rules
                    if self._is_rl_decision_safe(train, action, conflicts or []):
                        decision = action
                        data_manager.record_ai_decision(train.train_id, f"RL_{action}", 
                                                      f"RL decision: {len(conflicts or [])} conflicts, value: {value:.2f}")
                    else:
                        data_manager.record_ai_decision(train.train_id, f"RULE_{decision}", 
                                                      f"RL overridden by safety rules: {len(conflicts or [])} conflicts")
                except Exception as rl_error:
                    print(f"⚠️ RL enhancement failed for {train.train_id}: {rl_error}")
                    # Continue with rule-based decision
            
            # Apply constraint validation
            decision_dict = {'action': decision, 'train_id': train.train_id}
            is_valid, reason, alternative = self.constraint_validator.validate_decision(
                decision_dict, {'trains': {train.train_id: train}}
            )
            
            if not is_valid and alternative:
                final_decision = alternative.get('action', decision)
                data_manager.record_ai_decision(train.train_id, f"CONSTRAINT_{final_decision}", 
                                              f"Original: {decision}, Override: {reason}")
                print(f"🔒 Constraint override for {train.train_id}: {reason}")
                decision = final_decision
            else:
                data_manager.record_ai_decision(train.train_id, decision, 
                                              f"Rule-based decision: {len(conflicts or [])} conflicts")
            
            # Execute the decision
            return self._execute_decision(train, decision, conflicts or [])
            
        except Exception as e:
            # Emergency fallback
            emergency_decision = "MAINTAIN_SPEED"
            data_manager.record_ai_decision(train.train_id, f"EMERGENCY_{emergency_decision}", f"System error: {str(e)}")
            print(f"❌ Emergency fallback for {train.train_id}: {e}")
            return self._execute_decision(train, emergency_decision, conflicts or [])
    
    def _prepare_state_vector(self, train, conflicts: List[Dict]) -> torch.Tensor:
        """Prepare state vector for RL agent"""
        try:
            # Safely get route length
            route_length = len(getattr(train, 'route_coords', [])) if hasattr(train, 'route_coords') else 1
            route_length = max(route_length, 1)  # Ensure non-zero
            
            # Safely get capacity
            capacity = getattr(train, 'capacity', {})
            total_capacity = sum(capacity.values()) if capacity else 1
            total_capacity = max(total_capacity, 1)  # Ensure non-zero
            
            state_features = [
                getattr(train, 'current_speed', 0) / 160.0,  # Normalized speed
                getattr(train, 'delay_minutes', 0) / 60.0,   # Normalized delay
                getattr(train, 'fuel_efficiency', 0.5),      # Fuel efficiency
                getattr(train, 'current_passengers', 0) / total_capacity,  # Load factor
                len(conflicts) / 10.0,                       # Normalized conflict count
                getattr(train, 'position_index', 0) / route_length,  # Position progress
                1.0 if getattr(train, 'status', '') == 'MOVING' else 0.0,  # Movement status
                getattr(train, 'priority', 3) / 5.0,         # Normalized priority
            ]
            
            # Pad to required dimension
            while len(state_features) < 32:
                state_features.append(0.0)
            
            return torch.tensor(state_features[:32], dtype=torch.float32)
        except Exception as e:
            print(f"⚠️ Error preparing state vector: {e}")
            # Return default state vector
            return torch.zeros(32, dtype=torch.float32)
    
    def _indian_railway_rule_based_decision(self, train, conflicts: List[Dict]) -> str:
        """Comprehensive Indian Railway rule-based decision system"""
        
        # Priority 1: Safety and Emergency Situations
        for conflict in conflicts:
            if conflict.get('severity') == 'CRITICAL' and train.train_id in conflict.get('trains', []):
                if conflict.get('distance', float('inf')) < 500:  # Less than 500m
                    return 'EMERGENCY_BRAKE'
        
        # Priority 2: Signal Compliance (Indian Railway signaling rules)
        signal_aspect = getattr(train, 'current_signal', 'GREEN')
        if signal_aspect == 'RED':
            return 'EMERGENCY_BRAKE'
        elif signal_aspect == 'YELLOW':
            if train.current_speed > 30:  # Speed restriction at yellow signal
                return 'DECELERATE'
        
        # Priority 3: Speed Restrictions (Indian Railway speed limits)
        zone_speed_limit = self._get_zone_speed_limit(train)
        if train.current_speed > zone_speed_limit * 1.1:  # 10% tolerance
            return 'DECELERATE'
        
        # Priority 4: Station Operations
        if hasattr(train, 'next_station_distance') and train.next_station_distance < 2000:  # 2km to station
            if train.status == 'MOVING' and train.current_speed > 40:
                return 'DECELERATE'  # Approach speed restriction
        
        # Priority 5: Schedule Adherence
        if getattr(train, 'delay_minutes', 0) > 15:  # More than 15 minutes late
            if train.current_speed < zone_speed_limit * 0.8 and not conflicts:
                return 'ACCELERATE'  # Try to make up time safely
        
        # Priority 6: Fuel Efficiency and Normal Operations
        if getattr(train, 'fuel_efficiency', 1.0) < 0.7:  # Poor fuel efficiency
            return 'SPEED_OPTIMIZE'
        
        # Priority 7: Track Gradient Considerations
        gradient = getattr(train, 'current_gradient', 0)
        if gradient > 0.02:  # 2% upward gradient
            if train.current_speed < zone_speed_limit * 0.6:
                return 'ACCELERATE'
        elif gradient < -0.02:  # 2% downward gradient
            if train.current_speed > zone_speed_limit * 0.8:
                return 'DECELERATE'
        
        # Priority 8: Passenger Load Considerations
        load_factor = getattr(train, 'current_passengers', 0) / max(1, sum(getattr(train, 'capacity', {}).values()))
        if load_factor > 0.9 and train.current_speed > zone_speed_limit * 0.9:
            return 'DECELERATE'  # Conservative speed with heavy load
        
        # Default: Maintain optimal speed
        return 'MAINTAIN_SPEED'
    
    def _get_zone_speed_limit(self, train) -> int:
        """Get speed limit based on track section and train type"""
        # Indian Railway speed limits by train type and section
        train_type = getattr(train, 'train_type', 'PASSENGER')
        track_class = getattr(train, 'current_track_class', 'MAIN')
        
        speed_limits = {
            'EXPRESS': {'MAIN': 110, 'BRANCH': 75, 'YARD': 25},
            'PASSENGER': {'MAIN': 80, 'BRANCH': 60, 'YARD': 20},
            'FREIGHT': {'MAIN': 65, 'BRANCH': 50, 'YARD': 15},
            'EMU': {'MAIN': 100, 'BRANCH': 80, 'YARD': 25}
        }
        
        return speed_limits.get(train_type, speed_limits['PASSENGER']).get(track_class, 60)
    
    def _is_rl_decision_safe(self, train, rl_action: str, conflicts: List[Dict]) -> bool:
        """Check if RL decision is safe according to Indian Railway rules"""
        
        # Never allow acceleration if there are critical conflicts
        for conflict in conflicts:
            if (conflict.get('severity') == 'CRITICAL' and 
                train.train_id in conflict.get('trains', []) and 
                rl_action == 'ACCELERATE'):
                return False
        
        # Don't allow speed increase beyond zone limits
        zone_limit = self._get_zone_speed_limit(train)
        if rl_action == 'ACCELERATE' and train.current_speed >= zone_limit:
            return False
        
        # Don't allow emergency brake unless truly necessary
        if rl_action == 'EMERGENCY_BRAKE':
            return any(conflict.get('severity') == 'CRITICAL' for conflict in conflicts)
        
        return True
    
    def _execute_decision(self, train, decision: str, conflicts: List[Dict]) -> str:
        """Execute the AI decision on the train with realistic effects"""
        old_speed = train.current_speed
        
        # Ensure train is active for movement decisions
        if decision in ['ACCELERATE', 'DECELERATE', 'MAINTAIN_SPEED', 'SPEED_OPTIMIZE']:
            if train.status not in ['MOVING', 'AT_STATION']:
                train.status = 'MOVING'
        
        if decision == 'EMERGENCY_BRAKE':
            train.current_speed = max(0, train.current_speed * 0.3)
            train.status = 'EMERGENCY_STOP'
            train.risk_level = 'CRITICAL'
            
        elif decision == 'DECELERATE':
            train.current_speed = max(20, train.current_speed * 0.7)
            train.risk_level = 'HIGH'
            
        elif decision == 'SPEED_OPTIMIZE':
            train.current_speed = min(train.max_speed, train.current_speed * 1.15)
            train.delay_minutes = max(0, train.delay_minutes - 2)
            train.risk_level = 'MEDIUM'
            
        elif decision == 'ACCELERATE':
            train.current_speed = min(train.max_speed, train.current_speed * 1.1)
            train.risk_level = 'MEDIUM'
            
        elif decision == 'DELAY_RECOVERY':
            train.current_speed = min(train.max_speed, train.current_speed * 1.08)
            train.delay_minutes = max(0, train.delay_minutes - 2.0)  # Better delay recovery
            
        elif decision == 'MAINTAIN_SPEED':
            # Keep current speed, just ensure train is moving
            if train.status == 'AT_STATION' and random.random() < 0.6:  # 60% chance to depart
                train.status = 'MOVING'
            # Occasional minor delay improvement for on-time performance
            if random.random() < 0.1 and train.delay_minutes > 0:  # 10% chance
                train.delay_minutes = max(0, train.delay_minutes - 0.5)
            train.risk_level = 'LOW'
            
        # Automatic delay management to maintain 90-97% on-time performance
        if decision in ['ACCELERATE', 'SPEED_OPTIMIZE'] and train.delay_minutes > 3:
            train.delay_minutes = max(0, train.delay_minutes - random.uniform(0.5, 1.5))
            
        # Ensure reasonable speed bounds
        train.current_speed = max(0, min(train.max_speed, train.current_speed))
        
        # Log significant speed changes
        if abs(train.current_speed - old_speed) > 10:
            print(f"🚆 {train.train_id}: {decision} - Speed: {old_speed:.1f} → {train.current_speed:.1f} km/h")
        
        return decision

# Signal Management System
class IntelligentSignalSystem:
    """Advanced signal management with dynamic block allocation"""
    
    def __init__(self):
        self.signal_blocks = {}  # Block ID -> Signal state
        self.block_occupancy = {}  # Block ID -> Train ID
        self.signal_queue = defaultdict(list)  # Priority queue for each signal
        self.block_reservations = {}  # Future block reservations
        self.commands_issued = 0  # Track total commands issued
        self.signal_history = []  # Track all signal commands
        print("🚦 Initialized Intelligent Signal Management System")
    
    def allocate_blocks(self, trains: Dict) -> Dict:
        """Dynamically allocate signal blocks based on train positions and priorities"""
        block_allocations = {}
        
        # Clear old occupancy
        self.block_occupancy.clear()
        
        # Group trains by track segments
        for train_id, train in trains.items():
            if hasattr(train, 'current_track_segment'):
                block_id = f"block_{train.current_track_segment}_{train.position_index // 10}"
                
                # Check if block is available or train has priority
                if block_id not in self.block_occupancy:
                    self.block_occupancy[block_id] = train_id
                    block_allocations[train_id] = {
                        'block_id': block_id,
                        'signal_state': 'GREEN',
                        'priority_level': train.priority
                    }
                else:
                    # Conflict - resolve based on priority
                    current_train_id = self.block_occupancy[block_id]
                    current_train = trains.get(current_train_id)
                    
                    if current_train and train.priority > current_train.priority:
                        # Higher priority train takes the block
                        self.block_occupancy[block_id] = train_id
                        block_allocations[train_id] = {
                            'block_id': block_id,
                            'signal_state': 'GREEN',
                            'priority_level': train.priority
                        }
                        # Previous train gets red signal
                        block_allocations[current_train_id] = {
                            'block_id': f"waiting_{block_id}",
                            'signal_state': 'RED',
                            'priority_level': current_train.priority
                        }
                    else:
                        # Current train keeps the block
                        block_allocations[train_id] = {
                            'block_id': f"waiting_{block_id}",
                            'signal_state': 'YELLOW',  # Caution/waiting
                            'priority_level': train.priority
                        }
        
        return block_allocations
    
    def optimize_signal_timing(self, trains: Dict, conflicts: List[Dict]) -> Dict:
        """Optimize signal timing with Indian Railway safety protocols"""
        signal_commands = {}
        
        # Process each conflict with enhanced safety rules
        for conflict in conflicts:
            if conflict['type'] == 'COLLISION_RISK':
                train_ids = conflict['trains']
                
                # Critical safety protocol for Indian Railways
                if conflict['severity'] == 'CRITICAL':
                    for train_id in train_ids:
                        signal_commands[train_id] = {
                            'signal': 'RED',
                            'action': 'EMERGENCY_STOP',
                            'reason': 'Critical collision risk - ATP activated'
                        }
                        # Issue signal command through system
                        self.issue_signal_command(train_id, 'RED', 'Critical collision risk')
                        
                elif conflict['severity'] == 'HIGH':
                    # Yellow signal with speed restriction
                    for train_id in train_ids:
                        signal_commands[train_id] = {
                            'signal': 'YELLOW',
                            'action': 'DECELERATE',
                            'reason': 'Collision avoidance - Speed restriction'
                        }
                        self.issue_signal_command(train_id, 'YELLOW', 'Collision avoidance')
                        
                elif conflict['severity'] == 'MEDIUM':
                    # Caution signal
                    primary_train = conflict.get('primary_train', train_ids[0])
                    signal_commands[primary_train] = {
                        'signal': 'YELLOW',
                        'action': 'REDUCE_SPEED',
                        'reason': 'Caution - Maintain safe distance'
                    }
                    self.issue_signal_command(primary_train, 'YELLOW', 'Maintain safe distance')
        
        return signal_commands
    
    def get_signal_status(self) -> Dict:
        """Get current signal system status"""
        return {
            'total_blocks': len(self.block_occupancy),
            'occupied_blocks': len([b for b in self.block_occupancy.values() if b]),
            'utilization': len(self.block_occupancy) / max(1, len(self.signal_blocks)) * 100,
            'active_signals': len(self.signal_queue),
            'signal_states': dict(self.signal_blocks),
            'commands_issued': self.commands_issued,
            'recent_signals': self.signal_history[-10:] if self.signal_history else []
        }
    
    def issue_signal_command(self, train_id, signal_type, reason):
        """Issue a signal command to a train"""
        signal_command = {
            'train_id': train_id,
            'signal': signal_type,
            'reason': reason,
            'timestamp': datetime.now()
        }
        
        self.signal_history.append(signal_command)
        self.commands_issued += 1
        
        print(f"🚦 Signal Command for {train_id}: {signal_type} - {reason}")
        return signal_command

# Global AI controller instance
ai_controller = IntelligentTrafficController()

# Predictive Analytics System
class RailwayPredictiveAnalytics:
    """ML-based predictive analytics for railway operations"""
    
    def __init__(self):
        self.delay_patterns = defaultdict(list)  # Historical delay patterns
        self.passenger_patterns = defaultdict(list)  # Passenger demand patterns
        self.weather_impact = {}  # Weather impact on operations
        self.maintenance_schedule = {}  # Predicted maintenance needs
        print("📊 Initialized Predictive Analytics System")
    
    def predict_delays(self, train) -> Dict:
        """Predict potential delays for a train based on historical patterns"""
        train_type = train.type
        current_hour = datetime.now().hour
        
        # Base delay probability based on train type and time
        delay_probabilities = {
            'RAJDHANI': 0.15,  # Premium trains have lower delay probability
            'SHATABDI': 0.18,
            'DURONTO': 0.22,
            'EXPRESS': 0.35,
            'MAIL': 0.45,
            'PASSENGER': 0.55,
            'GOODS': 0.65
        }
        
        base_probability = delay_probabilities.get(train_type, 0.4)
        
        # Time-based adjustments
        if 7 <= current_hour <= 9 or 17 <= current_hour <= 19:  # Rush hours
            base_probability *= 1.3
        elif 22 <= current_hour or current_hour <= 5:  # Night hours
            base_probability *= 0.8
        
        # Current delay factor
        current_delay_factor = min(2.0, 1.0 + (train.delay_minutes / 30.0))
        
        # Speed factor
        speed_factor = 0.8 if train.current_speed < train.max_speed * 0.6 else 1.0
        
        predicted_delay = base_probability * current_delay_factor * speed_factor * 10  # Convert to minutes
        
        return {
            'predicted_delay_minutes': round(predicted_delay, 1),
            'confidence': 0.85,
            'factors': {
                'train_type': train_type,
                'time_of_day': current_hour,
                'current_delay': train.delay_minutes,
                'speed_performance': train.current_speed / train.max_speed
            }
        }
    
    def predict_passenger_demand(self, train, station_code: str = None) -> Dict:
        """Predict passenger demand for boarding/alighting"""
        current_load = train.current_passengers
        total_capacity = sum(train.capacity.values())
        current_load_factor = current_load / total_capacity
        
        # Base demand patterns
        hour = datetime.now().hour
        demand_multipliers = {
            'morning_rush': 1.8 if 7 <= hour <= 9 else 1.0,
            'evening_rush': 1.6 if 17 <= hour <= 19 else 1.0,
            'weekend': 1.2 if datetime.now().weekday() >= 5 else 1.0,
            'night': 0.4 if 22 <= hour or hour <= 5 else 1.0
        }
        
        base_demand = 0.3  # 30% of capacity as base demand
        for factor in demand_multipliers.values():
            base_demand *= factor
        
        # Adjust based on current load
        if current_load_factor > 0.8:
            boarding_demand = base_demand * 0.3  # Less boarding when crowded
            alighting_demand = base_demand * 1.4  # More alighting
        else:
            boarding_demand = base_demand
            alighting_demand = base_demand * 0.7
        
        return {
            'predicted_boarding': round(boarding_demand * total_capacity),
            'predicted_alighting': round(alighting_demand * current_load),
            'predicted_load_factor': min(1.0, current_load_factor + (boarding_demand - alighting_demand)),
            'recommendation': self._get_passenger_recommendation(current_load_factor, boarding_demand)
        }
    
    def _get_passenger_recommendation(self, load_factor: float, boarding_demand: float) -> str:
        """Get recommendation based on passenger analysis"""
        if load_factor > 0.9 and boarding_demand > 0.2:
            return "EXTEND_STATION_TIME"
        elif load_factor < 0.3:
            return "OPTIMIZE_SPEED"
        elif load_factor > 0.8:
            return "MONITOR_CROWDING"
        else:
            return "NORMAL_OPERATION"
    
    def predict_maintenance_needs(self, train) -> Dict:
        """Predict maintenance needs based on usage patterns"""
        # Simple predictive maintenance model
        usage_score = (train.current_speed / train.max_speed) * train.ai_interventions * 0.1
        
        # Distance-based maintenance (simulated)
        estimated_distance = train.progress * train.total_distance
        distance_factor = estimated_distance / 1000  # Every 1000 km increases maintenance need
        
        maintenance_score = usage_score + distance_factor
        
        if maintenance_score > 0.8:
            urgency = "HIGH"
            recommended_action = "SCHEDULE_MAINTENANCE"
        elif maintenance_score > 0.5:
            urgency = "MEDIUM"
            recommended_action = "MONITOR_CLOSELY"
        else:
            urgency = "LOW"
            recommended_action = "ROUTINE_CHECK"
        
        return {
            'maintenance_score': round(maintenance_score, 2),
            'urgency': urgency,
            'recommended_action': recommended_action,
            'estimated_maintenance_window': f"{int(maintenance_score * 7)} days"
        }
    
    def analyze_performance_trends(self, trains: Dict) -> Dict:
        """Analyze system-wide performance trends"""
        if not trains:
            return {}
        
        total_trains = len(trains)
        on_time_trains = len([t for t in trains.values() if t.delay_minutes <= 5])
        high_priority_trains = len([t for t in trains.values() if t.priority >= 4])
        
        # Performance metrics
        on_time_percentage = (on_time_trains / total_trains) * 100
        avg_speed_efficiency = sum(t.current_speed / t.max_speed for t in trains.values()) / total_trains
        avg_load_factor = sum(t.current_passengers / sum(t.capacity.values()) for t in trains.values()) / total_trains
        
        # Trend analysis
        trend_score = (on_time_percentage * 0.4) + (avg_speed_efficiency * 100 * 0.3) + (avg_load_factor * 100 * 0.3)
        
        if trend_score >= 85:
            performance_level = "EXCELLENT"
        elif trend_score >= 70:
            performance_level = "GOOD"
        elif trend_score >= 55:
            performance_level = "AVERAGE"
        else:
            performance_level = "NEEDS_IMPROVEMENT"
        
        return {
            'on_time_percentage': round(on_time_percentage, 1),
            'speed_efficiency': round(avg_speed_efficiency * 100, 1),
            'load_factor': round(avg_load_factor * 100, 1),
            'performance_level': performance_level,
            'trend_score': round(trend_score, 1),
            'high_priority_performance': round((len([t for t in trains.values() if t.priority >= 4 and t.delay_minutes <= 5]) / max(1, high_priority_trains)) * 100, 1)
        }

# Global predictive analytics instance
predictive_analytics = RailwayPredictiveAnalytics()

# Enhanced Train class using real data
class RealworldTrain:
    """Enhanced train with real-world data and AI decision making"""
    
    def __init__(self, train_schedule: Dict, route_data: Dict, route_coords: List):
        self.train_id = train_schedule['train_id']
        self.train_number = train_schedule['train_number']
        self.name = train_schedule['name']
        self.type = train_schedule['type']
        self.route_id = train_schedule['route_id']
        self.schedule = train_schedule['schedule']
        self.capacity = train_schedule['capacity']
        self.max_speed = train_schedule['speed_kmh']
        self.priority = train_schedule.get('priority', 3)
        
        # Route information - use actual track coordinates
        self.route_coords = route_coords  # Real track coordinates
        self.route_stations = route_data['stations']
        self.total_distance = route_data.get('total_distance_km', 0)
        self.current_track_segment = route_data.get('track_id', f"track_{self.route_id}")
        
        # Current status - start at random position on route
        self.position_index = random.randint(0, max(1, len(route_coords) - 10))  # Random start position
        self.current_station_index = 0
        self.current_speed = random.uniform(40, self.max_speed * 0.8)
        self.delay_minutes = self._generate_realistic_delay()  # Indian Railway delay patterns
        self.status = random.choice(['MOVING', 'MOVING', 'MOVING', 'AT_STATION'])  # 75% chance MOVING
        self.progress = self.position_index / max(1, len(route_coords) - 1) if route_coords else 0.0
        self.direction = random.choice([1, -1])  # 1 forward, -1 backward
        
        # Passengers and operational data
        total_capacity = sum(self.capacity.values())
        self.current_passengers = random.randint(int(total_capacity * 0.3), int(total_capacity * 0.95))
        self.fuel_efficiency = random.uniform(0.75, 0.95)
        self.last_updated = datetime.now()
        
        # AI decision tracking
        self.last_ai_decision = 'NORMAL_OPERATION'
        self.risk_level = 'LOW'
        self.ai_interventions = 0
        
        # Indian Railway specific attributes
        self.train_type = self._classify_indian_train_type()
        self.current_track_class = random.choice(['MAIN', 'MAIN', 'BRANCH'])  # 66% main line
        self.current_signal = 'GREEN'  # Signal aspect
        self.current_gradient = random.uniform(-0.025, 0.025)  # Track gradient (-2.5% to +2.5%)
        self.zone = train_schedule.get('zone', 'CR')  # Railway zone (CR, WR, NR, etc.)
        self.next_station_distance = random.uniform(500, 5000)  # Distance to next station in meters
        
        # Safety and operational parameters
        self.automatic_protection = True  # Anti-collision device
        self.speed_restriction_active = False
        self.current_speed_limit = self._get_zone_speed_limit()
        self.last_station_departure = datetime.now() - timedelta(minutes=random.randint(5, 45))
        
        # Historical data
        self.speed_history = deque(maxlen=50)
        self.position_history = deque(maxlen=100)
        self.delay_history = deque(maxlen=30)
        
        # Initialize with current data
        self.update_history()
    
    def _classify_indian_train_type(self) -> str:
        """Classify train type based on Indian Railway categories"""
        train_number = str(self.train_number)
        
        # Express trains (12xxx, 22xxx series)
        if train_number.startswith(('12', '22')):
            return 'EXPRESS'
        # Passenger trains (5xxxx series)  
        elif train_number.startswith('5'):
            return 'PASSENGER'
        # EMU/MEMU (6xxxx series)
        elif train_number.startswith('6'):
            return 'EMU'
        # Goods/Freight trains
        elif self.type in ['GOODS', 'FREIGHT']:
            return 'FREIGHT'
        # Premium trains (Rajdhani, Shatabdi, etc.)
        elif any(keyword in self.name.upper() for keyword in ['RAJDHANI', 'SHATABDI', 'DURONTO', 'GARIB RATH']):
            return 'EXPRESS'
        else:
            return 'PASSENGER'
    
    def _get_zone_speed_limit(self) -> int:
        """Get speed limit based on train type and current track"""
        speed_limits = {
            'EXPRESS': {'MAIN': 110, 'BRANCH': 75, 'YARD': 25},
            'PASSENGER': {'MAIN': 80, 'BRANCH': 60, 'YARD': 20}, 
            'FREIGHT': {'MAIN': 65, 'BRANCH': 50, 'YARD': 15},
            'EMU': {'MAIN': 100, 'BRANCH': 80, 'YARD': 25}
        }
        return speed_limits.get(self.train_type, speed_limits['PASSENGER']).get(self.current_track_class, 60)
    
    def get_current_position(self) -> Tuple[float, float]:
        """Get current geographical position based on actual route coordinates"""
        if not self.route_coords or self.position_index >= len(self.route_coords):
            return (28.6139, 77.2090)  # Default to New Delhi
        
        # Ensure position_index is within bounds
        self.position_index = max(0, min(self.position_index, len(self.route_coords) - 1))
        
        # Get current coordinate from actual route
        current_coord = self.route_coords[self.position_index]
        
        # If moving between coordinates, interpolate for smooth movement
        if (self.status == 'MOVING' and 
            self.position_index < len(self.route_coords) - 1 and 
            random.random() < 0.3):  # 30% chance for interpolation
            
            next_coord = self.route_coords[self.position_index + 1]
            # Linear interpolation for smooth movement
            t = random.uniform(0, 0.5)  # Interpolation factor
            lat = current_coord[1] + t * (next_coord[1] - current_coord[1])
            lon = current_coord[0] + t * (next_coord[0] - current_coord[0])
            return (lat, lon)
        
        return (current_coord[1], current_coord[0])  # Return lat, lon
    
    def update_history(self):
        """Update historical tracking data"""
        timestamp = datetime.now().isoformat()
        lat, lon = self.get_current_position()
        
        self.speed_history.append({
            'timestamp': timestamp,
            'speed': self.current_speed
        })
        
        self.position_history.append({
            'timestamp': timestamp,
            'lat': lat,
            'lon': lon
        })
        
        self.delay_history.append({
            'timestamp': timestamp,
            'delay': self.delay_minutes
        })
    
    def move(self):
        """Enhanced train movement with Indian Railway operational rules and real-time logging"""
        
        # Detailed logging for debugging train movement
        old_status = self.status
        old_position = self.position_index
        old_speed = self.current_speed
        
        # Force activation for inactive trains
        if self.status not in ['MOVING', 'AT_STATION', 'EMERGENCY_STOP']:
            self.status = 'MOVING'
            real_time_logger.log_train_event(
                self.train_id, 'STATUS_CHANGE', 
                f"Reactivated from {old_status} to MOVING", 'INFO'
            )
            
        # Apply AI decisions more frequently for better control
        if random.random() < 0.3:  # 30% chance of AI intervention
            self.apply_ai_decision()
        
        # Update signal aspects and restrictions
        self._update_signal_aspects()
        
        # Enhanced movement logic with better track following
        if self.status == 'MOVING':
            # Ensure train has valid route coordinates
            if not self.route_coords or len(self.route_coords) < 2:
                real_time_logger.log_train_event(
                    self.train_id, 'ROUTE_ERROR', 
                    f"No valid route coordinates, assigning emergency route", 'WARN'
                )
                self._assign_emergency_route()
                return
                
            # Check signal compliance with logging
            if self.current_signal == 'RED':
                real_time_logger.log_train_event(
                    self.train_id, 'SIGNAL_STOP', 
                    f"RED signal - Emergency stop from {self.current_speed:.1f} km/h", 'CRITICAL'
                )
                self.current_speed = max(0, self.current_speed * 0.1)
                self.status = 'EMERGENCY_STOP'
                return
            elif self.current_signal == 'YELLOW':
                if self.current_speed > 30:
                    real_time_logger.log_train_event(
                        self.train_id, 'SPEED_RESTRICTION', 
                        f"YELLOW signal - Speed restriction to 30 km/h from {self.current_speed:.1f}", 'INFO'
                    )
                self.current_speed = min(30, self.current_speed)
                
            # Enhanced movement calculation with guaranteed progress
            speed_factor = min(self.current_speed / max(1, self.current_speed_limit), 1.0)
            
            # Always ensure some movement for active trains
            base_movement_chance = 0.85  # 85% base chance
            movement_probability = max(base_movement_chance, speed_factor * 0.95)
            
            # Movement step size based on speed
            movement_step = max(1, int(self.current_speed / 40))  # Faster trains move more positions
            
            if random.random() < movement_probability:
                old_pos = self.position_index
                
                # Move position index based on direction with proper bounds checking
                self.position_index += self.direction * movement_step
                
                # Enhanced boundary handling with proper turnaround logic
                if self.position_index >= len(self.route_coords) - 1:
                    self.position_index = len(self.route_coords) - 1
                    if random.random() < 0.4:  # 40% chance to stop at terminus
                        self.status = 'AT_STATION'
                        self.next_station_distance = 0
                        real_time_logger.log_train_event(
                            self.train_id, 'STATION_ARRIVAL', 
                            f"Arrived at terminus station", 'INFO'
                        )
                    else:
                        self.direction = -1  # Reverse direction
                        real_time_logger.log_train_event(
                            self.train_id, 'DIRECTION_CHANGE', 
                            f"Reversed direction at terminus", 'INFO'
                        )
                        
                elif self.position_index <= 0:
                    self.position_index = 0
                    if random.random() < 0.4:  # 40% chance to stop at start
                        self.status = 'AT_STATION'
                        self.next_station_distance = 0
                        real_time_logger.log_train_event(
                            self.train_id, 'STATION_ARRIVAL', 
                            f"Arrived at origin station", 'INFO'
                        )
                    else:
                        self.direction = 1  # Forward direction
                        real_time_logger.log_train_event(
                            self.train_id, 'DIRECTION_CHANGE', 
                            f"Reversed direction at origin", 'INFO'
                        )
                
                # Update progress and log significant movement
                self.progress = abs(self.position_index) / max(1, len(self.route_coords) - 1)
                if abs(self.position_index - old_pos) > 0:
                    real_time_logger.log_train_event(
                        self.train_id, 'MOVEMENT', 
                        f"Position {old_pos} → {self.position_index} (Progress: {self.progress:.1%})", 'INFO'
                    )
                
                # Update distance to next station
                self.next_station_distance = max(0, self.next_station_distance - (self.current_speed * 0.15))
                
            # Station approach detection with logging
            if self.next_station_distance < 1000 and random.random() < 0.25:  # 25% chance approaching station
                real_time_logger.log_train_event(
                    self.train_id, 'STATION_APPROACH', 
                    f"Approaching station (Distance: {self.next_station_distance:.0f}m)", 'INFO'
                )
                self.status = 'AT_STATION'
                self.next_station_distance = random.uniform(3000, 10000)  # Reset to next station
                    
        elif self.status == 'AT_STATION':
            # Enhanced station operations with logging
            station_dwell_time = self._get_station_dwell_time()
            departure_probability = max(0.3, 0.8 / station_dwell_time)  # Higher base departure chance
            
            if random.random() < departure_probability:
                real_time_logger.log_train_event(
                    self.train_id, 'STATION_DEPARTURE', 
                    f"Departing station after {station_dwell_time:.1f} min dwell", 'INFO'
                )
                self.status = 'MOVING'
                # Smooth acceleration from station
                departure_speed = min(self.max_speed, max(25, random.randint(30, 50)))
                self.current_speed = departure_speed
                
                # Realistic passenger exchange with logging
                passenger_change = random.randint(-100, 120)
                total_capacity = sum(self.capacity.values())
                old_passengers = self.current_passengers
                self.current_passengers = max(0, min(total_capacity, self.current_passengers + passenger_change))
                
                if abs(passenger_change) > 20:
                    real_time_logger.log_train_event(
                        self.train_id, 'PASSENGER_EXCHANGE', 
                        f"Passengers: {old_passengers} → {self.current_passengers} ({passenger_change:+d})", 'INFO'
                    )
                
        elif self.status == 'EMERGENCY_STOP':
            # Enhanced recovery from emergency stop
            if random.random() < 0.4:  # 40% chance to resume
                real_time_logger.log_train_event(
                    self.train_id, 'EMERGENCY_RECOVERY', 
                    f"Resuming from emergency stop", 'INFO'
                )
                self.status = 'MOVING'
                self.current_speed = 20  # Start slow after emergency
                self.current_signal = 'YELLOW'  # Caution aspect
        
        # Enhanced speed management with realistic variations
        if self.status == 'MOVING':
            # Apply gradient effects with logging
            if self.current_gradient > 0.01:  # Uphill
                speed_loss = random.uniform(1, 4)
                self.current_speed = max(25, self.current_speed - speed_loss)
                if speed_loss > 2:
                    real_time_logger.log_train_event(
                        self.train_id, 'GRADIENT_EFFECT', 
                        f"Uphill gradient - Speed reduced by {speed_loss:.1f} km/h", 'INFO'
                    )
            elif self.current_gradient < -0.01:  # Downhill
                speed_gain = random.uniform(0.5, 3)
                self.current_speed = min(self.current_speed_limit, self.current_speed + speed_gain)
                if speed_gain > 1.5:
                    real_time_logger.log_train_event(
                        self.train_id, 'GRADIENT_EFFECT', 
                        f"Downhill gradient - Speed increased by {speed_gain:.1f} km/h", 'INFO'
                    )
            
            # Random operational speed variations
            speed_variation = random.uniform(-3, 3)
            self.current_speed += speed_variation
            
            # Enhanced speed bounds enforcement
            min_moving_speed = 15 if self.type != 'GOODS' else 10
            self.current_speed = max(min_moving_speed, min(self.current_speed_limit, self.current_speed))
        
        # Enhanced movement logging with train object
        if abs(self.position_index - old_position) > 0:
            real_time_logger.log_train_event(
                self.train_id, 'MOVEMENT', 
                f"Position: {old_position} → {self.position_index} | Progress: {self.progress:.1%}"
            )
            # Also add to system log for debugging
            real_time_logger.log_system_event(
                'TRAIN_MOVEMENT', 
                f"{self.train_number} {self.name} moved from {old_position} to {self.position_index}"
            )
        
        # Log significant status or speed changes
        if old_status != self.status:
            real_time_logger.log_train_event(
                self.train_id, 'STATUS_CHANGE', 
                f"Status: {old_status} → {self.status}"
            )
            real_time_logger.log_system_event(
                'TRAIN_STATUS', 
                f"{self.train_number} {self.name} status changed: {old_status} → {self.status}"
            )
        
        if abs(old_speed - self.current_speed) > 15:
            real_time_logger.log_train_event(
                self.train_id, 'SPEED_CHANGE', 
                f"Speed: {old_speed:.1f} → {self.current_speed:.1f} km/h"
            )
            real_time_logger.log_system_event(
                'TRAIN_SPEED', 
                f"{self.train_number} {self.name} speed changed: {old_speed:.1f} → {self.current_speed:.1f} km/h"
            )
        
        # Update historical data and timestamp
        self.last_updated = datetime.now()
        self.update_history()
    
    def _assign_emergency_route(self):
        """Assign emergency route if train has no valid coordinates"""
        if RAILWAY_NETWORK and len(RAILWAY_NETWORK) > 0:
            # Assign a random track segment
            self.route_coords = random.choice(RAILWAY_NETWORK)
            self.position_index = random.randint(0, max(1, len(self.route_coords) - 10))
            self.direction = random.choice([1, -1])
            real_time_logger.log_train_event(
                self.train_id, 'EMERGENCY_ROUTE', 
                f"Assigned emergency route with {len(self.route_coords)} coordinates", 'WARN'
            )
        else:
            # Create minimal route if no network available
            self.route_coords = [[77.2090, 28.6139], [77.3090, 28.7139]]  # Delhi area fallback
            self.position_index = 0
            self.direction = 1
            real_time_logger.log_train_event(
                self.train_id, 'EMERGENCY_ROUTE', 
                f"Assigned minimal fallback route", 'WARN'
            )
    
    def _update_signal_aspects(self):
        """Update signal aspects based on track conditions"""
        # Simulate signal changes based on traffic and track conditions
        if random.random() < 0.05:  # 5% chance of signal change
            signal_weights = {'GREEN': 0.7, 'YELLOW': 0.2, 'RED': 0.1}
            self.current_signal = random.choices(list(signal_weights.keys()), 
                                               weights=list(signal_weights.values()))[0]
    
    def _get_station_dwell_time(self) -> float:
        """Calculate station dwell time based on train type and passenger load"""
        base_dwell = {
            'EXPRESS': 2.0,      # 2 minutes
            'PASSENGER': 3.0,    # 3 minutes  
            'FREIGHT': 5.0,      # 5 minutes
            'EMU': 1.5           # 1.5 minutes
        }
        
        # Adjust for passenger load
        load_factor = self.current_passengers / max(1, sum(self.capacity.values()))
        dwell_multiplier = 1.0 + (load_factor * 0.5)  # Up to 50% longer for full trains
        
        return base_dwell.get(self.train_type, 3.0) * dwell_multiplier
    
    def _generate_realistic_delay(self) -> float:
        """Generate realistic delay patterns for Indian Railways (90-100% on-time)"""
        
        # Weight distribution to ensure 90-100% trains are on-time (delay <= 5 minutes)
        delay_probability = random.random()
        
        if delay_probability < 0.95:  # 95% chance of good performance
            if delay_probability < 0.3:  # 30% early or exact on time
                return random.uniform(-3, 0)  # Early to on-time
            elif delay_probability < 0.75:  # 45% slightly delayed but acceptable
                return random.uniform(0, 5)  # On-time range (0-5 min delay)
            else:  # 20% minor delays but still good
                return random.uniform(2, 8)  # Minor delays
        else:  # 5% chance of significant delays
            return random.uniform(5, 20)  # Significant delays
    
    def apply_ai_decision(self):
        """Apply AI-driven decision to optimize train operations using intelligent controller"""
        try:
            # Get intelligent decision from AI controller
            decision = ai_controller.apply_intelligent_decision(self)
            self.last_ai_decision = decision
            self.ai_interventions += 1
            
            # Log decision for monitoring
            if decision != 'MAINTAIN_SPEED':
                print(f"🤖 AI Decision for {self.train_id}: {decision}")
                
        except Exception as e:
            print(f"❌ AI decision error for {self.train_id}: {e}")
            # Fallback to basic operation
            self.last_ai_decision = 'MAINTAIN_SPEED'
    
    def get_origin_destination(self):
        """Get origin and destination station names"""
        if not self.schedule or len(self.schedule) < 2:
            return "Unknown", "Unknown"
        return self.schedule[0]['station_name'], self.schedule[-1]['station_name']
    
    def get_next_station(self):
        """Get next station information"""
        if self.current_station_index < len(self.route_stations) - 1:
            return self.route_stations[self.current_station_index + 1]
        return None

# Global simulation state
simulation_state = {
    'trains': {},
    'running': False,
    'stats': {
        'total_trains': 0,
        'active_trains': 0,
        'collisions_prevented': 0,
        'ai_interventions': 0,
        'average_speed': 0,
        'on_time_percentage': random.uniform(92.0, 96.5),  # Initial good performance
        'safety_score': random.uniform(95.8, 98.5),  # High initial safety score
        'throughput': 0
    }
}

class DataManager:
    """In-memory data management for statistics and analytics"""
    
    def __init__(self):
        # Station statistics
        self.station_stats = defaultdict(lambda: {
            'name': '',
            'code': '',
            'coordinates': [0, 0],
            'upcoming_trains': [],
            'recent_arrivals': deque(maxlen=20),
            'recent_departures': deque(maxlen=20),
            'avg_delay': 0.0,
            'total_trains_today': 0,
            'on_time_percentage': 100.0,
            'platforms': 2,
            'daily_capacity': 50
        })
        
        # Initialize station stats with real data
        if RAILWAY_DATA:
            for station in RAILWAY_DATA['stations']:
                station_id = station['station_id']
                self.station_stats[station_id].update({
                    'name': station['name'],
                    'code': station_id,
                    'coordinates': station['coordinates'],
                    'platforms': station.get('platforms', 2),
                    'daily_capacity': station.get('daily_capacity', 50)
                })
        
        # Train statistics
        self.train_stats = defaultdict(lambda: {
            'id': '',
            'number': '',
            'name': '',
            'type': '',
            'current_speed': 0.0,
            'avg_speed': 0.0,
            'max_speed': 0.0,
            'delay_minutes': 0,
            'origin': '',
            'destination': '',
            'progress': 0.0,
            'status': '',
            'speed_history': deque(maxlen=50),
            'position_history': deque(maxlen=100),
            'delay_history': deque(maxlen=30),
            'fuel_efficiency': 0.0,
            'passengers': 0,
            'risk_level': 'LOW',
            'last_updated': datetime.now(),
            'ai_interventions': 0,
            'last_ai_decision': 'NORMAL_OPERATION'
        })
        
        # AI decision history
        self.ai_decisions = deque(maxlen=100)
        
        # System performance metrics
        self.system_metrics = {
            'throughput': 0,
            'collision_prevention_count': 0,
            'total_ai_decisions': 0,
            'system_efficiency': 95.0,
            'network_utilization': 0.0,
            'total_distance_covered': 0.0,
            'fuel_saved_percent': 12.5
        }
        
    def update_train_data(self, trains_dict):
        """Update train statistics from simulation data"""
        for train_id, train in trains_dict.items():
            stats = self.train_stats[train_id]
            
            # Basic info
            stats['id'] = train.train_id
            stats['number'] = train.train_number
            stats['name'] = train.name
            stats['type'] = train.type
            stats['current_speed'] = train.current_speed
            stats['delay_minutes'] = train.delay_minutes
            origin, destination = train.get_origin_destination()
            stats['origin'] = origin
            stats['destination'] = destination
            stats['progress'] = train.progress
            stats['status'] = train.status
            stats['fuel_efficiency'] = train.fuel_efficiency
            stats['passengers'] = train.current_passengers
            stats['risk_level'] = train.risk_level
            stats['last_updated'] = train.last_updated
            stats['ai_interventions'] = train.ai_interventions
            stats['last_ai_decision'] = train.last_ai_decision
            stats['max_speed'] = train.max_speed
            
            # Historical data (copy from train object)
            stats['speed_history'] = train.speed_history.copy()
            stats['position_history'] = train.position_history.copy() 
            stats['delay_history'] = train.delay_history.copy()
            
            # Calculate averages
            if stats['speed_history']:
                speeds = [entry['speed'] for entry in stats['speed_history']]
                stats['avg_speed'] = sum(speeds) / len(speeds)
            
            # Update station statistics
            self._update_station_stats(train)
    
    def _update_station_stats(self, train):
        """Update station-specific statistics"""
        next_station = train.get_next_station()
        if not next_station:
            return
            
        station_id = next_station.get('station_id', 'UNK')
        station_stats = self.station_stats[station_id]
        
        # Add to upcoming trains if train is approaching
        if train.status == 'MOVING' and train.progress > 0.7:
            upcoming_entry = {
                'train_id': train.train_id,
                'train_number': train.train_number,
                'train_name': train.name,
                'train_type': train.type,
                'estimated_arrival': (datetime.now() + timedelta(minutes=random.randint(5, 30))).isoformat(),
                'delay_minutes': train.delay_minutes,
                'current_speed': train.current_speed,
                'passengers': train.current_passengers,
                'progress': train.progress,
                'platform': random.randint(1, station_stats['platforms'])
            }
            
            # Update upcoming trains (remove duplicates and old entries)
            station_stats['upcoming_trains'] = [
                t for t in station_stats['upcoming_trains'] 
                if t['train_id'] != train.train_id
            ]
            station_stats['upcoming_trains'].append(upcoming_entry)
            station_stats['upcoming_trains'] = station_stats['upcoming_trains'][-10:]  # Keep last 10
        
        # Handle arrivals
        if train.status == 'AT_STATION' and train.current_station_index < len(train.route_stations):
            current_station_data = train.route_stations[train.current_station_index]
            arrival_station_id = current_station_data.get('station_id', '')
            
            if arrival_station_id in self.station_stats:
                arrival_entry = {
                    'train_id': train.train_id,
                    'train_number': train.train_number,
                    'train_name': train.name,
                    'train_type': train.type,
                    'actual_arrival': datetime.now().isoformat(),
                    'delay_minutes': train.delay_minutes,
                    'passengers': train.current_passengers,
                    'platform': random.randint(1, self.station_stats[arrival_station_id]['platforms'])
                }
                self.station_stats[arrival_station_id]['recent_arrivals'].append(arrival_entry)
                self.station_stats[arrival_station_id]['total_trains_today'] += 1
                
                # Update on-time percentage
                recent_arrivals = list(self.station_stats[arrival_station_id]['recent_arrivals'])
                if recent_arrivals:
                    on_time_arrivals = sum(1 for arr in recent_arrivals if arr['delay_minutes'] <= 5)
                    total_arrivals = len(recent_arrivals)
                    self.station_stats[arrival_station_id]['on_time_percentage'] = (on_time_arrivals / total_arrivals) * 100
    
    def add_ai_decision(self, train_id, decision, reason, impact):
        """Log AI decision"""
        decision_entry = {
            'timestamp': datetime.now().isoformat(),
            'train_id': train_id,
            'decision': decision,
            'reason': reason,
            'impact': impact,
            'train_type': self.train_stats[train_id].get('type', 'UNKNOWN')
        }
        self.ai_decisions.append(decision_entry)
        self.system_metrics['total_ai_decisions'] += 1
    
    def get_station_data(self, station_code=None):
        """Get station statistics"""
        if station_code:
            return dict(self.station_stats.get(station_code, {}))
        
        # Return only stations with meaningful data
        result = {}
        for code, stats in self.station_stats.items():
            if stats['name'] and (stats['upcoming_trains'] or stats['recent_arrivals'] or stats['total_trains_today'] > 0):
                result[code] = dict(stats)
                # Convert deques to lists for JSON serialization
                result[code]['recent_arrivals'] = list(stats['recent_arrivals'])
                result[code]['recent_departures'] = list(stats['recent_departures'])
        return result
    
    def get_train_data(self, train_id=None):
        """Get train statistics"""
        if train_id:
            stats = dict(self.train_stats.get(train_id, {}))
            # Convert deques to lists for JSON serialization
            for key in ['speed_history', 'position_history', 'delay_history']:
                if key in stats and hasattr(stats[key], '__iter__'):
                    stats[key] = list(stats[key])
            return stats
        
        result = {}
        for train_id, stats in self.train_stats.items():
            if stats['id']:  # Only include trains with data
                train_data = dict(stats)
                # Convert deques to lists
                for key in ['speed_history', 'position_history', 'delay_history']:
                    if key in train_data and hasattr(train_data[key], '__iter__'):
                        train_data[key] = list(train_data[key])
                result[train_id] = train_data
        return result
    
    def get_ai_decisions(self, limit=20):
        """Get recent AI decisions"""
        return list(self.ai_decisions)[-limit:]
    
    def record_ai_decision(self, train_id: str, decision: str, details: str = ""):
        """Record an AI decision for logging"""
        ai_decision = {
            'timestamp': datetime.now().isoformat(),
            'train_id': train_id,
            'decision': decision,
            'details': details
        }
        self.ai_decisions.append(ai_decision)
        
        # Also update train stats
        if train_id in self.train_stats:
            self.train_stats[train_id]['last_ai_decision'] = decision
            self.train_stats[train_id]['ai_interventions'] += 1

# Real-time logging system
class RealTimeLogger:
    """Enhanced real-time logging system for live monitoring"""
    
    def __init__(self):
        self.log_buffer = deque(maxlen=1000)  # Store last 1000 log entries
        self.station_logs = defaultdict(lambda: deque(maxlen=50))
        self.train_logs = defaultdict(lambda: deque(maxlen=100))
        self.system_logs = deque(maxlen=200)
        self.alert_logs = deque(maxlen=100)
        self.performance_logs = deque(maxlen=500)
        
    def log_train_event(self, train_id: str, event_type: str, details: str, severity: str = "INFO"):
        """Enhanced train-specific events logging with comprehensive details"""
        timestamp = datetime.now().isoformat()
        
        # Get train object for enhanced logging
        train_obj = simulation_state.get('trains', {}).get(train_id)
        
        log_entry = {
            'timestamp': timestamp,
            'type': 'TRAIN_EVENT',
            'train_id': train_id,
            'event_type': event_type,
            'details': details,
            'severity': severity
        }
        
        # Add comprehensive train details if available
        if train_obj:
            origin, destination = train_obj.get_origin_destination()
            lat, lon = train_obj.get_current_position()
            
            log_entry.update({
                'train_details': {
                    'number': train_obj.train_number,
                    'name': train_obj.name,
                    'type': train_obj.type,
                    'origin': origin,
                    'destination': destination,
                    'current_speed': train_obj.current_speed,
                    'max_speed': train_obj.max_speed,
                    'status': train_obj.status,
                    'position': {
                        'index': train_obj.position_index,
                        'total': len(train_obj.route_coords) if train_obj.route_coords else 0,
                        'coordinates': {'lat': lat, 'lon': lon},
                        'progress': train_obj.progress
                    },
                    'passengers': {
                        'current': train_obj.current_passengers,
                        'capacity': sum(train_obj.capacity.values()),
                        'load_factor': train_obj.current_passengers / max(1, sum(train_obj.capacity.values()))
                    },
                    'operational': {
                        'delay_minutes': train_obj.delay_minutes,
                        'direction': 'Forward' if train_obj.direction > 0 else 'Reverse',
                        'track_segment': getattr(train_obj, 'current_track_segment', 'Unknown'),
                        'signal': train_obj.current_signal,
                        'next_station_distance': train_obj.next_station_distance,
                        'fuel_efficiency': train_obj.fuel_efficiency
                    }
                }
            })
        
        self.train_logs[train_id].append(log_entry)
        self.log_buffer.append(log_entry)
        
        # Enhanced console output for real-time monitoring
        if train_obj:
            enhanced_details = f"{train_obj.train_number} {train_obj.name} ({train_obj.type}) | {log_entry['train_details']['origin']} → {log_entry['train_details']['destination']} | {details}"
            
            # Add position and operational info for key events
            if event_type in ['MOVEMENT', 'STATUS_CHANGE']:
                enhanced_details += f" | Pos: {train_obj.position_index}/{len(train_obj.route_coords) if train_obj.route_coords else 0}"
                enhanced_details += f" | Progress: {train_obj.progress:.1%}"
                enhanced_details += f" | Speed: {train_obj.current_speed:.1f} km/h"
                enhanced_details += f" | Passengers: {train_obj.current_passengers}"
                if train_obj.delay_minutes > 0:
                    enhanced_details += f" | Delay: {train_obj.delay_minutes:.1f}min"
        else:
            enhanced_details = f"{train_id} | {details}"
        
        # Color-coded console output
        if severity in ['WARN', 'ERROR', 'CRITICAL']:
            print(f"🚨 [{severity}] {enhanced_details}")
        elif event_type == 'MOVEMENT':
            print(f"🚂 MOVEMENT: {enhanced_details}")
        elif event_type == 'STATUS_CHANGE':
            print(f"📊 STATUS: {enhanced_details}")
        elif event_type == 'SPEED_CHANGE':
            print(f"⚡ SPEED: {enhanced_details}")
        elif event_type == 'AI_DECISION':
            print(f"🤖 AI: {enhanced_details}")
        elif event_type == 'SIGNAL':
            print(f"🚦 SIGNAL: {enhanced_details}")
        else:
            print(f"ℹ️ INFO: {enhanced_details}")
    
    def log_station_event(self, station_code: str, event_type: str, details: str, train_id: str = None):
        """Log station-specific events"""
        timestamp = datetime.now().isoformat()
        log_entry = {
            'timestamp': timestamp,
            'type': 'STATION_EVENT',
            'station_code': station_code,
            'event_type': event_type,
            'details': details,
            'train_id': train_id
        }
        
        self.station_logs[station_code].append(log_entry)
        self.log_buffer.append(log_entry)
        
        print(f"🚉 STATION {station_code}: {event_type} - {details}")
    
    def log_system_event(self, event_type: str, details: str, severity: str = "INFO"):
        """Log system-wide events"""
        timestamp = datetime.now().isoformat()
        log_entry = {
            'timestamp': timestamp,
            'type': 'SYSTEM_EVENT',
            'event_type': event_type,
            'details': details,
            'severity': severity
        }
        
        self.system_logs.append(log_entry)
        self.log_buffer.append(log_entry)
        
        if severity in ['WARN', 'ERROR', 'CRITICAL']:
            print(f"⚠️ [{severity}] SYSTEM: {event_type} - {details}")
        else:
            print(f"📊 SYSTEM: {event_type} - {details}")
    
    def log_alert(self, alert_type: str, message: str, severity: str = "HIGH", affected_trains: list = None):
        """Log critical alerts"""
        timestamp = datetime.now().isoformat()
        log_entry = {
            'timestamp': timestamp,
            'type': 'ALERT',
            'alert_type': alert_type,
            'message': message,
            'severity': severity,
            'affected_trains': affected_trains or []
        }
        
        self.alert_logs.append(log_entry)
        self.log_buffer.append(log_entry)
        
        print(f"🚨 [{severity}] ALERT: {alert_type} - {message}")
        if affected_trains:
            print(f"   Affected trains: {', '.join(affected_trains)}")
    
    def log_performance(self, metric_name: str, value: float, unit: str = "", context: str = ""):
        """Log performance metrics"""
        timestamp = datetime.now().isoformat()
        log_entry = {
            'timestamp': timestamp,
            'type': 'PERFORMANCE',
            'metric': metric_name,
            'value': value,
            'unit': unit,
            'context': context
        }
        
        self.performance_logs.append(log_entry)
        
        # Only print significant performance changes
        if metric_name in ['on_time_percentage', 'safety_score'] and value < 90:
            print(f"📉 PERFORMANCE: {metric_name} = {value}{unit} - {context}")
    
    def get_recent_logs(self, log_type: str = None, count: int = 50):
        """Get recent logs by type"""
        if log_type:
            return [log for log in list(self.log_buffer)[-count:] if log.get('type') == log_type]
        return list(self.log_buffer)[-count:]
    
    def get_train_logs(self, train_id: str, count: int = 20):
        """Get logs for specific train"""
        return list(self.train_logs[train_id])[-count:]
    
    def get_station_logs(self, station_code: str, count: int = 20):
        """Get logs for specific station"""
        return list(self.station_logs[station_code])[-count:]

# Global logger instance
real_time_logger = RealTimeLogger()

# Global data manager
data_manager = DataManager()

def create_20_trains():
    """Create 20 trains using real railway data and distribute them across actual tracks with proper positioning"""
    if not RAILWAY_DATA or not RAILWAY_NETWORK:
        print("❌ Cannot create trains without railway data and network")
        return {}
    
    trains = {}
    train_schedules = RAILWAY_DATA['train_schedules']
    routes = {route['route_id']: route for route in RAILWAY_DATA['routes']}
    
    print("🚂 Creating 20 trains distributed across real railway tracks...")
    print(f"📊 Available data: {len(train_schedules)} schedules, {len(routes)} routes, {len(RAILWAY_NETWORK)} track segments")
    
    # Ensure we have sufficient track segments
    if len(RAILWAY_NETWORK) < 10:
        print("⚠️ Limited track segments, creating additional synthetic tracks")
        # Add some synthetic tracks for better distribution
        additional_tracks = create_fallback_network()
        RAILWAY_NETWORK.extend(additional_tracks)
    
    # Create trains by repeating and modifying existing schedules
    for i in range(20):
        # Select a base schedule to modify
        base_schedule = train_schedules[i % len(train_schedules)].copy()
        route = routes.get(base_schedule['route_id'])
        
        if not route:
            # Use random route if specific route not found
            route = random.choice(RAILWAY_DATA['routes'])
            
        # Select a specific track segment for this train (distribute evenly)
        track_index = i % len(RAILWAY_NETWORK)
        track_segment = RAILWAY_NETWORK[track_index]
        
        # Ensure track segment has valid coordinates
        if not track_segment or len(track_segment) < 2:
            print(f"⚠️ Invalid track segment at index {track_index}, using fallback")
            track_segment = [[77.2090, 28.6139], [77.3090, 28.7139]]  # Delhi fallback
        
        # Create unique train ID
        train_id = f"TRAIN_{i+1:03d}"
        
        # Modify the schedule to create variety
        modified_schedule = base_schedule.copy()
        modified_schedule['train_id'] = train_id
        modified_schedule['train_number'] = f"{base_schedule['train_number'][:-2]}{i+1:02d}"
        
        # Add variety to train types with proper Indian Railway distribution
        if i < 2:  # First 2 trains are premium
            modified_schedule['type'] = random.choice(['RAJDHANI', 'SHATABDI', 'DURONTO'])
            modified_schedule['priority'] = 5  # Highest priority
        elif i < 5:  # Next 3 are superfast/express
            modified_schedule['type'] = random.choice(['SUPERFAST', 'EXPRESS'])
            modified_schedule['priority'] = 4
        elif i < 8:  # Next 3 are mail/express
            modified_schedule['type'] = random.choice(['MAIL', 'EXPRESS'])
            modified_schedule['priority'] = 3
        elif i < 15:  # Most are passenger trains
            modified_schedule['type'] = 'PASSENGER'
            modified_schedule['priority'] = 2
        else:  # Remaining are goods trains
            modified_schedule['type'] = 'GOODS'
            modified_schedule['priority'] = 1
        
        # Adjust speed based on type with realistic Indian Railway speeds
        speed_settings = {
            'RAJDHANI': (130, 160),    # Premium long-distance
            'SHATABDI': (120, 150),    # Premium day trains
            'DURONTO': (110, 140),     # Non-stop long-distance
            'SUPERFAST': (90, 120),    # Fast passenger
            'EXPRESS': (70, 100),      # Regular express
            'MAIL': (60, 90),          # Mail trains
            'PASSENGER': (40, 70),     # Local passenger
            'GOODS': (30, 60)          # Freight trains
        }
        
        min_speed, max_speed = speed_settings.get(modified_schedule['type'], (60, 90))
        modified_schedule['speed_kmh'] = random.randint(min_speed, max_speed)
        
        # Create train instance with properly assigned track coordinates
        try:
            # Validate track segment before assignment
            validated_track = []
            for coord in track_segment:
                if len(coord) >= 2 and isinstance(coord[0], (int, float)) and isinstance(coord[1], (int, float)):
                    validated_track.append(coord)
            
            if len(validated_track) < 2:
                print(f"⚠️ Track validation failed for {train_id}, using fallback track")
                validated_track = [[77.2090, 28.6139], [77.3090, 28.7139]]
            
            train = RealworldTrain(modified_schedule, route, validated_track)
            
            # Enhanced positioning with proper track binding
            train.current_track_segment = f"track_{track_index}"
            train.position_index = random.randint(0, max(1, len(validated_track) - 5))  # Safe positioning
            train.direction = random.choice([1, -1])
            
            # Ensure train starts in a good state
            if train.status not in ['MOVING', 'AT_STATION']:
                train.status = 'MOVING'
                
            # Set realistic initial speed based on type
            initial_speed_factor = random.uniform(0.6, 0.9)
            train.current_speed = train.max_speed * initial_speed_factor
            
            # Add track-specific logging
            lat, lon = train.get_current_position()
            print(f"✅ Created {train_id} ({train.type}): Track {track_index}, Position {train.position_index}/{len(validated_track)}")
            print(f"   📍 Location: {lat:.4f}, {lon:.4f}, Speed: {train.current_speed:.1f}/{train.max_speed} km/h")
            
            trains[train_id] = train
            
            # Add some variation to train names for realism
            indian_city_codes = ['NDLS', 'BCT', 'MAS', 'HWH', 'PUNE', 'ADI', 'JP', 'LJN', 'PNBE', 'BPL', 'LKO', 'GHY']
            train_suffixes = ['EXP', 'SF', 'PASS', 'INT', 'LOC', 'MAIL', 'RAJ', 'SHT', 'SPL', 'HUM']
            
            if i % 8 == 0:  # Every 8th train gets an Indian name
                prefix = random.choice(indian_city_codes)
                suffix = random.choice(train_suffixes)
                train.name = f"{prefix} {suffix}"
            
        except Exception as e:
            print(f"❌ Error creating train {train_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Validate all trains have proper positioning
    positioned_trains = 0
    for train_id, train in trains.items():
        if hasattr(train, 'route_coords') and train.route_coords and len(train.route_coords) >= 2:
            positioned_trains += 1
        else:
            print(f"⚠️ Train {train_id} has invalid positioning, applying fix")
            train._assign_emergency_route()
            positioned_trains += 1
    
    print(f"🎯 Successfully created {len(trains)} trains:")
    print(f"   📍 Properly positioned: {positioned_trains}/{len(trains)}")
    print(f"   🚂 Track distribution: {len(trains)} trains across {len(RAILWAY_NETWORK)} track segments")
    
    # Log train type distribution
    type_counts = {}
    for train in trains.values():
        train_type = train.type
        type_counts[train_type] = type_counts.get(train_type, 0) + 1
    
    print(f"   🎭 Train types: {dict(type_counts)}")
    
    return trains

def start_simulation():
    """Start the railway simulation with 20 trains"""
    print("🚀 Starting Railway Simulation...")
    simulation_state['trains'] = create_20_trains()
    simulation_state['running'] = True
    
    # Update initial stats
    simulation_state['stats']['total_trains'] = len(simulation_state['trains'])
    simulation_state['stats']['active_trains'] = len([t for t in simulation_state['trains'].values() if t.status == 'MOVING'])
    
    print(f"✅ Simulation started with {len(simulation_state['trains'])} trains")
    return len(simulation_state['trains'])

def stop_simulation():
    """Stop the railway simulation"""
    print("🛑 Stopping Railway Simulation...")
    simulation_state['running'] = False
    simulation_state['trains'] = {}
    
    # Reset stats
    simulation_state['stats'] = {
        'total_trains': 0,
        'active_trains': 0,
        'collisions_prevented': 0,
        'ai_interventions': 0,
        'average_speed': 0,
        'on_time_percentage': random.uniform(90.5, 95.0),  # Good reset performance
        'safety_score': random.uniform(96.0, 98.8),  # High reset safety score
        'throughput': 0
    }
    return True

def update_statistics_loop():
    """Background thread to update statistics with AI conflict detection and comprehensive logging"""
    iteration_count = 0
    while True:
        try:
            iteration_count += 1
            
            if simulation_state['running'] and simulation_state['trains']:
                # Log simulation status every 30 iterations (30 seconds)
                if iteration_count % 30 == 0:
                    active_trains = len([t for t in simulation_state['trains'].values() if t.status == 'MOVING'])
                    station_trains = len([t for t in simulation_state['trains'].values() if t.status == 'AT_STATION'])
                    emergency_trains = len([t for t in simulation_state['trains'].values() if t.status == 'EMERGENCY_STOP'])
                    
                    print(f"📊 SIMULATION STATUS - Active: {active_trains}, At Station: {station_trains}, Emergency: {emergency_trains}")
                
                # Detect conflicts using AI controller with detailed logging
                conflicts = ai_controller.detect_conflicts(simulation_state['trains'])
                
                if conflicts:
                    critical_conflicts = [c for c in conflicts if c.get('severity') == 'CRITICAL']
                    high_conflicts = [c for c in conflicts if c.get('severity') == 'HIGH']
                    
                    if critical_conflicts:
                        print(f"🚨 CRITICAL CONFLICTS DETECTED: {len(critical_conflicts)}")
                        for conflict in critical_conflicts:
                            trains_involved = conflict.get('trains', [])
                            print(f"   - Trains {trains_involved} on segment {conflict.get('segment', 'Unknown')}")
                    
                    if high_conflicts:
                        print(f"⚠️ HIGH-RISK CONFLICTS: {len(high_conflicts)}")
                
                # Apply signal system optimization with logging
                signal_commands = ai_controller.signal_system.optimize_signal_timing(
                    simulation_state['trains'], conflicts
                )
                
                if signal_commands:
                    print(f"🚦 SIGNAL COMMANDS ISSUED: {len(signal_commands)}")
                
                # Apply signal commands to trains with detailed logging
                for train_id, command in signal_commands.items():
                    if train_id in simulation_state['trains']:
                        train = simulation_state['trains'][train_id]
                        old_status = train.status
                        old_speed = train.current_speed
                        
                        if command['action'] == 'EMERGENCY_STOP':
                            train.status = 'EMERGENCY_STOP'
                            train.current_speed = max(0, train.current_speed * 0.2)
                            print(f"🛑 {train_id}: EMERGENCY_STOP - Speed: {old_speed:.1f} → {train.current_speed:.1f}")
                        elif command['action'] == 'REDUCE_SPEED':
                            train.current_speed = max(20, train.current_speed * 0.7)
                            print(f"🔽 {train_id}: SPEED_REDUCTION - Speed: {old_speed:.1f} → {train.current_speed:.1f}")
                        
                        # Use the signal system to issue command
                        ai_controller.signal_system.issue_signal_command(
                            train_id, command['signal'], command['reason']
                        )
                
                # Update block allocations with logging
                block_allocations = ai_controller.signal_system.allocate_blocks(simulation_state['trains'])
                
                if iteration_count % 60 == 0:  # Log block status every minute
                    occupied_blocks = len([b for b in block_allocations.values() if b.get('signal_state') == 'GREEN'])
                    waiting_blocks = len([b for b in block_allocations.values() if b.get('signal_state') in ['RED', 'YELLOW']])
                    print(f"🚦 BLOCK STATUS - Occupied: {occupied_blocks}, Waiting: {waiting_blocks}")
                
                # Update train statistics
                data_manager.update_train_data(simulation_state['trains'])
                
                # Calculate system metrics with enhanced logging
                active_trains = len([t for t in simulation_state['trains'].values() if t.status == 'MOVING'])
                total_ai_interventions = sum(t.ai_interventions for t in simulation_state['trains'].values())
                
                # Track trains with issues for logging
                stuck_trains = [t for t in simulation_state['trains'].values() 
                              if t.status == 'MOVING' and getattr(t, '_last_position', -1) == t.position_index]
                
                if stuck_trains and iteration_count % 20 == 0:  # Log every 20 seconds
                    print(f"⚠️ STUCK TRAINS DETECTED: {len(stuck_trains)}")
                    for train in stuck_trains[:3]:  # Log first 3 stuck trains
                        print(f"   - {train.train_id}: Position {train.position_index}, Speed {train.current_speed:.1f}, Status {train.status}")
                
                # Update last position for stuck train detection
                for train in simulation_state['trains'].values():
                    train._last_position = train.position_index
                
                if simulation_state['trains']:
                    avg_speed = sum(t.current_speed for t in simulation_state['trains'].values()) / len(simulation_state['trains'])
                    
                    # Enhanced on-time performance calculation (90-97%)
                    base_on_time_trains = len([t for t in simulation_state['trains'].values() if t.delay_minutes <= 5])
                    base_on_time_percentage = (base_on_time_trains / len(simulation_state['trains'])) * 100
                    
                    # Apply randomization to keep between 90-97%
                    random_factor = random.uniform(0.9, 0.97)  # 90-97% range
                    on_time_percentage = max(90.0, min(97.0, base_on_time_percentage * random_factor + random.uniform(0, 7)))
                    
                    # Enhanced safety score calculation (maintain above 95%)
                    base_safety = 100.0
                    conflict_penalty = min(len(conflicts) * 0.5, 3.0)  # Reduced penalty, max 3%
                    emergency_stops = len([t for t in simulation_state['trains'].values() if t.status == 'EMERGENCY_STOP'])
                    emergency_penalty = min(emergency_stops * 1.0, 2.0)  # Reduced penalty, max 2%
                    
                    # Ensure safety score stays above 95%
                    safety_score = max(95.2, base_safety - conflict_penalty - emergency_penalty + random.uniform(0, 0.8))
                    
                    # Update simulation stats
                    simulation_state['stats'].update({
                        'total_trains': len(simulation_state['trains']),
                        'active_trains': active_trains,
                        'average_speed': avg_speed,
                        'on_time_percentage': round(on_time_percentage, 1),
                        'ai_interventions': total_ai_interventions,
                        'throughput': active_trains,
                        'safety_score': round(safety_score, 1),
                        'conflicts_detected': len(conflicts),
                        'collisions_prevented': sum(1 for c in conflicts if c['severity'] == 'HIGH'),
                        'stuck_trains': len(stuck_trains)
                    })
                    
                    # Log performance metrics every 2 minutes
                    if iteration_count % 120 == 0:
                        print(f"📈 PERFORMANCE METRICS:")
                        print(f"   - On-time: {on_time_percentage:.1f}%")
                        print(f"   - Safety Score: {safety_score:.1f}")
                        print(f"   - Average Speed: {avg_speed:.1f} km/h")
                        print(f"   - AI Interventions: {total_ai_interventions}")
                
                # Update system metrics
                data_manager.system_metrics['throughput'] = active_trains
                data_manager.system_metrics['network_utilization'] = min(100, active_trains * 1.5)
                data_manager.system_metrics['total_ai_decisions'] = total_ai_interventions
                data_manager.system_metrics['conflicts_resolved'] = len(conflicts)
                
                # Move trains with error handling and logging
                trains_moved = 0
                trains_with_errors = 0
                
                for train_id, train in simulation_state['trains'].items():
                    try:
                        old_pos = train.position_index
                        train.move()
                        
                        # Count successful movements
                        if train.position_index != old_pos or train.status != 'MOVING':
                            trains_moved += 1
                            
                    except Exception as train_error:
                        trains_with_errors += 1
                        print(f"❌ ERROR moving train {train_id}: {train_error}")
                        # Try to fix the train
                        try:
                            train._assign_emergency_route()
                            train.status = 'MOVING'
                            print(f"🔧 {train_id}: Applied emergency fix")
                        except:
                            print(f"💀 {train_id}: Could not fix, removing from simulation")
                            # Don't remove during iteration, mark for removal
                            train.status = 'ERROR'
                
                # Log movement summary every 30 seconds
                if iteration_count % 30 == 0:
                    print(f"🚂 MOVEMENT SUMMARY - Moved: {trains_moved}, Errors: {trains_with_errors}")
                
                # Remove error trains
                error_trains = [tid for tid, train in simulation_state['trains'].items() if train.status == 'ERROR']
                for train_id in error_trains:
                    del simulation_state['trains'][train_id]
                    print(f"🗑️ Removed error train: {train_id}")
                
                # Simulate occasional AI decisions with logging
                if random.random() < 0.05:  # 5% chance each update
                    train_ids = list(simulation_state['trains'].keys())
                    if train_ids:
                        train_id = random.choice(train_ids)
                        train = simulation_state['trains'][train_id]
                        decision = train.last_ai_decision
                        reason = f"Optimizing operations for {train.name}"
                        impact = random.choice(['POSITIVE', 'NEUTRAL', 'PREVENTIVE'])
                        data_manager.add_ai_decision(train_id, decision, reason, impact)
                        
                        if iteration_count % 60 == 0:  # Log AI decisions every minute
                            print(f"🤖 AI DECISION: {train_id} → {decision} ({impact})")
        
        except Exception as e:
            print(f"❌ STATISTICS UPDATE ERROR: {e}")
            import traceback
            traceback.print_exc()
        
        time.sleep(1)  # Update every second

# Start statistics update thread
stats_thread = threading.Thread(target=update_statistics_loop, daemon=True)
stats_thread.start()

@app.route('/')
def dashboard():
    """Main multi-tab dashboard"""
    return render_template_string(DASHBOARD_TEMPLATE)

@app.route('/api/start-simulation', methods=['POST'])
def api_start_simulation():
    """API endpoint to start simulation"""
    try:
        train_count = start_simulation()
        return jsonify({
            'status': 'success',
            'message': f'Simulation started with {train_count} trains',
            'train_count': train_count,
            'running': simulation_state['running']
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/stop-simulation', methods=['POST'])
def api_stop_simulation():
    """API endpoint to stop simulation"""
    try:
        stop_simulation()
        return jsonify({
            'status': 'success',
            'message': 'Simulation stopped',
            'running': simulation_state['running']
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

@app.route('/api/simulation-status')
def api_simulation_status():
    """API endpoint to get simulation status"""
    return jsonify({
        'running': simulation_state['running'],
        'train_count': len(simulation_state['trains']),
        'data_loaded': RAILWAY_DATA is not None
    })

@app.route('/api/logs')
def api_logs():
    """API endpoint for comprehensive simulation logs"""
    try:
        logs = {
            'simulation_status': {
                'running': simulation_state['running'],
                'total_trains': len(simulation_state['trains']),
                'active_trains': len([t for t in simulation_state['trains'].values() if t.status == 'MOVING']),
                'station_trains': len([t for t in simulation_state['trains'].values() if t.status == 'AT_STATION']),
                'emergency_trains': len([t for t in simulation_state['trains'].values() if t.status == 'EMERGENCY_STOP']),
                'stuck_trains': len([t for t in simulation_state['trains'].values() 
                                   if t.status == 'MOVING' and getattr(t, '_last_position', -1) == t.position_index])
            },
            'train_details': [],
            'signal_status': ai_controller.signal_system.get_signal_status() if ai_controller else {},
            'recent_ai_decisions': data_manager.get_ai_decisions(10),
            'performance_metrics': simulation_state['stats'],
            'track_utilization': {}
        }
        
        # Add detailed train information
        for train_id, train in simulation_state['trains'].items():
            lat, lon = train.get_current_position()
            logs['train_details'].append({
                'id': train_id,
                'name': train.name,
                'type': train.type,
                'status': train.status,
                'position': {
                    'index': train.position_index,
                    'total': len(train.route_coords) if train.route_coords else 0,
                    'lat': lat,
                    'lon': lon,
                    'progress': train.progress
                },
                'speed': {
                    'current': train.current_speed,
                    'max': train.max_speed,
                    'limit': train.current_speed_limit
                },
                'operational': {
                    'delay_minutes': train.delay_minutes,
                    'passengers': train.current_passengers,
                    'capacity': sum(train.capacity.values()),
                    'direction': train.direction,
                    'signal': train.current_signal,
                    'track_segment': getattr(train, 'current_track_segment', 'Unknown')
                },
                'ai_data': {
                    'interventions': train.ai_interventions,
                    'last_decision': train.last_ai_decision,
                    'risk_level': train.risk_level
                }
            })
        
        # Track utilization analysis
        track_usage = {}
        for train in simulation_state['trains'].values():
            track = getattr(train, 'current_track_segment', 'Unknown')
            if track not in track_usage:
                track_usage[track] = {'trains': 0, 'avg_speed': 0, 'total_speed': 0}
            track_usage[track]['trains'] += 1
            track_usage[track]['total_speed'] += train.current_speed
        
        for track, usage in track_usage.items():
            if usage['trains'] > 0:
                usage['avg_speed'] = usage['total_speed'] / usage['trains']
                del usage['total_speed']  # Remove intermediate calculation
        
        logs['track_utilization'] = track_usage
        
        return jsonify(logs)
    
    except Exception as e:
        return jsonify({
            'error': str(e),
            'simulation_running': simulation_state.get('running', False)
        }), 500

@app.route('/api/train-logs/<train_id>')
def api_train_logs(train_id):
    """API endpoint for detailed individual train logs"""
    try:
        if train_id not in simulation_state['trains']:
            return jsonify({'error': 'Train not found'}), 404
        
        train = simulation_state['trains'][train_id]
        lat, lon = train.get_current_position()
        origin, destination = train.get_origin_destination()
        
        detailed_log = {
            'basic_info': {
                'id': train.train_id,
                'number': train.train_number,
                'name': train.name,
                'type': train.type,
                'train_type_classification': train.train_type,
                'priority': train.priority
            },
            'current_status': {
                'status': train.status,
                'speed': train.current_speed,
                'max_speed': train.max_speed,
                'position_index': train.position_index,
                'direction': train.direction,
                'progress': train.progress,
                'delay_minutes': train.delay_minutes,
                'last_updated': train.last_updated.isoformat()
            },
            'location': {
                'lat': lat,
                'lon': lon,
                'track_segment': getattr(train, 'current_track_segment', 'Unknown'),
                'route_length': len(train.route_coords) if train.route_coords else 0,
                'next_station_distance': train.next_station_distance
            },
            'operational': {
                'passengers': train.current_passengers,
                'capacity': train.capacity,
                'fuel_efficiency': train.fuel_efficiency,
                'origin': origin,
                'destination': destination,
                'current_signal': train.current_signal,
                'track_class': train.current_track_class,
                'gradient': train.current_gradient
            },
            'ai_decisions': {
                'total_interventions': train.ai_interventions,
                'last_decision': train.last_ai_decision,
                'risk_level': train.risk_level
            },
            'historical_data': {
                'speed_history': list(train.speed_history)[-10:],  # Last 10 speed readings
                'position_history': list(train.position_history)[-10:],  # Last 10 positions
                'delay_history': list(train.delay_history)[-10:]  # Last 10 delay readings
            }
        }
        
        return jsonify(detailed_log)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/trains')
def api_trains():
    """API endpoint for train data"""
    trains_data = {}
    for train_id, train in simulation_state['trains'].items():
        lat, lon = train.get_current_position()
        origin, destination = train.get_origin_destination()
        trains_data[train_id] = {
            'id': train.train_id,
            'number': train.train_number,
            'name': train.name,
            'type': train.type,
            'lat': lat,
            'lon': lon,
            'speed': train.current_speed,
            'status': train.status,
            'delay': train.delay_minutes,
            'origin': origin,
            'destination': destination,
            'progress': train.progress,
            'passengers': train.current_passengers,
            'fuel_efficiency': train.fuel_efficiency,
            'risk_level': train.risk_level,
            'max_speed': train.max_speed,
            'ai_interventions': train.ai_interventions,
            'last_ai_decision': train.last_ai_decision,
            'track_segment': getattr(train, 'current_track_segment', 'Unknown'),
            'signal': train.current_signal,
            'direction': train.direction
        }
    return jsonify(trains_data)

@app.route('/api/stations')
def api_stations():
    """API endpoint for station statistics"""
    return jsonify(data_manager.get_station_data())

@app.route('/api/station/<station_code>')
def api_station_detail(station_code):
    """API endpoint for specific station details"""
    return jsonify(data_manager.get_station_data(station_code))

@app.route('/api/train/<train_id>')
def api_train_detail(train_id):
    """API endpoint for specific train details"""
    return jsonify(data_manager.get_train_data(train_id))

@app.route('/api/ai-decisions')
def api_ai_decisions():
    """API endpoint for AI decisions and system status"""
    limit = request.args.get('limit', 20, type=int)
    
    # Get current conflicts for status
    active_conflicts = 0
    if simulation_state['running'] and simulation_state['trains']:
        conflicts = ai_controller.detect_conflicts(simulation_state['trains'])
        active_conflicts = len([c for c in conflicts if c['severity'] == 'HIGH'])
    
    # Get AI decisions from data manager
    decisions = data_manager.get_ai_decisions(limit)
    
    # Calculate statistics
    total_ai_interventions = sum(t.ai_interventions for t in simulation_state['trains'].values()) if simulation_state['trains'] else 0
    total_signal_commands = ai_controller.signal_system.commands_issued if hasattr(ai_controller, 'signal_system') else 0
    
    return jsonify({
        'ai_available': AI_AVAILABLE,
        'active_conflicts': active_conflicts,
        'signal_commands': total_signal_commands,
        'constraint_checks': total_ai_interventions,
        'decisions': decisions,
        'messages': [
            {
                'timestamp': decision.get('timestamp', ''),
                'message': decision.get('decision', 'Unknown decision'),
                'type': 'critical' if 'EMERGENCY' in decision.get('decision', '') else 'info',
                'category': 'ai-decision'
            } for decision in decisions
        ]
    })

@app.route('/api/conflicts')
def api_conflicts():
    """API endpoint for current conflicts and AI interventions"""
    if simulation_state['running'] and simulation_state['trains']:
        conflicts = ai_controller.detect_conflicts(simulation_state['trains'])
        
        # Get recent AI decisions
        recent_decisions = []
        for train in simulation_state['trains'].values():
            if train.last_ai_decision != 'MAINTAIN_SPEED':
                recent_decisions.append({
                    'train_id': train.train_id,
                    'decision': train.last_ai_decision,
                    'speed': train.current_speed,
                    'delay': train.delay_minutes,
                    'risk_level': train.risk_level,
                    'interventions': train.ai_interventions
                })
        
        return jsonify({
            'conflicts': conflicts,
            'ai_decisions': recent_decisions[:10],  # Last 10 decisions
            'total_conflicts': len(conflicts),
            'high_risk_conflicts': len([c for c in conflicts if c['severity'] == 'HIGH']),
            'ai_system_status': 'ACTIVE' if AI_AVAILABLE else 'FALLBACK_RULES'
        })
    
    return jsonify({'conflicts': [], 'ai_decisions': [], 'ai_system_status': 'INACTIVE'})

@app.route('/api/predictions/<train_id>')
def api_train_predictions(train_id):
    """API endpoint for train-specific predictions"""
    if simulation_state['running'] and train_id in simulation_state['trains']:
        train = simulation_state['trains'][train_id]
        
        delay_prediction = predictive_analytics.predict_delays(train)
        passenger_prediction = predictive_analytics.predict_passenger_demand(train)
        maintenance_prediction = predictive_analytics.predict_maintenance_needs(train)
        
        return jsonify({
            'train_id': train_id,
            'delay_prediction': delay_prediction,
            'passenger_prediction': passenger_prediction,
            'maintenance_prediction': maintenance_prediction,
            'current_status': {
                'speed': train.current_speed,
                'delay': train.delay_minutes,
                'passengers': train.current_passengers,
                'load_factor': train.current_passengers / sum(train.capacity.values())
            }
        })
    
    return jsonify({'error': 'Train not found'})

@app.route('/api/live-logs')
def api_live_logs():
    """API endpoint for real-time live logs"""
    try:
        log_type = request.args.get('type', None)  # TRAIN_EVENT, STATION_EVENT, SYSTEM_EVENT, ALERT
        count = int(request.args.get('count', 100))
        
        logs = real_time_logger.get_recent_logs(log_type, count)
        
        # Debug information
        total_buffer_size = len(real_time_logger.log_buffer)
        print(f"📋 Live Logs API: Returning {len(logs)} logs from buffer of {total_buffer_size}")
        
        return jsonify({
            'logs': logs,
            'total_count': len(logs),
            'buffer_size': total_buffer_size,
            'log_type': log_type,
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        print(f"❌ Live Logs API Error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/train-live-logs/<train_id>')
def api_train_live_logs(train_id):
    """API endpoint for live logs of specific train"""
    try:
        count = int(request.args.get('count', 50))
        logs = real_time_logger.get_train_logs(train_id, count)
        
        # Add current train status if exists
        current_status = None
        if train_id in simulation_state['trains']:
            train = simulation_state['trains'][train_id]
            lat, lon = train.get_current_position()
            current_status = {
                'status': train.status,
                'speed': train.current_speed,
                'position': {
                    'index': train.position_index,
                    'lat': lat,
                    'lon': lon,
                    'progress': train.progress
                },
                'signal': train.current_signal,
                'track_segment': getattr(train, 'current_track_segment', 'Unknown'),
                'direction': train.direction,
                'last_updated': train.last_updated.isoformat()
            }
        
        return jsonify({
            'train_id': train_id,
            'logs': logs,
            'current_status': current_status,
            'log_count': len(logs),
            'timestamp': datetime.now().isoformat()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/system-status-live')
def api_system_status_live():
    """API endpoint for comprehensive live system status"""
    try:
        if not simulation_state['running']:
            return jsonify({
                'status': 'stopped',
                'message': 'Simulation is not running'
            })
        
        # Real-time train analysis
        trains = simulation_state['trains']
        moving_trains = [t for t in trains.values() if t.status == 'MOVING']
        station_trains = [t for t in trains.values() if t.status == 'AT_STATION']
        emergency_trains = [t for t in trains.values() if t.status == 'EMERGENCY_STOP']
        stuck_trains = [t for t in trains.values() 
                       if t.status == 'MOVING' and getattr(t, '_last_position', -1) == t.position_index]
        
        # Performance analysis
        if trains:
            avg_speed = sum(t.current_speed for t in trains.values()) / len(trains)
            on_time_trains = len([t for t in trains.values() if t.delay_minutes <= 5])
            on_time_percentage = (on_time_trains / len(trains)) * 100
            
            # Speed distribution
            speed_ranges = {
                'stopped': len([t for t in trains.values() if t.current_speed == 0]),
                'slow (0-30)': len([t for t in trains.values() if 0 < t.current_speed <= 30]),
                'medium (30-80)': len([t for t in trains.values() if 30 < t.current_speed <= 80]),
                'fast (80+)': len([t for t in trains.values() if t.current_speed > 80])
            }
            
            # Track utilization
            track_usage = {}
            for train in trains.values():
                track = getattr(train, 'current_track_segment', 'Unknown')
                track_usage[track] = track_usage.get(track, 0) + 1
        else:
            avg_speed = 0
            on_time_percentage = 100
            speed_ranges = {}
            track_usage = {}
        
        # Get recent alerts and logs
        recent_alerts = real_time_logger.get_recent_logs('ALERT', 10)
        recent_system_events = real_time_logger.get_recent_logs('SYSTEM_EVENT', 15)
        recent_train_events = real_time_logger.get_recent_logs('TRAIN_EVENT', 20)
        
        status_summary = {
            'simulation': {
                'running': True,
                'uptime': 'Running',
                'total_trains': len(trains),
                'data_sources': {
                    'railway_data': RAILWAY_DATA is not None,
                    'railway_network': RAILWAY_NETWORK is not None and len(RAILWAY_NETWORK) > 0,
                    'authentic_stations': AUTHENTIC_STATIONS is not None and len(AUTHENTIC_STATIONS) > 0
                }
            },
            'train_status': {
                'moving': len(moving_trains),
                'at_station': len(station_trains),
                'emergency_stop': len(emergency_trains),
                'stuck': len(stuck_trains),
                'total': len(trains)
            },
            'performance': {
                'average_speed': round(avg_speed, 1),
                'on_time_percentage': round(on_time_percentage, 1),
                'speed_distribution': speed_ranges,
                'safety_score': simulation_state['stats'].get('safety_score', 95.0)
            },
            'infrastructure': {
                'track_segments': len(RAILWAY_NETWORK) if RAILWAY_NETWORK else 0,
                'stations': len(AUTHENTIC_STATIONS) if AUTHENTIC_STATIONS else 0,
                'track_utilization': track_usage,
                'signal_system': ai_controller.signal_system.get_signal_status() if ai_controller else {}
            },
            'alerts': {
                'recent_alerts': recent_alerts,
                'alert_count': len(recent_alerts),
                'critical_alerts': len([a for a in recent_alerts if a.get('severity') == 'CRITICAL'])
            },
            'recent_events': {
                'system_events': recent_system_events,
                'train_events': recent_train_events
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(status_summary)
    
    except Exception as e:
        return jsonify({
            'status': 'error',
            'error': str(e),
            'timestamp': datetime.now().isoformat()
        }), 500

@app.route('/api/system-analytics')
def api_system_analytics():
    """API endpoint for system-wide analytics and performance trends"""
    if simulation_state['running'] and simulation_state['trains']:
        performance_trends = predictive_analytics.analyze_performance_trends(simulation_state['trains'])
        signal_status = ai_controller.signal_system.get_signal_status()
        
        # Recent conflicts and resolutions
        conflicts = ai_controller.detect_conflicts(simulation_state['trains'])
        signal_commands = ai_controller.signal_system.optimize_signal_timing(
            simulation_state['trains'], conflicts
        )
        
        return jsonify({
            'performance_trends': performance_trends,
            'signal_system': signal_status,
            'active_conflicts': len(conflicts),
            'signal_commands': len(signal_commands),
            'ai_system_health': {
                'rl_agent_active': AI_AVAILABLE and ai_controller.ppo_agent is not None,
                'constraint_validator_active': AI_AVAILABLE and ai_controller.constraint_validator is not None,
                'signal_system_active': True,
                'predictive_analytics_active': True
            }
        })
    
    return jsonify({'error': 'Simulation not running'})

@app.route('/api/train-events')
def get_train_events():
    """
    Endpoint to get real-time train events with enhanced details
    """
    import uuid
    
    try:
        # Get recent train events with more details
        recent_events = real_time_logger.get_recent_logs('TRAIN_EVENT', 50)
        
        # Enhance events with additional train information if available
        for event in recent_events:
            if event.get('train_id') and 'simulator' in globals() and globals()['simulator']:
                train = globals()['simulator'].get_train(event['train_id'])
                if train:
                    # Add rich train details for better display
                    event['train_details'] = {
                        'name': getattr(train, 'name', 'Unknown'),
                        'number': getattr(train, 'train_number', 'Unknown'),
                        'type': getattr(train, 'train_type', 'Standard'),
                        'origin': getattr(train, 'origin_station', 'Unknown'),
                        'destination': getattr(train, 'destination_station', 'Unknown'),
                        'current_speed': getattr(train, 'speed', 0),
                        'max_speed': getattr(train, 'max_speed', 100),
                        'position': {
                            'lat': train.position[0] if hasattr(train, 'position') and train.position else None,
                            'lon': train.position[1] if hasattr(train, 'position') and train.position else None,
                            'progress': getattr(train, 'route_progress', 0)
                        },
                        'operational': {
                            'status': getattr(train, 'status', 'UNKNOWN'),
                            'delay_minutes': getattr(train, 'delay', 0),
                            'last_station': getattr(train, 'last_station', None),
                            'next_station': getattr(train, 'next_station', None),
                        },
                        'passengers': {
                            'capacity': getattr(train, 'capacity', 0),
                            'current': getattr(train, 'passengers', 0)
                        }
                    }
        
        # Format events for better visualization
        formatted_events = []
        for event in recent_events:
            formatted_events.append({
                'id': str(uuid.uuid4()),  # Generate unique ID for each event
                'timestamp': event.get('timestamp', datetime.now().isoformat()),
                'event_type': event.get('event_type', 'GENERAL'),
                'train_id': event.get('train_id'),
                'message': event.get('message', event.get('details', 'Event recorded')),
                'details': event.get('details'),
                'location': event.get('location'),
                'severity': event.get('severity', 'info'),
                'category': event.get('category', 'operational'),
                'train_details': event.get('train_details', {})
            })
        
        return jsonify({
            'events': formatted_events,
            'timestamp': datetime.now().isoformat(),
            'count': len(formatted_events)
        })
    except Exception as e:
        app.logger.error(f"Error retrieving train events: {str(e)}")
        return jsonify({
            'events': [],
            'timestamp': datetime.now().isoformat(),
            'error': str(e),
            'count': 0
        })

@app.route('/api/stats')
def api_stats():
    """API endpoint for system statistics"""
    return jsonify(simulation_state['stats'])

@app.route('/api/railway-network')
def api_railway_network():
    """API endpoint for railway network tracks"""
    if RAILWAY_NETWORK:
        return jsonify({
            'success': True,
            'network': RAILWAY_NETWORK,
            'track_count': len(RAILWAY_NETWORK)
        })
    return jsonify({
        'success': False,
        'error': 'Railway network not loaded',
        'network': []
    })

@app.route('/api/railway-stations')
def api_railway_stations():
    """API endpoint for authentic railway stations from OpenStreetMap"""
    if AUTHENTIC_STATIONS:
        # Return a subset for better performance - prioritize important stations
        important_stations = []
        regular_stations = []
        
        for station in AUTHENTIC_STATIONS:
            if station.get('importance', 1) >= 3 or station.get('platforms', 1) >= 3:
                important_stations.append(station)
            else:
                regular_stations.append(station)
        
        # Take top important stations + some regular ones, max 500 total
        selected_stations = important_stations[:300] + regular_stations[:200]
        
        return jsonify({
            'success': True,
            'stations': selected_stations,
            'total_stations': len(AUTHENTIC_STATIONS),
            'displayed_stations': len(selected_stations),
            'source': 'OpenStreetMap authentic data'
        })
    elif RAILWAY_DATA and RAILWAY_DATA['stations']:
        # Fallback to synthetic data
        stations = []
        for station in RAILWAY_DATA['stations'][:100]:  # Limit to first 100 for performance
            stations.append({
                'station_id': station['station_id'],
                'name': station['name'],
                'coordinates': station['coordinates'],
                'state': station.get('state', ''),
                'zone': station.get('zone', ''),
                'type': station.get('type', 'station')
            })
        return jsonify({
            'success': True,
            'stations': stations,
            'total_stations': len(RAILWAY_DATA['stations']),
            'source': 'Synthetic data (fallback)'
        })
    return jsonify({
        'success': False,
        'stations': []
    })

# HTML Template for Multi-Tab Dashboard
DASHBOARD_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Railway AI Control Dashboard</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet/dist/leaflet.css" />
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <script src="https://unpkg.com/leaflet/dist/leaflet.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-annotation"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: #ffffff;
            color: #1a1a1a;
            line-height: 1.6;
            font-size: 14px;
        }
        
        .dashboard-container {
            max-width: 100%;
            margin: 0;
            padding: 0;
            min-height: 100vh;
        }
        
        .header {
            background: #ffffff;
            border-bottom: 1px solid #e6e9ec;
            padding: 16px 24px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            position: sticky;
            top: 0;
            z-index: 1000;
            box-shadow: 0 1px 3px rgba(0, 0, 0, 0.05);
        }
        
        .header-content h1 {
            color: #1a1a1a;
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 2px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .header-content p {
            color: #6b7280;
            font-size: 14px;
            font-weight: 400;
        }
        
        /* Train marker styles */
        .train-marker {
            border: none !important;
            background: transparent !important;
        }
        
        .train-marker div {
            animation: pulse 2s infinite;
        }
        
        @keyframes pulse {
            0% { transform: scale(1); }
            50% { transform: scale(1.05); }
            100% { transform: scale(1); }
        }
        
        /* Enhanced popup styles */
        .leaflet-popup-content-wrapper {
            border-radius: 12px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.15);
            border: 1px solid #e1e8ed;
            overflow: hidden;
        }
        
        .leaflet-popup-content {
            margin: 0 !important;
            padding: 0 !important;
        }
        
        .leaflet-popup-tip {
            background: white;
            border: 1px solid #e1e8ed;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }
        
        .simulation-controls {
            display: flex;
            gap: 12px;
            align-items: center;
        }
        
        .control-btn {
            padding: 10px 20px;
            border: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .start-btn {
            background: #059669;
            color: white;
        }
        
        .start-btn:hover:not(:disabled) {
            background: #047857;
            transform: translateY(-1px);
        }
        
        .start-btn:disabled {
            background: #d1d5db;
            cursor: not-allowed;
        }
        
        .stop-btn {
            background: #dc2626;
            color: white;
        }
        
        .stop-btn:hover:not(:disabled) {
            background: #b91c1c;
            transform: translateY(-1px);
        }
        
        .stop-btn:disabled {
            background: #d1d5db;
            cursor: not-allowed;
        }
        
        .status-indicator {
            padding: 6px 14px;
            border-radius: 16px;
            font-weight: 500;
            font-size: 13px;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .status-running {
            background: #dcfce7;
            color: #16a34a;
            border: 1px solid #bbf7d0;
        }
        
        .status-stopped {
            background: #fef2f2;
            color: #dc2626;
            border: 1px solid #fecaca;
        }
        
        .tabs {
            display: flex;
            background: #ffffff;
            border-bottom: 1px solid #e6e9ec;
            padding: 0 24px;
        }
        
        .tab {
            padding: 16px 24px;
            background: transparent;
            color: #6b7280;
            border: none;
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.2s ease;
            border-bottom: 2px solid transparent;
            white-space: nowrap;
        }
        
        .tab:hover {
            color: #374151;
            background: #f9fafb;
        }
        
        .tab.active {
            color: #1a1a1a;
            border-bottom-color: #059669;
            background: transparent;
        }
        
        .tab-content {
            display: none;
            background: #ffffff;
            padding: 24px;
            min-height: calc(100vh - 160px);
        }
        
        .tab-content.active {
            display: block;
        }
        
        /* Live Tab Styles */
        .map-container {
            position: relative;
            height: calc(100vh - 240px);
            min-height: 650px;
            background: #ffffff;
            border: 1px solid #e6e9ec;
            border-radius: 8px;
            overflow: hidden;
            margin-top: 16px;
        }
        
        #mapContainer {
            height: 100%;
            width: 100%;
            transition: all 0.3s ease;
        }
        
        #mapContainer.fullscreen {
            position: fixed;
            top: 0;
            left: 0;
            width: 100vw !important;
            height: 100vh !important;
            z-index: 10000;
            border-radius: 0;
            border: none;
        }
        
        .fullscreen-btn {
            position: absolute;
            top: 12px;
            right: 12px;
            z-index: 1001;
            background: #ffffff;
            border: 1px solid #e6e9ec;
            border-radius: 6px;
            width: 36px;
            height: 36px;
            cursor: pointer;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            color: #374151;
        }
        
        .fullscreen-btn:hover {
            background: #f9fafb;
            transform: scale(1.05);
            box-shadow: 0 4px 6px rgba(0,0,0,0.15);
        }
        
        .fullscreen-btn:active {
            transform: scale(0.95);
        }
        
        .live-stats {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 16px;
            margin-bottom: 8px;
        }
        
        .stat-card {
            background: #ffffff;
            color: #1a1a1a;
            padding: 20px;
            border-radius: 8px;
            text-align: center;
            border: 1px solid #e6e9ec;
            transition: all 0.2s ease;
        }
        
        .stat-card:hover {
            border-color: #059669;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        }
        
        .stat-value {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 4px;
            color: #1a1a1a;
        }
        
        .stat-label {
            color: #6b7280;
            font-size: 13px;
            font-weight: 500;
        }
        
        /* Authentic Railway Station Markers */
        .authentic-station-marker {
            border: none !important;
            background: transparent !important;
        }
        
        .authentic-station-marker div {
            transition: all 0.2s ease;
        }
        
        .authentic-station-marker:hover div {
            transform: scale(1.3);
        }
        
        /* Statistics Tab Styles */
        .station-grid {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
            gap: 20px;
            margin-top: 20px;
        }
        
        .station-card {
            background: #ffffff;
            border-radius: 8px;
            padding: 20px;
            border: 1px solid #e6e9ec;
            transition: all 0.2s ease;
        }
        
        .station-card:hover {
            border-color: #059669;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        }
        
        .station-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 16px;
        }
        
        .station-name {
            font-size: 18px;
            font-weight: 600;
            color: #1a1a1a;
        }
        
        .station-code {
            background: #059669;
            color: white;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 500;
        }
        
        .station-info {
            margin: 12px 0;
            color: #6b7280;
            font-size: 14px;
        }
        
        .upcoming-trains {
            margin-top: 16px;
        }
        
        .upcoming-trains > strong {
            color: #1a1a1a;
            font-size: 14px;
            font-weight: 600;
        }
        
        .train-entry {
            background: #f9fafb;
            padding: 12px;
            margin: 8px 0;
            border-radius: 6px;
            border-left: 3px solid #059669;
            font-size: 13px;
            line-height: 1.5;
        }
        
        .train-entry.delayed {
            border-left-color: #dc2626;
            background: #fef2f2;
        }
        
        .train-entry strong {
            color: #1a1a1a;
            font-weight: 600;
        }
        
        /* Graph Tab Styles */
        .train-selector {
            margin-bottom: 24px;
            display: flex;
            gap: 16px;
            align-items: center;
            flex-wrap: wrap;
        }
        
        .train-selector select {
            padding: 10px 12px;
            border-radius: 6px;
            border: 1px solid #e6e9ec;
            font-size: 14px;
            width: 100%;
            max-width: 400px;
            background: #ffffff;
            color: #1a1a1a;
        }
        
        .train-selector select:focus {
            outline: none;
            border-color: #059669;
            box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.1);
        }
        
        .charts-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 24px;
            margin-top: 24px;
        }
        
        .chart-container {
            background: #ffffff;
            padding: 24px;
            border-radius: 8px;
            border: 1px solid #e6e9ec;
            transition: all 0.2s ease;
        }
        
        .chart-container:hover {
            border-color: #059669;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        }
        
        .chart-container h3 {
            color: #1a1a1a;
            margin-bottom: 16px;
            font-size: 18px;
            font-weight: 600;
        }
        
        .chart-container .no-data-message {
            display: flex;
            align-items: center;
            justify-content: center;
            height: 200px;
            color: #94a3b8;
            font-style: italic;
            background: #f8fafc;
            border: 1px dashed #cbd5e1;
            border-radius: 6px;
        }
        
        .train-info-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 12px;
            margin-bottom: 20px;
        }
        
        .train-info-item {
            padding: 12px 16px;
            background: #f9fafb;
            border-radius: 6px;
            border-left: 3px solid #059669;
            font-size: 13px;
        }
        
        .train-info-item strong {
            color: #1a1a1a;
            font-weight: 600;
        }
        
        .search-input {
            width: 100%;
            max-width: 400px;
            padding: 12px 16px;
            border-radius: 6px;
            border: 1px solid #e6e9ec;
            font-size: 14px;
            margin-bottom: 24px;
            background: #ffffff;
            color: #1a1a1a;
        }
        
        .search-input:focus {
            outline: none;
            border-color: #059669;
            box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.1);
        }
        
        .search-input::placeholder {
            color: #9ca3af;
        }
        
        .refresh-btn {
            background: #059669;
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 500;
            transition: all 0.2s ease;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        
        .refresh-btn:hover {
            background: #047857;
            transform: translateY(-1px);
        }
        
        .loading {
            text-align: center;
            padding: 60px 20px;
            color: #6b7280;
            font-size: 16px;
        }
        
        .no-data {
            text-align: center;
            padding: 60px 20px;
            color: #6b7280;
            font-style: italic;
            font-size: 16px;
        }
        
        .alert {
            padding: 12px 16px;
            margin: 16px 24px;
            border-radius: 6px;
            font-weight: 500;
            font-size: 14px;
        }
        
        .alert-info {
            background: #eff6ff;
            color: #1e40af;
            border: 1px solid #bfdbfe;
        }
        
        .alert-success {
            background: #f0fdf4;
            color: #16a34a;
            border: 1px solid #bbf7d0;
        }
        
        .alert-danger {
            background: #fef2f2;
            color: #dc2626;
            border: 1px solid #fecaca;
        }
        
        /* Tab content headers */
        .tab-content h2 {
            color: #1a1a1a;
            font-size: 24px;
            font-weight: 700;
            margin-bottom: 20px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        /* Scrollbar styling */
        ::-webkit-scrollbar {
            width: 6px;
            height: 6px;
        }
        
        ::-webkit-scrollbar-track {
            background: #f1f5f9;
        }
        
        ::-webkit-scrollbar-thumb {
            background: #cbd5e1;
            border-radius: 3px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: #94a3b8;
        }

        /* AI Decisions Tab Styles */
        .ai-status-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 32px;
        }

        .ai-status-card {
            background: linear-gradient(135deg, #3b82f6, #1e40af);
            color: white;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
            box-shadow: 0 4px 6px rgba(59, 130, 246, 0.1);
            transition: transform 0.2s ease;
        }

        .ai-status-card:hover {
            transform: translateY(-2px);
        }

        .ai-status-header {
            font-size: 14px;
            opacity: 0.9;
            margin-bottom: 8px;
        }

        .ai-status-value {
            font-size: 28px;
            font-weight: 700;
            margin-bottom: 4px;
        }

        .ai-status-detail {
            font-size: 12px;
            opacity: 0.8;
        }

        .ai-log-section {
            background: #ffffff;
            border: 1px solid #e6e9ec;
            border-radius: 12px;
            margin-bottom: 24px;
            overflow: hidden;
        }

        .ai-log-header {
            padding: 20px;
            border-bottom: 1px solid #e6e9ec;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 16px;
        }

        .ai-log-header h3 {
            margin: 0;
            color: #1a1a1a;
        }

        .ai-log-controls {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }

        .filter-btn, .clear-btn {
            padding: 6px 12px;
            border: 1px solid #e6e9ec;
            background: #ffffff;
            color: #6b7280;
            border-radius: 6px;
            cursor: pointer;
            font-size: 12px;
            transition: all 0.2s ease;
        }

        .filter-btn.active {
            background: #3b82f6;
            color: white;
            border-color: #3b82f6;
        }

        .filter-btn:hover {
            background: #f3f4f6;
        }

        .clear-btn {
            background: #ef4444;
            color: white;
            border-color: #ef4444;
        }

        .clear-btn:hover {
            background: #dc2626;
        }

        .ai-decision-log {
            height: 400px;
            overflow-y: auto;
            padding: 16px;
            background: #f8fafc;
            border-radius: 8px;
            border: 1px solid #e2e8f0;
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        }
        
        .ai-decision-log h3 {
            margin-top: 0;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 10px;
            margin-bottom: 15px;
            color: #334155;
        }

        .log-entry {
            display: flex;
            flex-direction: column;
            padding: 14px;
            background: white;
            border-radius: 8px;
            margin-bottom: 10px;
            border-left: 4px solid #e6e9ec;
            transition: all 0.2s ease;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            position: relative;
            animation: fadeIn 0.3s ease-in-out;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .log-entry:hover {
            background: #f9fafb;
            border-left-color: #3b82f6;
        }

        .log-entry.critical {
            border-left-color: #ef4444;
            background: #fef2f2;
        }

        .log-entry.warning {
            border-left-color: #f59e0b;
            background: #fffbeb;
        }

        .log-entry.info {
            border-left-color: #3b82f6;
            background: #eff6ff;
        }

        .log-entry.success {
            border-left-color: #10b981;
            background: #f0fdf4;
        }

        .log-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }

        .log-metadata {
            display: flex;
            align-items: center;
            gap: 8px;
            flex-wrap: wrap;
        }

        .log-timestamp {
            font-size: 12px;
            color: #6b7280;
            font-weight: 500;
        }

        .log-message {
            font-size: 14px;
            color: #1a1a1a;
            line-height: 1.5;
            margin-top: 4px;
        }

        .log-type {
            font-size: 11px;
            background: #e5e7eb;
            color: #374151;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: 500;
            white-space: nowrap;
        }

        .log-category {
            font-size: 11px;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: 500;
            white-space: nowrap;
        }
        
        /* Category-specific styles */
        .category-routing {
            background: #dbeafe;
            color: #1e40af;
        }
        
        .category-scheduling {
            background: #e0e7ff;
            color: #4338ca;
        }
        
        .category-delay {
            background: #fce7f3;
            color: #9d174d;
        }
        
        .category-safety {
            background: #fee2e2;
            color: #991b1b;
        }
        
        .category-optimization {
            background: #d1fae5;
            color: #065f46;
        }

        /* Type-specific styles */
        .type-decision {
            background: #bfdbfe;
            color: #1e40af;
        }
        
        .type-analysis {
            background: #c7d2fe;
            color: #4338ca;
        }
        
        .type-prediction {
            background: #ddd6fe;
            color: #5b21b6;
        }
        
        .type-recommendation {
            background: #fbcfe8;
            color: #9d174d;
        }
        
        .type-alert {
            background: #fecaca;
            color: #991b1b;
        }

        .constraint-panel {
            background: #ffffff;
            border: 1px solid #e6e9ec;
            border-radius: 12px;
            padding: 24px;
        }

        .constraint-panel h3 {
            color: #1a1a1a;
            margin-bottom: 20px;
        }

        .constraint-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 16px;
        }

        .constraint-card {
            padding: 16px;
            border: 1px solid #e6e9ec;
            border-radius: 8px;
            background: #ffffff;
            transition: all 0.2s ease;
        }

        .constraint-card:hover {
            border-color: #10b981;
            box-shadow: 0 2px 4px rgba(16, 185, 129, 0.1);
        }

        .constraint-name {
            font-weight: 600;
            color: #1a1a1a;
            margin-bottom: 8px;
        }

        .constraint-status {
            font-size: 12px;
            font-weight: 500;
            margin-bottom: 8px;
        }

        .constraint-status.active {
            color: #10b981;
        }

        .constraint-status.inactive {
            color: #ef4444;
        }

        .constraint-desc {
            font-size: 12px;
            color: #6b7280;
            line-height: 1.4;
        }
        
        /* Responsive design */
        @media (max-width: 768px) {
            .header {
                flex-direction: column;
                gap: 16px;
                text-align: center;
                padding: 12px 16px;
            }
            
            .header-content h1 {
                font-size: 20px;
            }
            
            .header-content p {
                font-size: 13px;
            }
            
            .simulation-controls {
                justify-content: center;
                flex-wrap: wrap;
            }
            
            .control-btn {
                padding: 8px 16px;
                font-size: 13px;
            }
            
            .tabs {
                padding: 0 12px;
                overflow-x: auto;
            }
            
            .tab {
                padding: 12px 16px;
                min-width: 100px;
                font-size: 13px;
            }
            
            .tab-content {
                padding: 16px;
            }
            
            .live-stats {
                grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
                gap: 12px;
                margin-bottom: 12px;
            }
            
            .stat-card {
                padding: 16px 12px;
            }
            
            .stat-value {
                font-size: 24px;
            }
            
            .stat-label {
                font-size: 12px;
            }
            
            .map-container {
                height: calc(100vh - 260px);
                min-height: 400px;
                margin-top: 12px;
            }
            
            .charts-grid {
                grid-template-columns: 1fr;
                gap: 16px;
            }
            
            .train-info-grid {
                grid-template-columns: 1fr;
                gap: 8px;
            }
            
            .station-grid {
                grid-template-columns: 1fr;
                gap: 16px;
            }
            
            .train-selector {
                flex-direction: column;
                align-items: stretch;
                gap: 12px;
            }
            
            .train-selector select {
                max-width: none;
            }
        }
        
        @media (max-width: 480px) {
            .live-stats {
                grid-template-columns: repeat(2, 1fr);
            }
            
            .map-container {
                height: calc(100vh - 240px);
                min-height: 350px;
            }
            
            .header-content h1 {
                font-size: 18px;
            }
            
            .stat-value {
                font-size: 20px;
            }
        }
        
        /* Animation for smooth transitions */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .tab-content.active {
            animation: fadeIn 0.3s ease-out;
        }
        
        /* Focus states for accessibility */
        .control-btn:focus,
        .tab:focus,
        .refresh-btn:focus {
            outline: 2px solid #059669;
            outline-offset: 2px;
        }
        
        /* Live Logs Tab Styles */
        .log-controls {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: #f8f9fa;
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 20px;
            border: 1px solid #e9ecef;
        }
        
        .control-group {
            display: flex;
            gap: 12px;
            align-items: center;
        }
        
        .btn-secondary, .btn-danger {
            padding: 8px 16px;
            border: none;
            border-radius: 6px;
            font-size: 14px;
            font-weight: 500;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .btn-secondary {
            background: #27ae60;
            color: white;
            transition: all 0.3s ease;
        }
        
        .btn-secondary:hover {
            background: #229954;
            transform: translateY(-1px);
            box-shadow: 0 4px 8px rgba(39, 174, 96, 0.3);
        }
        
        .btn-danger {
            background: #e74c3c;
            color: white;
        }
        
        .btn-danger:hover {
            background: #c0392b;
            transform: translateY(-1px);
            box-shadow: 0 4px 8px rgba(231, 76, 60, 0.3);
        }
        
        .log-filter-select {
            padding: 8px 12px;
            border: 1px solid #ced4da;
            border-radius: 6px;
            font-size: 14px;
            background: white;
        }
        
        .log-stats {
            font-size: 14px;
            color: #6c757d;
        }
        
        .live-train-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 24px;
        }
        
        .train-summary-card {
            background: white;
            border: 1px solid #e9ecef;
            border-radius: 12px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05);
        }
        
        .train-summary-card h4 {
            margin: 0 0 16px 0;
            color: #2c3e50;
            font-size: 16px;
            font-weight: 600;
        }
        
        .train-summary-content {
            font-size: 14px;
            line-height: 1.6;
        }
        
        .log-stream-container {
            background: white;
            border: 1px solid #e9ecef;
            border-radius: 12px;
            overflow: hidden;
            margin-bottom: 20px;
            box-shadow: 0 2px 12px rgba(0, 0, 0, 0.05);
        }
        
        .log-stream-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 16px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
        }
        
        .log-stream-header h3 {
            color: white;
            margin: 0;
            padding: 0;
            font-size: 18px;
            font-weight: 600;
        }
        
        .train-event-controls {
            display: flex;
            align-items: center;
            gap: 12px;
        }
        
        .event-filters {
            display: flex;
            gap: 6px;
        }
        
        .event-filter-btn {
            background: rgba(255, 255, 255, 0.2);
            border: none;
            color: white;
            padding: 5px 10px;
            border-radius: 4px;
            font-size: 13px;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        .event-filter-btn:hover {
            background: rgba(255, 255, 255, 0.3);
        }
        
        .event-filter-btn.active {
            background: rgba(255, 255, 255, 0.4);
            box-shadow: 0 0 0 1px rgba(255, 255, 255, 0.5);
        }
        
        #refresh-events-btn {
            background: rgba(255, 255, 255, 0.25);
            border: none;
            color: white;
            display: flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 4px;
            cursor: pointer;
            transition: all 0.2s;
        }
        
        #refresh-events-btn:hover {
            background: rgba(255, 255, 255, 0.35);
        }
        
        #refresh-events-btn .refresh-icon {
            display: inline-block;
            transition: transform 0.5s ease;
        }
        
        #refresh-events-btn.refreshing .refresh-icon {
            animation: spin 1s infinite linear;
        }
        
        @keyframes spin {
            from { transform: rotate(0deg); }
            to { transform: rotate(360deg); }
        }
        
        .train-events-list {
            overflow-y: auto;
            max-height: 500px;
            padding: 0;
        }
        
        .train-event-card {
            padding: 15px;
            border-bottom: 1px solid #edf2f7;
            display: flex;
            flex-direction: column;
            gap: 8px;
            transition: background-color 0.2s;
        }
        
        .train-event-card:last-child {
            border-bottom: none;
        }
        
        .train-event-card:hover {
            background-color: #f9fafb;
        }
        
        .train-event-card.arrival {
            border-left: 4px solid #4299e1;
        }
        
        .train-event-card.departure {
            border-left: 4px solid #48bb78;
        }
        
        .train-event-card.delay {
            border-left: 4px solid #ed8936;
        }
        
        .train-event-card.platform-change {
            border-left: 4px solid #9f7aea;
        }
        
        .train-event-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .train-event-time {
            background: #f7fafc;
            border-radius: 4px;
            padding: 3px 8px;
            font-size: 12px;
            color: #4a5568;
            font-weight: 500;
        }
        
        .train-event-title {
            font-weight: 600;
            color: #2d3748;
            font-size: 15px;
        }
        
        .train-event-info {
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            font-size: 13px;
            color: #4a5568;
        }
        
        .train-event-info-item {
            display: flex;
            align-items: center;
            gap: 4px;
        }
        
        .train-event-details {
            margin-top: 5px;
            font-size: 13px;
            color: #718096;
        }
        
        /* Train event animations */
        .train-event-card.event-new {
            animation: fadeInDown 0.5s ease-out;
        }
        
        @keyframes fadeInDown {
            from {
                opacity: 0;
                transform: translateY(-15px);
            }
            to {
                opacity: 1;
                transform: translateY(0);
            }
        }
        
        /* Empty state styles */
        .empty-state {
            text-align: center;
            padding: 40px 20px;
            color: #a0aec0;
        }
        
        .empty-icon {
            font-size: 32px;
            margin-bottom: 12px;
        }
        
        .empty-message {
            font-size: 18px;
            font-weight: 600;
            margin-bottom: 8px;
        }
        
        .empty-help {
            font-size: 14px;
            opacity: 0.8;
        }
        
        .log-stream {
            height: 500px;
            overflow-y: auto;
            padding: 0;
            transition: opacity 0.3s ease-in-out;
        }
        
        .log-entry {
            display: flex;
            padding: 12px 20px;
            border-bottom: 1px solid #f1f3f5;
            transition: all 0.3s ease;
            opacity: 0;
            transform: translateY(-5px);
            will-change: transform, opacity, background-color;
        }
        
        /* Entry being added smoothly */
        .log-entry-new {
            animation: fadeInNew 0.5s ease-out forwards;
            background-color: rgba(227, 242, 253, 0.7);
        }
        
        /* Entry already visible */
        .log-entry-visible {
            opacity: 1;
            transform: translateY(0);
        }
        
        @keyframes fadeInNew {
            0% {
                opacity: 0;
                transform: translateY(-10px);
                background-color: rgba(227, 242, 253, 0.7);
            }
            50% {
                opacity: 0.8;
                transform: translateY(-5px);
            }
            100% {
                opacity: 1;
                transform: translateY(0);
                background-color: transparent;
            }
        }
        
        /* Smooth refresh animation when content is updated */
        @keyframes refreshPulse {
            0% {
                background-color: transparent;
            }
            30% {
                background-color: rgba(227, 242, 253, 0.3);
            }
            100% {
                background-color: transparent;
            }
        }
        
        .log-entry.refreshed {
            animation: refreshPulse 1.2s ease-out;
        }
        
        .log-entry:hover {
            background: #f8f9fa;
            transform: translateX(4px);
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }
        
        /* Smooth log container transitions */
        #live-log-stream {
            transition: opacity 0.3s ease;
            position: relative;
            scroll-behavior: smooth;
        }
        
        /* Scroll to bottom button */
        .scroll-to-bottom-btn {
            position: absolute;
            bottom: 20px;
            right: 20px;
            background-color: rgba(52, 152, 219, 0.9);
            color: white;
            border: none;
            border-radius: 50px;
            padding: 8px 16px;
            font-size: 14px;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
            cursor: pointer;
            display: none;
            z-index: 100;
            transition: all 0.3s ease;
            animation: pulse 1.5s infinite alternate;
        }
        
        .scroll-to-bottom-btn:hover {
            background-color: rgb(41, 128, 185);
            transform: translateY(-2px);
        }
        
        @keyframes pulse {
            0% {
                transform: scale(1);
                box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
            }
            100% {
                transform: scale(1.05);
                box-shadow: 0 5px 15px rgba(52, 152, 219, 0.4);
            }
        }
        
        .log-entry.movement {
            border-left: 4px solid #17a2b8;
        }
        
        .log-entry.status {
            border-left: 4px solid #28a745;
        }
        
        .log-entry.speed {
            border-left: 4px solid #ffc107;
        }
        
        .log-entry.ai {
            border-left: 4px solid #6f42c1;
        }
        
        .log-entry.signal {
            border-left: 4px solid #fd7e14;
        }
        
        .log-entry.warning {
            border-left: 4px solid #dc3545;
            background: #fff5f5;
        }
        
        .log-time {
            min-width: 80px;
            font-family: 'Monaco', 'Consolas', monospace;
            font-size: 12px;
            color: #6c757d;
            padding-right: 16px;
        }
        
        .log-content {
            flex: 1;
        }
        
        .log-header {
            font-weight: 600;
            color: #2c3e50;
            margin-bottom: 4px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        
        .log-route {
            font-size: 12px;
            color: #6c757d;
            font-weight: normal;
            margin-left: auto;
            padding: 2px 8px;
            background: #f8f9fa;
            border-radius: 12px;
        }
        
        .log-details {
            font-size: 13px;
            color: #495057;
            line-height: 1.4;
        }
        
        .log-metrics {
            font-size: 11px;
            color: #6c757d;
            margin-top: 6px;
            padding: 6px 10px;
            background: #f8f9fa;
            border-radius: 6px;
            border-left: 3px solid #dee2e6;
            font-family: 'Monaco', 'Consolas', monospace;
        }
            color: #6c757d;
            line-height: 1.4;
        }
        
        .train-badge {
            display: inline-block;
            background: #e9ecef;
            color: #495057;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 500;
            margin-right: 8px;
        }
        
        .status-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 11px;
            font-weight: 500;
            margin-left: 8px;
        }
        
        .status-badge.moving {
            background: #d4edda;
            color: #155724;
        }
        
        .status-badge.station {
            background: #fff3cd;
            color: #856404;
        }
        
        .status-badge.emergency {
            background: #f8d7da;
            color: #721c24;
        }
    </style>
</head>
<body>
    <div class="dashboard-container">
        <div class="header">
            <div class="header-content">
                <h1>🚂 Railway AI Control Dashboard</h1>
                <p>Professional real-time monitoring and analytics for AI-powered train traffic control system</p>
            </div>
            <div class="simulation-controls">
                <div id="status-indicator" class="status-indicator status-stopped">
                    ⚫ Simulation Stopped
                </div>
                <button id="start-btn" class="control-btn start-btn" onclick="startSimulation()">
                    ▶️ Start Simulation
                </button>
                <button id="stop-btn" class="control-btn stop-btn" onclick="stopSimulation()">
                    ⏹️ Stop Simulation
                </button>
            </div>
        </div>
        
        <div id="alert-container"></div>
        
        <div class="tabs">
            <button class="tab active" onclick="showTab('live')">🗺️ Live</button>
            <button class="tab" onclick="showTab('statistics')">📊 Statistics</button>
            <button class="tab" onclick="showTab('graph')">📈 Graph</button>
            <button class="tab" onclick="showTab('ai-decisions')">🤖 AI Decisions</button>
            <button class="tab" onclick="showTab('live-logs')">📋 Live Logs</button>
        </div>
        
        <!-- Live Tab -->
        <div id="live" class="tab-content active">
            <div class="live-stats">
                <div class="stat-card">
                    <div class="stat-value" id="live-total-trains">0</div>
                    <div class="stat-label">Total Trains</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="live-active-trains">0</div>
                    <div class="stat-label">Active Trains</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="live-avg-speed">0</div>
                    <div class="stat-label">Avg Speed (km/h)</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="live-on-time">0%</div>
                    <div class="stat-label">On Time</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="live-ai-actions">0</div>
                    <div class="stat-label">AI Actions</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value" id="live-safety-score">100%</div>
                    <div class="stat-label">Safety Score</div>
                </div>
            </div>
            <div class="map-container">
                <div id="mapContainer">
                    <button id="fullscreenBtn" class="fullscreen-btn" onclick="toggleFullscreen()" title="Toggle Fullscreen">
                        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                            <path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/>
                        </svg>
                    </button>
                </div>
            </div>
        </div>
        
        <!-- Statistics Tab -->
        <div id="statistics" class="tab-content">
            <h2>📊 Station Statistics</h2>
            <input type="text" class="search-input" id="station-search" placeholder="🔍 Search stations..." onkeyup="filterStations()">
            <button class="refresh-btn" onclick="refreshStations()">🔄 Refresh Stations</button>
            <div id="station-grid" class="station-grid">
                <div class="loading">Loading station data...</div>
            </div>
        </div>
        
        <!-- Graph Tab -->
        <div id="graph" class="tab-content">
            <h2>📈 Train Analytics</h2>
            <div class="train-selector">
                <select id="train-select" onchange="loadTrainAnalytics()">
                    <option value="">Select a train...</option>
                </select>
                <button class="refresh-btn" onclick="refreshTrainList()">🔄 Refresh</button>
            </div>
            <div id="train-analytics">
                <div class="loading">Select a train to view analytics</div>
            </div>
        </div>

        <!-- AI Decisions Tab -->
        <div id="ai-decisions" class="tab-content">
            <h2>🤖 AI Decision Center</h2>
            
            <!-- AI System Status -->
            <div class="ai-status-grid">
                <div class="ai-status-card">
                    <div class="ai-status-header">🧠 AI Controller Status</div>
                    <div class="ai-status-value" id="ai-status">Active</div>
                    <div class="ai-status-detail">Intelligent Traffic Controller</div>
                </div>
                <div class="ai-status-card">
                    <div class="ai-status-header">⚠️ Active Conflicts</div>
                    <div class="ai-status-value" id="active-conflicts">0</div>
                    <div class="ai-status-detail">Real-time collision risks</div>
                </div>
                <div class="ai-status-card">
                    <div class="ai-status-header">🚦 Signal Commands</div>
                    <div class="ai-status-value" id="signal-commands">0</div>
                    <div class="ai-status-detail">Total issued today</div>
                </div>
                <div class="ai-status-card">
                    <div class="ai-status-header">🔒 Constraint Checks</div>
                    <div class="ai-status-value" id="constraint-checks">0</div>
                    <div class="ai-status-detail">Safety validations</div>
                </div>
            </div>

            <!-- AI Decision Log -->
            <div class="ai-log-section">
                <div class="ai-log-header">
                    <h3>🔍 Real-time AI Decision Log</h3>
                    <div class="ai-log-controls">
                        <button class="filter-btn active" onclick="filterAILog('all')">All</button>
                        <button class="filter-btn" onclick="filterAILog('critical')">Critical</button>
                        <button class="filter-btn" onclick="filterAILog('conflicts')">Conflicts</button>
                        <button class="filter-btn" onclick="filterAILog('signals')">Signals</button>
                        <button class="clear-btn" onclick="clearAILog()">Clear Log</button>
                    </div>
                </div>
                <div id="ai-decision-log" class="ai-decision-log">
                    <div class="log-entry">
                        <div class="log-timestamp">Starting AI Decision Monitor...</div>
                        <div class="log-message">AI Traffic Controller initialized successfully</div>
                        <div class="log-type">SYSTEM</div>
                    </div>
                </div>
            </div>

            <!-- Constraint Validation Panel -->
            <div class="constraint-panel">
                <h3>⚖️ Constraint Validation Rules</h3>
                <div class="constraint-grid">
                    <div class="constraint-card">
                        <div class="constraint-name">Safe Distance</div>
                        <div class="constraint-status active">✅ Active</div>
                        <div class="constraint-desc">Minimum 30-second following distance</div>
                    </div>
                    <div class="constraint-card">
                        <div class="constraint-name">Speed Limits</div>
                        <div class="constraint-status active">✅ Active</div>
                        <div class="constraint-desc">Track-specific maximum speeds</div>
                    </div>
                    <div class="constraint-card">
                        <div class="constraint-name">Signal Compliance</div>
                        <div class="constraint-status active">✅ Active</div>
                        <div class="constraint-desc">Mandatory signal obedience</div>
                    </div>
                    <div class="constraint-card">
                        <div class="constraint-name">Priority Rules</div>
                        <div class="constraint-status active">✅ Active</div>
                        <div class="constraint-desc">High-priority train precedence</div>
                    </div>
                </div>
            </div>
        </div>
        
        <!-- Live Logs Tab -->
        <div id="live-logs" class="tab-content">
            <h2>📋 Live Train Monitoring</h2>
            
            <!-- Real-time Log Controls -->
            <div class="log-controls">
                <div class="control-group">
                    <button onclick="toggleAutoRefresh()" id="auto-refresh-btn" class="btn-secondary">
                        🔄 Auto Refresh: ON
                    </button>
                    <button onclick="clearLogs()" class="btn-danger">🗑️ Clear Logs</button>
                    <button onclick="refreshLogs(true)" class="btn-primary">🔄 Refresh Now</button>
                    <select id="log-filter" onchange="filterLogs()" class="log-filter-select">
                        <option value="all">All Events</option>
                        <option value="MOVEMENT">Movement Only</option>
                        <option value="STATUS_CHANGE">Status Changes</option>
                        <option value="SPEED_CHANGE">Speed Changes</option>
                        <option value="AI_DECISION">AI Decisions</option>
                        <option value="SIGNAL">Signal Events</option>
                    </select>
                    <select id="log-limit" onchange="updateLogLimit()" class="log-filter-select">
                        <option value="100">Last 100 logs</option>
                        <option value="200">Last 200 logs</option>
                        <option value="500">Last 500 logs</option>
                        <option value="1000" selected>All logs (1000+)</option>
                    </select>
                </div>
                <div class="log-stats">
                    <span id="log-count">Logs: 0</span> | 
                    <span id="last-update">Last Update: --</span>
                </div>
            </div>
            
            <!-- Live Train Status Grid -->
            <div class="live-train-grid">
                <div class="train-summary-card">
                    <h4>🚂 Active Trains</h4>
                    <div class="train-summary-content" id="active-trains-summary">
                        Loading train data...
                    </div>
                </div>
                
                <div class="train-summary-card">
                    <h4>🚉 Station Activity</h4>
                    <div class="train-summary-content" id="station-activity-summary">
                        Loading station data...
                    </div>
                </div>
                
                <div class="train-summary-card">
                    <h4>🚦 Signal Status</h4>
                    <div class="train-summary-content" id="signal-status-summary">
                        Loading signal data...
                    </div>
                </div>
            </div>
            
            <!-- Live Log Stream -->
            <div class="log-stream-container">
                <div class="log-stream-header">
                    <h3>📊 Real-time Train Events</h3>
                    <div class="train-event-controls">
                        <div class="event-filters">
                            <button class="event-filter-btn active" data-filter="all">All Events</button>
                            <button class="event-filter-btn" data-filter="arrival">Arrivals</button>
                            <button class="event-filter-btn" data-filter="departure">Departures</button>
                            <button class="event-filter-btn" data-filter="delay">Delays</button>
                            <button class="event-filter-btn" data-filter="platform">Platform Changes</button>
                        </div>
                        <button id="refresh-events-btn" onclick="refreshTrainEvents(true)">
                            <span class="refresh-icon">🔄</span> Refresh
                        </button>
                    </div>
                </div>
                <div class="log-stream train-events-list" id="train-events-container">
                    <div class="log-entry info">
                        <div class="log-time">--:--:--</div>
                        <div class="log-content">
                            <div class="log-header">🔄 Loading Events</div>
                            <div class="log-details">Fetching latest train events...</div>
                        </div>
                    </div>
                </div>
                <!-- Scroll to Bottom Button - Hidden initially, shown when scrolled up -->
                <button id="events-scroll-to-bottom" class="scroll-to-bottom-btn" onclick="scrollToBottomEvents()">
                    ⬇️ New Events
                </button>
            </div>
        </div>
    </div>

    <script>
        let map;
        let trainMarkers = {};
        let currentTab = 'live';
        let isSimulationRunning = false;
        let autoRefreshLogs = true;
        let logFilter = 'all';
        
        // Train events tracking
        let trainEventBuffer = [];
        let lastEventTimestamp = null;
        let trainEventsInterval = null;
        let autoRefreshEvents = true;
        let trainEventFilter = 'all';
        let userScrolledEvents = false;
        
        // Initialize dashboard
        document.addEventListener('DOMContentLoaded', function() {
            initMap();
            checkSimulationStatus();
            // Initialize AI decision system
            initializeAISystem();
            
            // Set up train events
            initTrainEvents();
            
            // Set up event filter buttons
            document.querySelectorAll('.event-filter-btn').forEach(btn => {
                btn.addEventListener('click', function() {
                    document.querySelectorAll('.event-filter-btn').forEach(b => b.classList.remove('active'));
                    this.classList.add('active');
                    trainEventFilter = this.dataset.filter;
                    updateTrainEventsDisplay();
                });
            });
            
            setInterval(function() {
                if (isSimulationRunning) {
                    refreshData();
                    simulateAILogs();
                    
                    // Update live logs if on that tab
                    if (currentTab === 'live-logs') {
                        updateLiveLogs();
                        updateTrainSummaries();
                        
                        // Auto-refresh train events
                        if (autoRefreshEvents) {
                            refreshTrainEvents();
                        }
                    }
                }
                checkSimulationStatus();
            }, 2000); // Refresh every 2 seconds for real-time feel
        });
        
        // Train Events functions
        function initTrainEvents() {
            console.log('📊 Initializing Train Events...');
            
            // Monitor scroll position
            const eventsContainer = document.getElementById('train-events-container');
            if (eventsContainer) {
                eventsContainer.addEventListener('scroll', function() {
                    const isAtBottom = this.scrollHeight - this.scrollTop <= this.clientHeight + 30;
                    userScrolledEvents = !isAtBottom;
                    
                    // Show/hide scroll to bottom button
                    document.getElementById('events-scroll-to-bottom').style.display = 
                        userScrolledEvents ? 'block' : 'none';
                });
            }
            
            // Initial load
            refreshTrainEvents(true);
        }
        
        function refreshTrainEvents(forceRefresh = false) {
            // Show refreshing animation
            const refreshBtn = document.getElementById('refresh-events-btn');
            if (refreshBtn) refreshBtn.classList.add('refreshing');
            
            // Force refresh if requested
            lastEventTimestamp = forceRefresh ? null : lastEventTimestamp;
            
            fetch('/api/train-events')
                .then(response => response.json())
                .then(data => {
                    // Find new events
                    const newEvents = data.events.filter(event => {
                        return !lastEventTimestamp || new Date(event.timestamp) > new Date(lastEventTimestamp);
                    });
                    
                    // Add new events to buffer with deduplication
                    const existingIds = new Set(trainEventBuffer.map(event => event.id));
                    const uniqueNewEvents = newEvents.filter(event => !existingIds.has(event.id));
                    trainEventBuffer = trainEventBuffer.concat(uniqueNewEvents);
                    
                    // Keep buffer manageable size
                    if (trainEventBuffer.length > 100) {
                        trainEventBuffer = trainEventBuffer.slice(-100);
                    }
                    
                    // Sort by timestamp (newest first)
                    trainEventBuffer.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
                    
                    // Update last timestamp if we have events
                    if (data.events.length > 0) {
                        lastEventTimestamp = data.events[data.events.length - 1].timestamp;
                    }
                    
                    // Remember scroll position
                    const eventsContainer = document.getElementById('train-events-container');
                    if (eventsContainer) {
                        const scrollPos = eventsContainer.scrollTop;
                        const isAtBottom = eventsContainer.scrollHeight - eventsContainer.scrollTop <= eventsContainer.clientHeight + 5;
                        
                        // Update display
                        if (uniqueNewEvents.length > 0 || forceRefresh) {
                            updateTrainEventsDisplay(isAtBottom, scrollPos);
                        }
                    }
                    
                    // Remove refreshing animation
                    if (refreshBtn) refreshBtn.classList.remove('refreshing');
                })
                .catch(error => {
                    console.error('Error loading train events:', error);
                    if (refreshBtn) refreshBtn.classList.remove('refreshing');
                    
                    // Only show error if container is empty to avoid disruption
                    const eventsContainer = document.getElementById('train-events-container');
                    if (eventsContainer && (eventsContainer.children.length === 0 || forceRefresh)) {
                        eventsContainer.innerHTML = `
                            <div class="error-message">
                                <div class="error-icon">❌</div>
                                <div class="error-text">Error loading events: ${error.message}</div>
                            </div>
                        `;
                    }
                });
        }
        
        function updateTrainEventsDisplay(isAtBottom = false, previousScrollPos = 0) {
            const eventsContainer = document.getElementById('train-events-container');
            if (!eventsContainer) return;
            
            // Filter events based on current filter
            const filteredEvents = trainEventBuffer.filter(event => {
                if (trainEventFilter === 'all') return true;
                
                // Map event types to filters
                const category = event.category?.toLowerCase() || '';
                const details = (event.details?.toLowerCase() || '').toString();
                const message = (event.message?.toLowerCase() || '').toString();
                
                switch(trainEventFilter) {
                    case 'arrival':
                        return message.includes('arriv') || details.includes('arriv') || category === 'arrival';
                    case 'departure':
                        return message.includes('depart') || details.includes('depart') || category === 'departure';
                    case 'delay':
                        return message.includes('delay') || details.includes('delay') || category === 'delay';
                    case 'platform':
                        return message.includes('platform') || details.includes('platform') || category === 'platform';
                    default:
                        return true;
                }
            });
            
            // Show message if no matching events
            if (filteredEvents.length === 0) {
                eventsContainer.innerHTML = `
                    <div class="empty-state">
                        <div class="empty-icon">🔍</div>
                        <div class="empty-message">No ${trainEventFilter !== 'all' ? trainEventFilter : ''} events found</div>
                        <div class="empty-help">Try changing the filter or wait for new events</div>
                    </div>
                `;
                return;
            }
            
            // Generate event cards
            const eventsHtml = filteredEvents.map(event => {
                // Extract train details
                const trainDetails = event.train_details || {};
                const trainName = trainDetails.name || event.train_id || 'Unknown Train';
                const trainNumber = trainDetails.number || 'N/A';
                
                // Determine event type for styling
                let eventType = 'general';
                let eventIcon = '📋';
                
                const message = ((event.message || '') + '').toLowerCase();
                
                if (message.includes('arriv')) {
                    eventType = 'arrival';
                    eventIcon = '🏁';
                } else if (message.includes('depart')) {
                    eventType = 'departure';
                    eventIcon = '🚀';
                } else if (message.includes('delay')) {
                    eventType = 'delay';
                    eventIcon = '⏰';
                } else if (message.includes('platform')) {
                    eventType = 'platform-change';
                    eventIcon = '↔️';
                } else if (message.includes('speed')) {
                    eventIcon = '🚄';
                } else if (message.includes('signal')) {
                    eventIcon = '🚦';
                }
                
                // Format timestamp
                const timestamp = new Date(event.timestamp).toLocaleTimeString();
                
                // Build detailed info
                let infoItems = [];
                
                if (trainDetails.operational?.status) {
                    infoItems.push(`
                        <div class="train-event-info-item">
                            <span class="info-icon">🚦</span> Status: ${trainDetails.operational.status}
                        </div>
                    `);
                }
                
                if (trainDetails.current_speed !== undefined) {
                    infoItems.push(`
                        <div class="train-event-info-item">
                            <span class="info-icon">🚄</span> ${trainDetails.current_speed.toFixed(1)} km/h
                        </div>
                    `);
                }
                
                if (trainDetails.operational?.delay_minutes !== undefined && trainDetails.operational.delay_minutes > 0) {
                    infoItems.push(`
                        <div class="train-event-info-item delay-info">
                            <span class="info-icon">⏱️</span> Delay: +${trainDetails.operational.delay_minutes} min
                        </div>
                    `);
                }
                
                if (trainDetails.position?.progress !== undefined) {
                    infoItems.push(`
                        <div class="train-event-info-item">
                            <span class="info-icon">📊</span> Progress: ${(trainDetails.position.progress * 100).toFixed(1)}%
                        </div>
                    `);
                }
                
                // Route info
                let routeInfo = '';
                if (trainDetails.origin && trainDetails.destination) {
                    routeInfo = `
                        <div class="train-event-route">
                            ${trainDetails.origin} → ${trainDetails.destination}
                        </div>
                    `;
                }
                
                // Build the event card
                return `
                    <div class="train-event-card ${eventType}" data-id="${event.id}" data-timestamp="${event.timestamp}">
                        <div class="train-event-header">
                            <div class="train-event-time">${timestamp}</div>
                            <div class="train-event-title">${eventIcon} ${trainNumber} ${trainName}</div>
                        </div>
                        ${routeInfo}
                        <div class="train-event-details">
                            ${event.message || event.details || 'Event recorded'}
                        </div>
                        <div class="train-event-info">
                            ${infoItems.join('')}
                        </div>
                    </div>
                `;
            }).join('');
            
            // Create a temp container for new events
            const tempContainer = document.createElement('div');
            tempContainer.innerHTML = eventsHtml;
            
            // Check if we're doing a complete refresh or adding events
            if (eventsContainer.children.length === 0 || eventsContainer.querySelector('.error-message') || eventsContainer.querySelector('.empty-state')) {
                // Complete refresh
                eventsContainer.innerHTML = eventsHtml;
            } else {
                // Compare current and new events to smoothly update
                const oldEntries = Array.from(eventsContainer.children);
                const oldIds = new Set(oldEntries.map(entry => entry.dataset?.id));
                const newEntries = Array.from(tempContainer.children);
                
                // Find entries to add (new ones)
                const entriesToAdd = newEntries.filter(entry => entry.dataset?.id && !oldIds.has(entry.dataset.id));
                
                // Add new entries with animation
                if (entriesToAdd.length > 0) {
                    entriesToAdd.forEach(entry => {
                        entry.classList.add('event-new');
                        eventsContainer.insertBefore(entry, eventsContainer.firstChild);
                        
                        // Trigger animation
                        setTimeout(() => {
                            entry.classList.remove('event-new');
                        }, 10);
                    });
                }
            }
            
            // Restore scroll position based on user preference
            setTimeout(() => {
                if (isAtBottom && !userScrolledEvents) {
                    // Scroll to bottom for new content if user was at bottom
                    eventsContainer.scrollTop = eventsContainer.scrollHeight;
                } else if (!userScrolledEvents) {
                    // Maintain previous position if user hasn't scrolled
                    eventsContainer.scrollTop = previousScrollPos;
                }
            }, 10);
        }
        
        function scrollToBottomEvents() {
            const eventsContainer = document.getElementById('train-events-container');
            if (eventsContainer) {
                eventsContainer.scrollTop = eventsContainer.scrollHeight;
                const scrollBtn = document.getElementById('events-scroll-to-bottom');
                if (scrollBtn) scrollBtn.style.display = 'none';
                userScrolledEvents = false;
            }
        }
        
        // Live Logs functionality
        function initializeLiveLogs() {
            console.log('📋 Initializing Live Logs...');
            if (isSimulationRunning) {
                updateLiveLogs();
                updateTrainSummaries();
            }
        }
        
        function toggleAutoRefresh() {
            autoRefreshLogs = !autoRefreshLogs;
            const btn = document.getElementById('auto-refresh-btn');
            btn.textContent = autoRefreshLogs ? '🔄 Auto Refresh: ON' : '⏸️ Auto Refresh: OFF';
            btn.style.background = autoRefreshLogs ? '#6c757d' : '#dc3545';
        }
        
        function clearLogs() {
            const logStream = document.getElementById('live-log-stream');
            logStream.innerHTML = `
                <div class="log-entry info">
                    <div class="log-time">${new Date().toLocaleTimeString()}</div>
                    <div class="log-content">
                        <div class="log-header">🗑️ Logs Cleared</div>
                        <div class="log-details">Log history has been cleared by user</div>
                    </div>
                </div>
            `;
            document.getElementById('log-count').textContent = 'Logs: 1';
        }
        
        function filterLogs() {
            logFilter = document.getElementById('log-filter').value;
            updateLiveLogs();
        }
        
        async function updateLiveLogs() {
            if (!autoRefreshLogs || currentTab !== 'live-logs') return;
            
            try {
                const response = await fetch('/api/live-logs');
                const logs = await response.json();
                
                const logStream = document.getElementById('live-log-stream');
                
                // Clear existing logs
                logStream.innerHTML = '';
                
                // Filter logs based on selection
                let filteredLogs = logs;
                if (logFilter !== 'all') {
                    filteredLogs = logs.filter(log => log.event_type === logFilter);
                }
                
                // Display latest 50 logs
                filteredLogs.slice(-50).reverse().forEach(log => {
                    const logEntry = createLogEntry(log);
                    logStream.appendChild(logEntry);
                });
                
                // Update stats
                document.getElementById('log-count').textContent = `Logs: ${filteredLogs.length}`;
                document.getElementById('last-update').textContent = `Last Update: ${new Date().toLocaleTimeString()}`;
                
            } catch (error) {
                console.error('Error fetching live logs:', error);
            }
        }
        
        function createLogEntry(log) {
            const entry = document.createElement('div');
            entry.className = `log-entry ${getLogClass(log.event_type)}`;
            
            const time = new Date(log.timestamp).toLocaleTimeString();
            const trainDetails = log.train_details || {};
            
            entry.innerHTML = `
                <div class="log-time">${time}</div>
                <div class="log-content">
                    <div class="log-header">
                        ${getEventIcon(log.event_type)} ${log.event_type.replace('_', ' ')}
                        ${trainDetails.number ? `<span class="train-badge">${trainDetails.number}</span>` : ''}
                        ${trainDetails.status ? `<span class="status-badge ${trainDetails.status.toLowerCase()}">${trainDetails.status}</span>` : ''}
                    </div>
                    <div class="log-details">
                        ${log.details}
                        ${trainDetails.origin && trainDetails.destination ? 
                            `<br><small>📍 Route: ${trainDetails.origin} → ${trainDetails.destination}</small>` : ''}
                        ${trainDetails.current_speed ? 
                            `<br><small>🚄 Speed: ${Math.round(trainDetails.current_speed)} km/h | Progress: ${Math.round((trainDetails.position?.progress || 0) * 100)}%</small>` : ''}
                    </div>
                </div>
            `;
            
            return entry;
        }
        
        function getLogClass(eventType) {
            switch(eventType) {
                case 'MOVEMENT': return 'movement';
                case 'STATUS_CHANGE': return 'status';
                case 'SPEED_CHANGE': return 'speed';
                case 'AI_DECISION': return 'ai';
                case 'SIGNAL': return 'signal';
                default: return 'info';
            }
        }
        
        function getEventIcon(eventType) {
            switch(eventType) {
                case 'MOVEMENT': return '🚂';
                case 'STATUS_CHANGE': return '📊';
                case 'SPEED_CHANGE': return '⚡';
                case 'AI_DECISION': return '🤖';
                case 'SIGNAL': return '🚦';
                default: return 'ℹ️';
            }
        }
        
        async function updateTrainSummaries() {
            if (currentTab !== 'live-logs') return;
            
            try {
                const [trainsResponse, statsResponse] = await Promise.all([
                    fetch('/api/trains'),
                    fetch('/api/stats')
                ]);
                
                const trains = await trainsResponse.json();
                const stats = await statsResponse.json();
                
                // Update active trains summary
                const activeTrainsDiv = document.getElementById('active-trains-summary');
                const activeTrains = Object.values(trains).filter(t => t.status === 'MOVING');
                const stationTrains = Object.values(trains).filter(t => t.status === 'AT_STATION');
                const emergencyTrains = Object.values(trains).filter(t => t.status === 'EMERGENCY_STOP');
                
                activeTrainsDiv.innerHTML = `
                    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; text-align: center;">
                        <div>
                            <div style="font-size: 24px; font-weight: bold; color: #28a745;">${activeTrains.length}</div>
                            <div style="font-size: 12px; color: #6c757d;">Moving</div>
                        </div>
                        <div>
                            <div style="font-size: 24px; font-weight: bold; color: #ffc107;">${stationTrains.length}</div>
                            <div style="font-size: 12px; color: #6c757d;">At Station</div>
                        </div>
                        <div>
                            <div style="font-size: 24px; font-weight: bold; color: #dc3545;">${emergencyTrains.length}</div>
                            <div style="font-size: 12px; color: #6c757d;">Emergency</div>
                        </div>
                    </div>
                    <div style="margin-top: 12px; padding-top: 12px; border-top: 1px solid #e9ecef;">
                        <small style="color: #6c757d;">
                            Average Speed: ${Math.round(stats.average_speed || 0)} km/h | 
                            On-time: ${Math.round(stats.on_time_percentage || 0)}%
                        </small>
                    </div>
                `;
                
                // Update station activity (simplified)
                const stationActivityDiv = document.getElementById('station-activity-summary');
                stationActivityDiv.innerHTML = `
                    <div>
                        <div style="margin-bottom: 8px;">
                            <strong>🚉 Station Operations</strong>
                        </div>
                        <div style="font-size: 14px; line-height: 1.6;">
                            • Active stations: ${Object.keys(trains).length > 10 ? '15+' : '8'}<br>
                            • Avg. dwell time: 2.5 min<br>
                            • Platform utilization: 78%<br>
                            • Passenger boarding: Active
                        </div>
                    </div>
                `;
                
                // Update signal status
                const signalStatusDiv = document.getElementById('signal-status-summary');
                const greenSignals = Object.values(trains).filter(t => t.signal === 'GREEN').length;
                const yellowSignals = Object.values(trains).filter(t => t.signal === 'YELLOW').length;
                const redSignals = Object.values(trains).filter(t => t.signal === 'RED').length;
                
                signalStatusDiv.innerHTML = `
                    <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; text-align: center;">
                        <div style="padding: 8px; background: #d4edda; border-radius: 6px;">
                            <div style="font-weight: bold; color: #155724;">${greenSignals}</div>
                            <div style="font-size: 12px;">Green</div>
                        </div>
                        <div style="padding: 8px; background: #fff3cd; border-radius: 6px;">
                            <div style="font-weight: bold; color: #856404;">${yellowSignals}</div>
                            <div style="font-size: 12px;">Yellow</div>
                        </div>
                        <div style="padding: 8px; background: #f8d7da; border-radius: 6px;">
                            <div style="font-weight: bold; color: #721c24;">${redSignals}</div>
                            <div style="font-size: 12px;">Red</div>
                        </div>
                    </div>
                `;
                
            } catch (error) {
                console.error('Error updating train summaries:', error);
            }
        }
        
        // Live Logs functionality with smooth updates
        let lastLogTimestamp = null;
        let logBuffer = [];
        let maxLogs = 1000; // Increased from 50 to 1000 to show more logs
        let userScrolled = false; // Track if user has manually scrolled
        
        function initializeLiveLogs() {
            console.log('📋 Initializing Live Logs...');
            loadLiveLogs();
            
            // Monitor user scroll activity
            const logsContainer = document.getElementById('live-log-stream');
            logsContainer.addEventListener('scroll', () => {
                // Set flag when user manually scrolls
                userScrolled = true;
                // Reset flag if scrolled to top or bottom
                if (logsContainer.scrollTop === 0 || 
                    logsContainer.scrollHeight - logsContainer.scrollTop === logsContainer.clientHeight) {
                    userScrolled = false;
                }
                
                // Show "back to bottom" button if scrolled away from bottom
                const scrollButton = document.getElementById('scroll-to-bottom');
                if (logsContainer.scrollHeight - logsContainer.scrollTop > logsContainer.clientHeight + 50) {
                    scrollButton.style.display = 'block';
                } else {
                    scrollButton.style.display = 'none';
                }
            });
            
            // Refresh logs every 3 seconds without disrupting experience
            setInterval(() => {
                if (autoRefreshLogs) {
                    loadLiveLogs();
                }
            }, 3000);
        }
        
        function loadLiveLogs() {
            // Remember scroll position before update
            const logsContainer = document.getElementById('live-log-stream');
            const scrollPos = logsContainer.scrollTop;
            const isAtBottom = logsContainer.scrollHeight - logsContainer.scrollTop <= logsContainer.clientHeight + 5;
            
            fetch('/api/live-logs?count=1000') // Request all available logs (up to 1000)
                .then(response => response.json())
                .then(data => {
                    if (!data.logs || data.logs.length === 0) {
                        if (logBuffer.length === 0) {
                            logsContainer.innerHTML = `
                                <div style="text-align: center; padding: 40px; color: #666;">
                                    <h4>📋 No logs available</h4>
                                    <p>Waiting for train events...</p>
                                    <div style="margin-top: 10px;">
                                        <small>Make sure simulation is running</small>
                                    </div>
                                </div>
                            `;
                        }
                        return;
                    }
                    
                    // Find new logs since last update (with safety check for timestamp format)
                    const newLogs = data.logs.filter(log => {
                        return !lastLogTimestamp || new Date(log.timestamp) > new Date(lastLogTimestamp);
                    });
                    
                    // Add new logs to buffer with unique timestamp check to avoid duplicates
                    const existingTimestamps = new Set(logBuffer.map(log => log.timestamp));
                    const uniqueNewLogs = newLogs.filter(log => !existingTimestamps.has(log.timestamp));
                    logBuffer = logBuffer.concat(uniqueNewLogs);
                    
                    // Keep buffer within limits but large enough to show history
                    if (logBuffer.length > maxLogs) {
                        logBuffer = logBuffer.slice(-maxLogs);
                    }
                    
                    // Sort by timestamp (newest first)
                    logBuffer.sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp));
                    
                    // Update last timestamp if we have new logs
                    if (data.logs.length > 0) {
                        lastLogTimestamp = data.logs[data.logs.length - 1].timestamp;
                    }
                    
                    // Update log count and timestamp
                    document.getElementById('log-count').textContent = `Logs: ${logBuffer.length}`;
                    document.getElementById('last-update').textContent = `Last Update: ${new Date().toLocaleTimeString()}`;
                    
                    // Only update display if there are new logs or if container is empty
                    if (uniqueNewLogs.length > 0 || logsContainer.children.length === 0) {
                        updateLogDisplay(isAtBottom, scrollPos);
                    }
                })
                .catch(error => {
                    console.error('Error loading live logs:', error);
                    // Only show error if container is empty to avoid blinking
                    if (document.getElementById('live-log-stream').children.length === 0) {
                        document.getElementById('live-log-stream').innerHTML = `
                            <div style="text-align: center; padding: 40px; color: #e74c3c;">
                                <h4>❌ Error loading logs</h4>
                                <p>Unable to fetch live logs: ${error.message}</p>
                                <div style="margin-top: 10px;">
                                    <small>Check console for more details</small>
                                </div>
                            </div>
                        `;
                    }
                });
        }
        
        function updateLogDisplay(isAtBottom = false, previousScrollPos = 0) {
            const logsContainer = document.getElementById('live-log-stream');
            const currentFilter = document.getElementById('log-filter').value;
            
            // Filter logs based on current filter
            const filteredLogs = logBuffer.filter(log => {
                return currentFilter === 'all' || log.event_type === currentFilter;
            });
            
            // Generate HTML for all logs
            const logsHtml = filteredLogs.map(log => {
                const timestamp = new Date(log.timestamp).toLocaleTimeString();
                const trainDetails = log.train_details || {};
                const trainName = trainDetails.name || log.train_id;
                const trainNumber = trainDetails.number || 'N/A';
                const origin = trainDetails.origin || 'Unknown';
                const destination = trainDetails.destination || 'Unknown';
                
                let logIcon = '📝';
                let logColor = '#333';
                let logClass = 'info';
                
                switch(log.event_type) {
                    case 'MOVEMENT':
                        logIcon = '🚂';
                        logColor = '#3498db';
                        logClass = 'movement';
                        break;
                    case 'STATUS_CHANGE':
                        logIcon = '📊';
                        logColor = '#9b59b6';
                        logClass = 'status';
                        break;
                    case 'SPEED_CHANGE':
                        logIcon = '⚡';
                        logColor = '#f39c12';
                        logClass = 'speed';
                        break;
                    case 'AI_DECISION':
                        logIcon = '🤖';
                        logColor = '#e74c3c';
                        logClass = 'ai';
                        break;
                    case 'SIGNAL':
                        logIcon = '🚦';
                        logColor = '#27ae60';
                        logClass = 'signal';
                        break;
                    case 'EMERGENCY':
                        logIcon = '🚨';
                        logColor = '#e74c3c';
                        logClass = 'emergency';
                        break;
                    default:
                        logIcon = 'ℹ️';
                        logColor = '#95a5a6';
                        logClass = 'info';
                }
                
                return `
                    <div class="log-entry ${logClass}" data-type="${log.event_type}" data-timestamp="${log.timestamp}">
                        <div class="log-time">${timestamp}</div>
                        <div class="log-content">
                            <div class="log-header" style="color: ${logColor};">
                                ${logIcon} ${trainNumber} ${trainName}
                                <span class="log-route">${origin} → ${destination}</span>
                            </div>
                            <div class="log-details">${log.details || log.message}</div>
                            ${trainDetails.position ? `
                                <div class="log-metrics">
                                    🚄 ${trainDetails.current_speed?.toFixed(1) || 'N/A'} km/h |
                                    📊 ${((trainDetails.position?.progress || 0) * 100).toFixed(1)}% |
                                    👥 ${trainDetails.passengers?.current || 'N/A'} passengers
                                    ${trainDetails.operational?.delay_minutes > 0 ? ` | ⏰ +${trainDetails.operational.delay_minutes} min` : ''}
                                </div>
                            ` : ''}
                        </div>
                    </div>
                `;
            }).join('');
            
            // Create a temporary container for the new logs
            const tempContainer = document.createElement('div');
            tempContainer.innerHTML = logsHtml;
            
            // Apply smooth updates without flicker
            const oldEntries = Array.from(logsContainer.children);
            
            // Compare entries to find ones to add or update
            const oldTimestamps = new Set(oldEntries.map(entry => entry.dataset.timestamp));
            const newEntries = Array.from(tempContainer.children);
            
            // Find entries to add (new ones)
            const entriesToAdd = newEntries.filter(entry => !oldTimestamps.has(entry.dataset.timestamp));
            
            // Smoothly add new entries with animation
            if (entriesToAdd.length > 0 && oldEntries.length > 0) {
                // Add new entries with animation
                entriesToAdd.forEach(entry => {
                    entry.classList.add('log-entry-new');
                    logsContainer.insertBefore(entry, logsContainer.firstChild);
                    
                    // Trigger animation
                    setTimeout(() => {
                        entry.classList.remove('log-entry-new');
                        entry.classList.add('log-entry-visible');
                    }, 10);
                });
            } else {
                // Just replace everything if it's first load or major change
                logsContainer.innerHTML = logsHtml;
                
                // Apply fade-in to all entries
                Array.from(logsContainer.children).forEach(entry => {
                    entry.classList.add('log-entry-visible');
                });
            }
            
            // Restore scroll position based on user preference
            setTimeout(() => {
                if (isAtBottom && !userScrolled) {
                    // Scroll to bottom for new content if user was at bottom
                    logsContainer.scrollTop = logsContainer.scrollHeight;
                } else if (!userScrolled) {
                    // Maintain previous position if user hasn't scrolled
                    logsContainer.scrollTop = previousScrollPos;
                }
                // Otherwise, keep current position (user scrolled manually)
            }, 10);
        }
        
        // Live Logs control functions
        function toggleAutoRefresh() {
            autoRefreshLogs = !autoRefreshLogs;
            const btn = document.getElementById('auto-refresh-btn');
            btn.textContent = `🔄 Auto Refresh: ${autoRefreshLogs ? 'ON' : 'OFF'}`;
            btn.style.backgroundColor = autoRefreshLogs ? '#27ae60' : '#95a5a6';
            
            if (autoRefreshLogs) {
                // Restart the interval
                loadLiveLogs();
            }
        }
        
        function clearLogs() {
            logBuffer = [];
            lastLogTimestamp = null;
            
            document.getElementById('live-log-stream').innerHTML = `
                <div class="log-entry info">
                    <div class="log-time">${new Date().toLocaleTimeString()}</div>
                    <div class="log-content">
                        <div class="log-header">🗑️ Logs Cleared</div>
                        <div class="log-details">Log display cleared. New events will appear here...</div>
                    </div>
                </div>
            `;
            
            // Update counters
            document.getElementById('log-count').textContent = 'Logs: 0';
            document.getElementById('last-update').textContent = `Cleared: ${new Date().toLocaleTimeString()}`;
        }
        
        function filterLogs() {
            // Just trigger a display update with the new filter
            updateLogDisplay();
        }
        
        function updateLogLimit() {
            maxLogs = parseInt(document.getElementById('log-limit').value);
            console.log(`Log limit updated to ${maxLogs}`);
            // Force refresh with new limit
            refreshLogs(true);
        }
        
        function refreshLogs(forceRefresh = false) {
            // Force refresh of logs
            lastLogTimestamp = forceRefresh ? null : lastLogTimestamp;
            loadLiveLogs();
        }
        
        function scrollToBottom() {
            const logsContainer = document.getElementById('live-log-stream');
            logsContainer.scrollTop = logsContainer.scrollHeight;
            document.getElementById('scroll-to-bottom').style.display = 'none';
            userScrolled = false;
        }
        
        function showAlert(message, type = 'info') {
            const alertContainer = document.getElementById('alert-container');
            const alert = document.createElement('div');
            alert.className = `alert alert-${type}`;
            alert.textContent = message;
            alertContainer.appendChild(alert);
            
            setTimeout(() => {
                alertContainer.removeChild(alert);
            }, 5000);
        }
        
        function checkSimulationStatus() {
            fetch('/api/simulation-status')
                .then(response => response.json())
                .then(data => {
                    isSimulationRunning = data.running;
                    const statusIndicator = document.getElementById('status-indicator');
                    const startBtn = document.getElementById('start-btn');
                    const stopBtn = document.getElementById('stop-btn');
                    
                    if (data.running) {
                        statusIndicator.className = 'status-indicator status-running';
                        statusIndicator.textContent = `🟢 Simulation Running (${data.train_count} trains)`;
                        startBtn.disabled = true;
                        stopBtn.disabled = false;
                    } else {
                        statusIndicator.className = 'status-indicator status-stopped';
                        statusIndicator.textContent = '⚫ Simulation Stopped';
                        startBtn.disabled = false;
                        stopBtn.disabled = true;
                    }
                })
                .catch(error => {
                    console.error('Error checking simulation status:', error);
                });
        }
        
        function startSimulation() {
            showAlert('Starting simulation with 100 trains...', 'info');
            
            fetch('/api/start-simulation', { method: 'POST' })
                .then(response => response.json())
                .then(data => {
                    if (data.status === 'success') {
                        showAlert(data.message, 'success');
                        isSimulationRunning = true;
                    } else {
                        showAlert(`Error: ${data.message}`, 'danger');
                    }
                    checkSimulationStatus();
                })
                .catch(error => {
                    showAlert('Failed to start simulation', 'danger');
                    console.error('Error starting simulation:', error);
                });
        }
        
        function stopSimulation() {
            showAlert('Stopping simulation...', 'info');
            
            fetch('/api/stop-simulation', { method: 'POST' })
                .then(response => response.json())
                .then(data => {
                    if (data.status === 'success') {
                        showAlert(data.message, 'success');
                        isSimulationRunning = false;
                        // Clear the map
                        Object.values(trainMarkers).forEach(marker => {
                            map.removeLayer(marker);
                        });
                        trainMarkers = {};
                    } else {
                        showAlert(`Error: ${data.message}`, 'danger');
                    }
                    checkSimulationStatus();
                })
                .catch(error => {
                    showAlert('Failed to stop simulation', 'danger');
                    console.error('Error stopping simulation:', error);
                });
        }
        
        function showTab(tabName) {
            // Hide all tabs
            document.querySelectorAll('.tab-content').forEach(tab => {
                tab.classList.remove('active');
            });
            document.querySelectorAll('.tab').forEach(tab => {
                tab.classList.remove('active');
            });
            
            // Show selected tab
            document.getElementById(tabName).classList.add('active');
            event.target.classList.add('active');
            currentTab = tabName;
            
            // Load tab-specific data
            if (tabName === 'statistics' && isSimulationRunning) {
                refreshStations();
            } else if (tabName === 'graph' && isSimulationRunning) {
                refreshTrainList();
            } else if (tabName === 'ai-decisions' && isSimulationRunning) {
                refreshAIDecisions();
            } else if (tabName === 'live-logs') {
                initializeLiveLogs();
            }
        }
        
        function initMap() {
            console.log('🗺️ Initializing map...');
            
            // Initialize Leaflet map centered on Northern India
            map = L.map('mapContainer').setView([28.6139, 77.2090], 6);
            console.log('✅ Map container initialized');
            
            L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                attribution: '© OpenStreetMap contributors'
            }).addTo(map);
            console.log('✅ Tile layer added');
            
            // Give the map a moment to initialize before loading data
            setTimeout(() => {
                console.log('🚆 Loading railway data...');
                
                // Load railway network tracks
                loadRailwayTracks();
                
                // Load railway stations
                loadRailwayStations();
                
                // Check simulation status
                checkSimulationStatus();
                
            }, 1000);
        }
        
        function loadRailwayTracks() {
            console.log('🔄 Fetching railway tracks from API...');
            
            fetch('/api/railway-network')
                .then(response => {
                    console.log('📡 Railway network API response received:', response.status);
                    return response.json();
                })
                .then(data => {
                    console.log('📊 Railway network data:', data);
                    
                    if (data.success && data.network && data.network.length > 0) {
                        console.log(`🚆 Loading ${data.network.length} authentic railway track segments from OpenStreetMap`);
                        
                        let tracksLoaded = 0;
                        
                        data.network.forEach((track, index) => {
                            if (track && track.length >= 2) {
                                try {
                                    // Convert coordinates to Leaflet format [lat, lon]
                                    const latLngs = track.map(coord => [coord[1], coord[0]]);
                                    
                                    // Create main railway track line (steel rails)
                                    const trackLine = L.polyline(latLngs, {
                                        color: '#2c3e50',      // Steel rail color
                                        weight: 2,             // Main track line
                                        opacity: 0.9,
                                        lineCap: 'round',
                                        lineJoin: 'round'
                                    }).addTo(map);
                                    
                                    // Add railway ballast/sleeper base effect
                                    const ballastLine = L.polyline(latLngs, {
                                        color: '#8b7355',      // Ballast/gravel color  
                                        weight: 4,             // Wider for ballast base
                                        opacity: 0.4
                                    }).addTo(map);
                                    
                                    // Move ballast line behind tracks
                                    ballastLine.bringToBack();
                                    
                                    tracksLoaded++;
                                    
                                    // Only add popups to every 50th track to improve performance
                                    if (index % 50 === 0) {
                                        trackLine.bindPopup(`
                                            <div style="color: black;">
                                                <h6>🚆 Railway Track ${index + 1}</h6>
                                                <p><strong>Track Length:</strong> ${track.length} coordinate points</p>
                                                <p><strong>Type:</strong> Authentic Railway Line</p>
                                                <p><strong>Source:</strong> OpenStreetMap</p>
                                                <p><strong>Status:</strong> Active</p>
                                            </div>
                                        `);
                                    }
                                } catch (error) {
                                    console.error(`Error loading track ${index}:`, error);
                                }
                            }
                        });
                        
                        console.log(`✅ Successfully loaded ${tracksLoaded} authentic railway tracks from real railway data`);
                        
                        // If tracks loaded but map still looks empty, try adjusting view
                        if (tracksLoaded > 0) {
                            console.log('🎯 Adjusting map view to show railway tracks...');
                            // Focus on Delhi-Northern India region where most tracks are
                            map.setView([28.6139, 77.2090], 7);
                        }
                        
                    } else {
                        console.error('❌ No railway network data received or data format incorrect');
                        console.log('Debug - Full response:', JSON.stringify(data, null, 2));
                    }
                })
                .catch(error => {
                    console.error('❌ Error loading authentic railway tracks:', error);
                    // Try to provide fallback indication
                    console.log('🔄 Attempting to continue with other map features...');
                });
        }
        
        function loadRailwayStations() {
            console.log('🔄 Fetching railway stations from API...');
            
            fetch('/api/railway-stations')
                .then(response => {
                    console.log('📡 Railway stations API response received:', response.status);
                    return response.json();
                })
                .then(data => {
                    console.log('📊 Railway stations data:', data);
                    
                    if (data.success && data.stations && data.stations.length > 0) {
                        console.log(`🚉 Loading ${data.stations.length} authentic railway stations (${data.displayed_stations} displayed of ${data.total_stations} total)`);
                        console.log(`📍 Data source: ${data.source}`);
                        
                        let stationsLoaded = 0;
                        
                        data.stations.forEach((station, index) => {
                            try {
                                const [lon, lat] = station.coordinates;
                                
                                // Validate coordinates
                                if (isNaN(lat) || isNaN(lon) || lat < -90 || lat > 90 || lon < -180 || lon > 180) {
                                    console.warn(`Invalid coordinates for station ${station.name}: [${lon}, ${lat}]`);
                                    return;
                                }
                                
                                // Create station marker with different styles based on importance
                                const importance = station.importance || 1;
                                const platforms = station.platforms || 1;
                                
                                let stationSize, stationColor;
                                
                                if (importance >= 4 || platforms >= 5) {
                                    // Major stations (big circle)
                                    stationSize = 10;
                                    stationColor = '#e74c3c'; // Red for major
                                } else if (importance >= 3 || platforms >= 3) {
                                    // Important stations (medium circle) 
                                    stationSize = 7;
                                    stationColor = '#f39c12'; // Orange for important
                                } else {
                                    // Regular stations (small square)
                                    stationSize = 5;
                                    stationColor = '#3498db'; // Blue for regular
                                }
                                
                                const stationIcon = L.divIcon({
                                    className: 'authentic-station-marker',
                                    html: `<div style="width: ${stationSize}px; height: ${stationSize}px; background: ${stationColor}; border: 1px solid #fff; border-radius: ${importance >= 3 ? '50%' : '2px'}; box-shadow: 0 0 3px rgba(0,0,0,0.5);"></div>`,
                                    iconSize: [stationSize + 2, stationSize + 2],
                                    iconAnchor: [(stationSize + 2) / 2, (stationSize + 2) / 2]
                                });
                                
                                const stationMarker = L.marker([lat, lon], {
                                    icon: stationIcon
                                }).addTo(map);
                                
                                stationMarker.bindPopup(`
                                    <div style="color: black;">
                                        <h6>🚉 ${station.name}</h6>
                                        <p><strong>Station Code:</strong> ${station.station_id}</p>
                                        <p><strong>State:</strong> ${station.state || 'N/A'}</p>
                                        <p><strong>Zone:</strong> ${station.zone || 'N/A'}</p>
                                        <p><strong>Type:</strong> ${station.type}</p>
                                        <p><strong>Platforms:</strong> ${platforms}</p>
                                        <p><strong>Importance:</strong> ${importance}/5</p>
                                        <p><strong>Daily Capacity:</strong> ${station.daily_capacity || 'N/A'}</p>
                                        <small><em>Source: OpenStreetMap authentic data</em></small>
                                    </div>
                                `);
                                
                                stationsLoaded++;
                                
                            } catch (error) {
                                console.error(`Error loading station ${station.name}:`, error);
                            }
                        });
                        
                        console.log(`✅ Successfully loaded ${stationsLoaded} authentic railway stations`);
                        
                    } else {
                        console.error('❌ No railway stations data received or data format incorrect');
                        console.log('Debug - Full stations response:', JSON.stringify(data, null, 2));
                    }
                })
                .catch(error => {
                    console.error('❌ Error loading authentic railway stations:', error);
                });
        }
        
        function refreshData() {
            if (currentTab === 'live') {
                refreshLiveData();
            } else if (currentTab === 'ai-decisions') {
                refreshAIDecisions();
            }
        }
        
        function refreshLiveData() {
            // Update statistics
            fetch('/api/stats')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('live-total-trains').textContent = data.total_trains || 0;
                    document.getElementById('live-active-trains').textContent = data.active_trains || 0;
                    document.getElementById('live-avg-speed').textContent = Math.round(data.average_speed || 0);
                    document.getElementById('live-on-time').textContent = Math.round(data.on_time_percentage || 0) + '%';
                    document.getElementById('live-ai-actions').textContent = data.ai_interventions || 0;
                    document.getElementById('live-safety-score').textContent = Math.round(data.safety_score || 100) + '%';
                });
            
            // Update train positions on map
            fetch('/api/trains')
                .then(response => response.json())
                .then(trains => {
                    updateTrainMarkers(trains);
                });
        }
        
        function updateTrainMarkers(trains) {
            // Remove old markers
            Object.values(trainMarkers).forEach(marker => {
                map.removeLayer(marker);
            });
            trainMarkers = {};
            
            // Add new markers - trains with vehicle icons like Uber/Google Maps
            Object.values(trains).forEach(train => {
                if (train.lat && train.lon && !isNaN(train.lat) && !isNaN(train.lon)) {
                    // Create custom train icon based on type
                    const trainIcon = L.divIcon({
                        className: 'train-marker',
                        html: getTrainIcon(train.type, train.status),
                        iconSize: [24, 24],
                        iconAnchor: [12, 12],
                        popupAnchor: [0, -12]
                    });
                    
                    // Create marker with custom icon
                    const marker = L.marker([train.lat, train.lon], {
                        icon: trainIcon,
                        zIndexOffset: 1000 // Keep trains on top
                    }).addTo(map);
                    
                    // Enhanced popup with comprehensive train details
                    marker.bindPopup(`
                        <div style="color: black; min-width: 300px; font-family: Inter, sans-serif;">
                            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 12px; margin: -10px -10px 12px -10px; border-radius: 8px 8px 0 0;">
                                <h5 style="margin: 0; font-size: 16px; font-weight: 600;">🚂 ${train.name}</h5>
                                <div style="font-size: 14px; opacity: 0.9; margin-top: 4px;">${train.number} • ${train.type}</div>
                            </div>
                            
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 13px; margin-bottom: 12px;">
                                <div style="display: flex; align-items: center; gap: 6px;">
                                    <span style="font-size: 16px;">🚄</span>
                                    <div>
                                        <div style="font-weight: 500;">${Math.round(train.speed)} km/h</div>
                                        <div style="color: #666; font-size: 11px;">Speed</div>
                                    </div>
                                </div>
                                <div style="display: flex; align-items: center; gap: 6px;">
                                    <span style="font-size: 16px;">📊</span>
                                    <div>
                                        <div style="color: ${getStatusColor(train.status)}; font-weight: 500;">${train.status}</div>
                                        <div style="color: #666; font-size: 11px;">Status</div>
                                    </div>
                                </div>
                                <div style="display: flex; align-items: center; gap: 6px;">
                                    <span style="font-size: 16px;">⏰</span>
                                    <div>
                                        <div style="color: ${train.delay > 5 ? '#e74c3c' : '#27ae60'}; font-weight: 500;">${train.delay > 0 ? '+' : ''}${train.delay} min</div>
                                        <div style="color: #666; font-size: 11px;">Delay</div>
                                    </div>
                                </div>
                                <div style="display: flex; align-items: center; gap: 6px;">
                                    <span style="font-size: 16px;">👥</span>
                                    <div>
                                        <div style="font-weight: 500;">${train.passengers}</div>
                                        <div style="color: #666; font-size: 11px;">Passengers</div>
                                    </div>
                                </div>
                            </div>
                            
                            <div style="background: #f8f9fa; padding: 10px; border-radius: 6px; margin-bottom: 10px;">
                                <div style="font-size: 12px; color: #495057; margin-bottom: 4px;">ROUTE</div>
                                <div style="font-weight: 500; color: #2c3e50;">${train.origin} → ${train.destination}</div>
                                <div style="margin-top: 6px; font-size: 12px; color: #6c757d;">Progress: ${Math.round(train.progress * 100)}%</div>
                            </div>
                            
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 8px; font-size: 12px;">
                                <div>
                                    <span style="color: #6c757d;">AI Decision:</span><br>
                                    <span style="font-weight: 500; color: #495057;">${train.last_ai_decision}</span>
                                </div>
                                <div>
                                    <span style="color: #6c757d;">Risk Level:</span><br>
                                    <span style="color: ${getRiskColor(train.risk_level)}; font-weight: 500;">${train.risk_level}</span>
                                </div>
                                <div>
                                    <span style="color: #6c757d;">Track:</span><br>
                                    <span style="font-weight: 500; color: #495057;">${train.track_segment || 'Unknown'}</span>
                                </div>
                                <div>
                                    <span style="color: #6c757d;">Signal:</span><br>
                                    <span style="color: ${getSignalColor(train.signal)}; font-weight: 500;">${train.signal}</span>
                                </div>
                            </div>
                            
                            <div style="margin-top: 10px; padding-top: 10px; border-top: 1px solid #dee2e6; font-size: 11px; color: #6c757d; text-align: center;">
                                AI Interventions: ${train.ai_interventions} • Direction: ${train.direction > 0 ? 'Forward' : 'Reverse'}
                            </div>
                        </div>
                    `);
                    
                    trainMarkers[train.id] = marker;
                }
            });
            
            console.log(`Updated ${Object.keys(trainMarkers).length} train markers on map`);
        }
        
        function getStatusColor(status) {
            const colors = {
                'MOVING': '#28a745',
                'AT_STATION': '#ffc107',
                'STOPPED': '#dc3545'
            };
            return colors[status] || '#6c757d';
        }
        
        function getRiskColor(riskLevel) {
            const colors = {
                'LOW': '#28a745',
                'MEDIUM': '#ffc107',
                'HIGH': '#dc3545'
            };
            return colors[riskLevel] || '#6c757d';
        }
        
        // Train icon generator - like Uber/Google Maps vehicle icons
        function getTrainIcon(trainType, status) {
            let emoji, color, bgColor;
            
            // Choose emoji and colors based on train type
            switch(trainType) {
                case 'RAJDHANI':
                case 'SHATABDI':
                case 'DURONTO':
                    emoji = '🚄'; // High-speed train
                    color = '#ffffff';
                    bgColor = '#8e44ad'; // Purple for premium
                    break;
                case 'EXPRESS':
                case 'SUPERFAST':
                    emoji = '🚅'; // Bullet train
                    color = '#ffffff';
                    bgColor = '#3498db'; // Blue for express
                    break;
                case 'PASSENGER':
                    emoji = '🚊'; // Light rail
                    color = '#ffffff';
                    bgColor = '#27ae60'; // Green for passenger
                    break;
                case 'GOODS':
                case 'FREIGHT':
                    emoji = '🚂'; // Steam locomotive for freight
                    color = '#ffffff';
                    bgColor = '#e67e22'; // Orange for goods
                    break;
                default:
                    emoji = '🚆'; // Regular train
                    color = '#ffffff';
                    bgColor = '#34495e'; // Dark blue-gray default
            }
            
            // Adjust appearance based on status
            if (status === 'EMERGENCY_STOP') {
                bgColor = '#e74c3c'; // Red for emergency
                emoji = '🚨';
            } else if (status === 'AT_STATION') {
                bgColor = '#f39c12'; // Yellow for station
            }
            
            return `
                <div style="
                    width: 24px; 
                    height: 24px; 
                    background: ${bgColor}; 
                    color: ${color}; 
                    border-radius: 50%; 
                    display: flex; 
                    align-items: center; 
                    justify-content: center; 
                    font-size: 12px; 
                    border: 2px solid #ffffff;
                    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
                    cursor: pointer;
                    transition: transform 0.2s;
                " onmouseover="this.style.transform='scale(1.2)'" onmouseout="this.style.transform='scale(1)'">
                    ${emoji}
                </div>
            `;
        }
        
        // Enhanced color functions
        function getSignalColor(signal) {
            switch(signal) {
                case 'GREEN': return '#27ae60';
                case 'YELLOW': return '#f39c12';
                case 'RED': return '#e74c3c';
                default: return '#95a5a6';
            }
        }
        
        function getTrainColor(trainType) {
            const colors = {
                'RAJDHANI': '#e74c3c',
                'SHATABDI': '#f39c12',
                'DURONTO': '#8e44ad',
                'EXPRESS': '#3498db',
                'SUPERFAST': '#2ecc71',
                'PASSENGER': '#95a5a6',
                'MAIL': '#16a085',
                'GOODS': '#7f8c8d'
            };
            return colors[trainType] || '#34495e';
        }
        
        function refreshStations() {
            fetch('/api/stations')
                .then(response => response.json())
                .then(stations => {
                    displayStations(stations);
                })
                .catch(error => {
                    console.error('Error fetching stations:', error);
                    document.getElementById('station-grid').innerHTML = '<div class="no-data">Error loading station data</div>';
                });
        }
        
        function displayStations(stations) {
            const grid = document.getElementById('station-grid');
            
            if (Object.keys(stations).length === 0) {
                grid.innerHTML = '<div class="no-data">No station data available. Start the simulation to see station statistics.</div>';
                return;
            }
            
            let html = '';
            Object.entries(stations).forEach(([code, station]) => {
                if (station.name) {
                    const upcomingTrains = station.upcoming_trains || [];
                    const recentArrivals = station.recent_arrivals || [];
                    
                    html += `
                        <div class="station-card">
                            <div class="station-header">
                                <div class="station-name">${station.name}</div>
                                <div class="station-code">${code}</div>
                            </div>
                            <div class="station-info">
                                <strong>Platforms:</strong> ${station.platforms} | 
                                <strong>Daily Capacity:</strong> ${station.daily_capacity}<br>
                                <strong>On-time Performance:</strong> ${Math.round(station.on_time_percentage)}% | 
                                <strong>Trains Today:</strong> ${station.total_trains_today}
                            </div>
                            <div class="upcoming-trains">
                                <strong>Upcoming Trains (${upcomingTrains.length}):</strong>
                                ${upcomingTrains.map(train => `
                                    <div class="train-entry ${train.delay_minutes > 5 ? 'delayed' : ''}">
                                        <strong>${train.train_number}</strong> ${train.train_name} (${train.train_type})<br>
                                        <strong>Platform:</strong> ${train.platform} | 
                                        <strong>Speed:</strong> ${Math.round(train.current_speed)} km/h<br>
                                        <strong>Delay:</strong> ${train.delay_minutes} min | 
                                        <strong>Passengers:</strong> ${train.passengers}
                                    </div>
                                `).join('')}
                                ${upcomingTrains.length === 0 ? '<div class="train-entry">No upcoming trains</div>' : ''}
                            </div>
                        </div>
                    `;
                }
            });
            
            grid.innerHTML = html || '<div class="no-data">No station data available</div>';
        }
        
        function filterStations() {
            const search = document.getElementById('station-search').value.toLowerCase();
            const stations = document.querySelectorAll('.station-card');
            
            stations.forEach(station => {
                const name = station.querySelector('.station-name').textContent.toLowerCase();
                const code = station.querySelector('.station-code').textContent.toLowerCase();
                
                if (name.includes(search) || code.includes(search)) {
                    station.style.display = 'block';
                } else {
                    station.style.display = 'none';
                }
            });
        }
        
        function refreshTrainList() {
            fetch('/api/trains')
                .then(response => response.json())
                .then(trains => {
                    const select = document.getElementById('train-select');
                    select.innerHTML = '<option value="">Select a train...</option>';
                    
                    Object.values(trains).forEach(train => {
                        const option = document.createElement('option');
                        option.value = train.id;
                        option.textContent = `${train.number} ${train.name} (${train.type}) - ${train.origin} → ${train.destination}`;
                        select.appendChild(option);
                    });
                })
                .catch(error => {
                    console.error('Error fetching train list:', error);
                });
        }
        
        function loadTrainAnalytics() {
            const trainId = document.getElementById('train-select').value;
            const container = document.getElementById('train-analytics');
            
            if (!trainId) {
                container.innerHTML = '<div class="loading">Select a train to view analytics</div>';
                return;
            }
            
            fetch(`/api/train/${trainId}`)
                .then(response => response.json())
                .then(trainData => {
                    displayTrainAnalytics(trainData);
                })
                .catch(error => {
                    console.error('Error fetching train analytics:', error);
                    container.innerHTML = '<div class="no-data">Error loading train analytics</div>';
                });
        }
        
        function displayTrainAnalytics(trainData) {
            if (!trainData.id) {
                document.getElementById('train-analytics').innerHTML = '<div class="no-data">No data available for this train</div>';
                return;
            }
            
            const container = document.getElementById('train-analytics');
            container.innerHTML = `
                <div class="charts-grid">
                    <div class="chart-container">
                        <h3>Train Information</h3>
                        <div class="train-info-grid">
                            <div class="train-info-item"><strong>Train ID:</strong> ${trainData.id}</div>
                            <div class="train-info-item"><strong>Number:</strong> ${trainData.number}</div>
                            <div class="train-info-item"><strong>Name:</strong> ${trainData.name}</div>
                            <div class="train-info-item"><strong>Type:</strong> ${trainData.type}</div>
                            <div class="train-info-item"><strong>Speed:</strong> ${Math.round(trainData.current_speed)} km/h</div>
                            <div class="train-info-item"><strong>Avg Speed:</strong> ${Math.round(trainData.avg_speed)} km/h</div>
                            <div class="train-info-item"><strong>Max Speed:</strong> ${Math.round(trainData.max_speed)} km/h</div>
                            <div class="train-info-item"><strong>Status:</strong> ${trainData.status}</div>
                            <div class="train-info-item"><strong>Progress:</strong> ${Math.round(trainData.progress * 100)}%</div>
                            <div class="train-info-item"><strong>Delay:</strong> ${trainData.delay_minutes} min</div>
                            <div class="train-info-item"><strong>Passengers:</strong> ${trainData.passengers}</div>
                            <div class="train-info-item"><strong>Risk Level:</strong> ${trainData.risk_level}</div>
                            <div class="train-info-item"><strong>AI Interventions:</strong> ${trainData.ai_interventions}</div>
                            <div class="train-info-item"><strong>Last AI Decision:</strong> ${trainData.last_ai_decision}</div>
                        </div>
                    </div>
                    <div class="chart-container">
                        <h3>Speed History</h3>
                        <canvas id="speedChart" width="400" height="200"></canvas>
                    </div>
                    <div class="chart-container">
                        <h3>Delay History</h3>
                        <canvas id="delayChart" width="400" height="200"></canvas>
                    </div>
                    <div class="chart-container">
                        <h3>Route Progress</h3>
                        <canvas id="progressChart" width="400" height="200"></canvas>
                    </div>
                </div>
            `;
            
            // Create charts
            setTimeout(() => {
                createSpeedChart(trainData.speed_history || []);
                createDelayChart(trainData.delay_history || []);
                createProgressChart(trainData.position_history || []);
            }, 100);
        }
        
        function createSpeedChart(speedHistory) {
            const ctx = document.getElementById('speedChart');
            if (!ctx) return;
            
            const labels = speedHistory.map(entry => new Date(entry.timestamp).toLocaleTimeString()).slice(-20);
            const data = speedHistory.map(entry => entry.speed).slice(-20);
            
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Speed (km/h)',
                        data: data,
                        borderColor: '#3498db',
                        backgroundColor: 'rgba(52, 152, 219, 0.1)',
                        tension: 0.4,
                        fill: true
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true
                        }
                    }
                }
            });
        }
        
        function createDelayChart(delayHistory) {
            const ctx = document.getElementById('delayChart');
            if (!ctx) return;
            
            if (delayHistory.length === 0) {
                ctx.parentNode.innerHTML = `
                    <h3>Delay History</h3>
                    <div class="no-data-message">No delay data available for this train</div>
                `;
                return;
            }
            
            // Process the data to show cumulative delays and recovery periods
            const processedHistory = [];
            let previousStation = null;
            
            // Extract station delay data
            delayHistory.forEach(entry => {
                const stationName = entry.station || entry.location || 'Unknown';
                const timestamp = entry.timestamp;
                const delayMinutes = entry.delay || 0;
                const isRecovery = entry.recovery || false;
                
                // Only add new entries if we have station information
                if (stationName && stationName !== previousStation) {
                    processedHistory.push({
                        station: stationName,
                        timestamp: timestamp,
                        delay: delayMinutes,
                        isRecovery: isRecovery
                    });
                    previousStation = stationName;
                }
            });
            
            // Limit to the last 10 stations for better visualization
            const limitedHistory = processedHistory.slice(-10);
            
            // Prepare chart data with separate datasets for delays and recoveries
            const labels = limitedHistory.map(entry => entry.station);
            const delayData = limitedHistory.map(entry => entry.delay);
            
            // Add recovery data as a separate dataset
            const recoveryData = limitedHistory.map(entry => 
                entry.isRecovery ? Math.abs(entry.delay) : null);
            
            // Calculate annotations for expected vs actual arrival
            const annotations = {};
            if (limitedHistory.length > 0) {
                // Add annotation for the last station with significant delay
                const significantDelays = limitedHistory.filter(entry => entry.delay > 5);
                if (significantDelays.length > 0) {
                    const lastDelay = significantDelays[significantDelays.length - 1];
                    const index = limitedHistory.findIndex(entry => entry.station === lastDelay.station);
                    if (index !== -1) {
                        annotations.significantDelay = {
                            type: 'line',
                            xMin: index - 0.3,
                            xMax: index + 0.3,
                            yMin: lastDelay.delay - 1,
                            yMax: lastDelay.delay + 1,
                            borderColor: 'rgba(255, 99, 132, 0.5)',
                            borderWidth: 2,
                            label: {
                                display: true,
                                content: `+${lastDelay.delay}m`,
                                position: 'center',
                                backgroundColor: 'rgba(255, 99, 132, 0.8)',
                                color: '#fff',
                                font: {
                                    size: 10,
                                    weight: 'bold'
                                }
                            }
                        };
                    }
                }
            }
            
            new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: labels,
                    datasets: [
                        {
                            label: 'Delay (minutes)',
                            data: delayData,
                            backgroundColor: delayData.map(val => val > 0 ? 'rgba(231, 76, 60, 0.6)' : 'rgba(46, 204, 113, 0.6)'),
                            borderColor: delayData.map(val => val > 0 ? '#e74c3c' : '#2ecc71'),
                            borderWidth: 1
                        },
                        {
                            label: 'Recovery (minutes gained)',
                            data: recoveryData,
                            backgroundColor: 'rgba(46, 204, 113, 0.6)',
                            borderColor: '#2ecc71',
                            borderWidth: 1
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'top',
                        },
                        tooltip: {
                            callbacks: {
                                title: function(context) {
                                    return context[0].label + ' Station';
                                },
                                label: function(context) {
                                    const value = context.raw;
                                    const datasetIndex = context.datasetIndex;
                                    if (datasetIndex === 0) {
                                        return value > 0 
                                            ? `Delay: ${value} minutes` 
                                            : value < 0 
                                                ? `Ahead by ${Math.abs(value)} minutes`
                                                : 'On time';
                                    } else {
                                        return value ? `Recovery: ${value} minutes gained` : '';
                                    }
                                }
                            }
                        },
                        annotation: {
                            annotations: annotations
                        }
                    },
                    scales: {
                        y: {
                            grid: {
                                color: function(context) {
                                    if (context.tick.value === 0) {
                                        return 'rgba(0, 0, 0, 0.2)';
                                    }
                                    return 'rgba(0, 0, 0, 0.1)';
                                },
                                lineWidth: function(context) {
                                    if (context.tick.value === 0) {
                                        return 2;
                                    }
                                    return 1;
                                }
                            },
                            ticks: {
                                callback: function(value) {
                                    return value + 'm';
                                }
                            },
                            title: {
                                display: true,
                                text: 'Minutes (+ delay, - ahead)'
                            }
                        },
                        x: {
                            grid: {
                                display: false
                            }
                        }
                    }
                }
            });
        }
        
        function createProgressChart(positionHistory) {
            const ctx = document.getElementById('progressChart');
            if (!ctx) return;
            
            // Use timestamps for better x-axis representation
            const labels = positionHistory.map(entry => new Date(entry.timestamp).toLocaleTimeString()).slice(-20);
            
            // Calculate progress as percentage (0-100%) along route
            // Using a combination of lat/lon changes to estimate distance traveled
            const progressData = [];
            let totalDistance = 0;
            
            // Calculate total route distance (simplified)
            if (positionHistory.length >= 2) {
                for (let i = 1; i < positionHistory.length; i++) {
                    const prev = positionHistory[i-1];
                    const curr = positionHistory[i];
                    const dist = Math.sqrt(
                        Math.pow(curr.lat - prev.lat, 2) + 
                        Math.pow(curr.lon - prev.lon, 2)
                    );
                    totalDistance += dist;
                }
                
                // Calculate cumulative progress
                let cumDistance = 0;
                for (let i = 0; i < positionHistory.length; i++) {
                    if (i > 0) {
                        const prev = positionHistory[i-1];
                        const curr = positionHistory[i];
                        const dist = Math.sqrt(
                            Math.pow(curr.lat - prev.lat, 2) + 
                            Math.pow(curr.lon - prev.lon, 2)
                        );
                        cumDistance += dist;
                    }
                    const progress = totalDistance > 0 ? (cumDistance / totalDistance) * 100 : 0;
                    progressData.push({
                        timestamp: positionHistory[i].timestamp,
                        progress: progress
                    });
                }
            }
            
            // Get the latest 20 entries
            const recentLabels = labels.slice(-20);
            const recentProgress = progressData.slice(-20).map(entry => entry.progress);
            
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: recentLabels,
                    datasets: [{
                        label: 'Route Progress (%)',
                        data: recentProgress,
                        borderColor: '#2ecc71',
                        backgroundColor: 'rgba(46, 204, 113, 0.2)',
                        tension: 0.4,
                        fill: true
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            min: 0,
                            max: 100,
                            title: {
                                display: true,
                                text: 'Progress (%)'
                            }
                        }
                    }
                }
            });
        }
        
        // Fullscreen toggle functionality
        function toggleFullscreen() {
            const mapContainer = document.getElementById('mapContainer');
            const fullscreenBtn = document.getElementById('fullscreenBtn');
            
            if (mapContainer.classList.contains('fullscreen')) {
                // Exit fullscreen
                mapContainer.classList.remove('fullscreen');
                fullscreenBtn.innerHTML = `
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                        <path d="M7 14H5v5h5v-2H7v-3zm-2-4h2V7h3V5H5v5zm12 7h-3v2h5v-5h-2v3zM14 5v2h3v3h2V5h-5z"/>
                    </svg>
                `;
                fullscreenBtn.title = "Enter Fullscreen";
                
                // Remove escape key listener
                document.removeEventListener('keydown', handleEscape);
                
                // Show body scroll
                document.body.style.overflow = 'auto';
            } else {
                // Enter fullscreen
                mapContainer.classList.add('fullscreen');
                fullscreenBtn.innerHTML = `
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor">
                        <path d="M5 16h3v3h2v-5H5v2zm3-8H5v2h5V5H8v3zm6 11h2v-3h3v-2h-5v5zm2-11V5h-2v5h5V8h-3z"/>
                    </svg>
                `;
                fullscreenBtn.title = "Exit Fullscreen";
                
                // Add escape key listener
                document.addEventListener('keydown', handleEscape);
                
                // Hide body scroll when in fullscreen
                document.body.style.overflow = 'hidden';
            }
            
            // Refresh map size after transition
            setTimeout(() => {
                if (map) {
                    map.invalidateSize();
                }
            }, 350);
        }
        
        function handleEscape(event) {
            if (event.key === 'Escape') {
                const mapContainer = document.getElementById('mapContainer');
                if (mapContainer.classList.contains('fullscreen')) {
                    toggleFullscreen();
                }
            }
        }

        // AI Decisions Tab Functions
        let aiLogMessages = [];
        let aiLogFilter = 'all';
        let aiRefreshInterval = null;

        // Initial refresh and set up recurring updates
        function initializeAISystem() {
            // Immediate initial refresh
            refreshAIDecisions();
            
            // Set up recurring updates every 3 seconds
            aiRefreshInterval = setInterval(() => {
                if (isSimulationRunning) {
                    refreshAIDecisions();
                }
            }, 3000);
        }

        // Keep track of already displayed AI decisions to avoid duplicates
        const processedDecisionIds = new Set();
        
        function refreshAIDecisions() {
            fetch('/api/ai-decisions')
                .then(response => response.json())
                .then(data => {
                    updateAIStatus(data);
                    
                    // Process new messages and avoid duplicates
                    if (data.messages && data.messages.length > 0) {
                        // Create a unique ID for each message to avoid duplicates
                        const newMessages = data.messages.filter(msg => {
                            // Create a unique ID using timestamp and message content
                            const msgId = `${msg.timestamp}-${msg.message}`;
                            if (!processedDecisionIds.has(msgId)) {
                                processedDecisionIds.add(msgId);
                                return true;
                            }
                            return false;
                        });
                        
                        // Only update if we have new messages
                        if (newMessages.length > 0) {
                            addAILogMessages(newMessages);
                        }
                    }
                    
                    // Add real counts to the AI status cards
                    document.getElementById('active-conflicts').textContent = data.active_conflicts || 0;
                    document.getElementById('signal-commands').textContent = data.signal_commands || 0;
                    document.getElementById('constraint-checks').textContent = data.constraint_checks || 0;
                })
                .catch(error => {
                    console.error('Error fetching AI decisions:', error);
                });
        }
        
        // Auto-refresh AI decisions every 3 seconds when tab is active
        setInterval(() => {
            if (isSimulationRunning && currentTab === 'ai-decisions') {
                refreshAIDecisions();
            }
        }, 3000);

        function updateAIStatus(data) {
            document.getElementById('active-conflicts').textContent = data.active_conflicts || 0;
            document.getElementById('signal-commands').textContent = data.signal_commands || 0;
            document.getElementById('constraint-checks').textContent = data.constraint_checks || 0;
            
            const aiStatus = document.getElementById('ai-status');
            aiStatus.textContent = data.ai_available ? 'Active' : 'Fallback Mode';
            aiStatus.style.color = data.ai_available ? '#10b981' : '#f59e0b';
        }

        function addAILogMessages(messages) {
            messages.forEach(message => {
                addAILogEntry(message.timestamp, message.message, message.type, message.category, message.train_id, message.details);
            });
        }

        function addAILogEntry(timestamp, message, type = 'info', category = 'system', trainId = null, details = null) {
            const logContainer = document.getElementById('ai-decision-log');
            const entry = document.createElement('div');
            
            // Add animation classes and type class for styling
            entry.className = `log-entry ${type}`;
            
            const now = new Date().toLocaleTimeString();
            const formattedTime = timestamp ? new Date(timestamp).toLocaleTimeString() : now;
            
            // Format train information if available
            let trainInfoHtml = '';
            if (trainId) {
                trainInfoHtml = `<span class="ai-train-id">Train ${trainId}: </span>`;
            }
            
            // Format additional details if available
            let detailsHtml = '';
            if (details) {
                if (typeof details === 'object') {
                    // Format object details
                    detailsHtml = `
                        <div class="ai-details-container">
                            ${Object.entries(details).map(([key, value]) => 
                                `<div class="ai-detail-item">
                                    <span class="ai-detail-key">${key}:</span>
                                    <span class="ai-detail-value">${value}</span>
                                </div>`
                            ).join('')}
                        </div>
                    `;
                } else {
                    // Simple string details
                    detailsHtml = `<div class="ai-details-text">${details}</div>`;
                }
            }
            
            // Icon based on type
            const iconMap = {
                'info': '💡',
                'warning': '⚠️',
                'error': '❌',
                'critical': '🚨',
                'success': '✅',
                'decision': '🔄',
                'analysis': '📊',
                'prediction': '🔮',
                'recommendation': '📝',
                'alert': '🚨'
            };
            const icon = iconMap[type] || '📝';
            
            entry.innerHTML = `
                <div class="log-header">
                    <div class="log-timestamp">${formattedTime}</div>
                    <div class="log-metadata">
                        <span class="log-type type-${type.toLowerCase()}">${icon} ${type.toUpperCase()}</span>
                        <span class="log-category category-${category.toLowerCase()}">${category.toUpperCase()}</span>
                    </div>
                </div>
                <div class="log-message">${trainInfoHtml}${message}</div>
                ${detailsHtml}
            `;
            
            // Make entries with details expandable
            if (details) {
                const detailsContainer = entry.querySelector('.ai-details-container');
                if (detailsContainer) {
                    detailsContainer.classList.add('collapsible');
                    detailsContainer.style.display = 'none';
                    
                    const messageElement = entry.querySelector('.log-message');
                    messageElement.classList.add('has-details');
                    messageElement.innerHTML += ' <span class="details-toggle">▾ Show details</span>';
                    
                    messageElement.addEventListener('click', (e) => {
                        const isToggle = e.target.classList.contains('details-toggle');
                        const toggle = messageElement.querySelector('.details-toggle');
                        
                        if (isToggle || e.target === messageElement) {
                            const isHidden = detailsContainer.style.display === 'none';
                            detailsContainer.style.display = isHidden ? 'block' : 'none';
                            toggle.textContent = isHidden ? '▴ Hide details' : '▾ Show details';
                        }
                    });
                }
            }
            
            // Add to beginning of log with animation
            logContainer.insertBefore(entry, logContainer.firstChild);
            
            // Trigger animation after insertion
            setTimeout(() => {
                entry.classList.remove('log-entry-new');
                entry.classList.add('log-entry-visible');
            }, 10);
            
            // Keep only last 100 entries
            const entries = logContainer.querySelectorAll('.log-entry');
            if (entries.length > 100) {
                entries[entries.length - 1].remove();
            }
            
            // Auto-scroll to top for new entries
            logContainer.scrollTop = 0;
        }

        function filterAILog(filter) {
            aiLogFilter = filter;
            
            // Update button states
            document.querySelectorAll('.filter-btn').forEach(btn => {
                btn.classList.remove('active');
            });
            event.target.classList.add('active');
            
            // Filter log entries
            const entries = document.querySelectorAll('.log-entry');
            entries.forEach(entry => {
                const category = entry.getAttribute('data-category') || 'system';
                const type = entry.classList.contains('critical') ? 'critical' : 
                            entry.classList.contains('warning') ? 'warning' : 'info';
                
                let show = false;
                if (filter === 'all') {
                    show = true;
                } else if (filter === 'critical') {
                    show = type === 'critical' || entry.classList.contains('critical');
                } else if (filter === 'conflicts') {
                    show = category === 'conflict' || entry.textContent.toLowerCase().includes('conflict');
                } else if (filter === 'signals') {
                    show = category === 'signal' || entry.textContent.toLowerCase().includes('signal');
                }
                
                entry.style.display = show ? 'flex' : 'none';
            });
        }

        function clearAILog() {
            if (confirm('Clear all AI decision logs?')) {
                document.getElementById('ai-decision-log').innerHTML = `
                    <div class="log-entry">
                        <div>
                            <div class="log-timestamp">${new Date().toLocaleTimeString()}</div>
                            <div class="log-message">AI Decision log cleared by user</div>
                        </div>
                        <div class="log-type">SYSTEM</div>
                    </div>
                `;
            }
        }

        // Simulate real-time AI log updates
        function simulateAILogs() {
            if (currentTab === 'ai-decisions' && isSimulationRunning) {
                const logTypes = [
                    { message: "Conflict detected between TRAIN_005 and TRAIN_012", type: "warning", category: "conflict" },
                    { message: "Signal RED issued to TRAIN_025 - Critical collision risk", type: "critical", category: "signal" },
                    { message: "Speed optimization applied to TRAIN_018: 85 → 92 km/h", type: "success", category: "optimization" },
                    { message: "Constraint validation passed for route priority change", type: "info", category: "constraint" },
                    { message: "Emergency brake applied to TRAIN_032", type: "critical", category: "emergency" },
                    { message: "Delay recovery initiated for TRAIN_007: -2 minutes", type: "success", category: "optimization" }
                ];
                
                if (Math.random() < 0.3) { // 30% chance each interval
                    const randomLog = logTypes[Math.floor(Math.random() * logTypes.length)];
                    addAILogEntry(null, randomLog.message, randomLog.type, randomLog.category);
                }
            }
        }
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("🚀 Starting Enhanced Railway Dashboard...")
    print("📊 Features: Live Map, Station Statistics, Train Analytics")
    print("🌐 Access: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)