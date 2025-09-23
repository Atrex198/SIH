#!/usr/bin/env python3
"""
Live Railway AI Simulation with Moving Trains
Real-time visualization of 30-40 trains with AI decision making
"""

from flask import Flask, render_template_string, jsonify
import json
import os
import random
import time
import threading
import math
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import numpy as np

# Import Hybrid AI System
try:
    from hybrid_ai_system import get_hybrid_ai
    HYBRID_AI_AVAILABLE = True
    hybrid_ai = get_hybrid_ai()
    print("🎯 Hybrid AI System: LOADED (GNN + RL + OR)")
    print("📋 Architecture: AI Proposes, OR Disposes")
except ImportError as e:
    HYBRID_AI_AVAILABLE = False
    hybrid_ai = None
    print(f"❌ Hybrid AI System: NOT AVAILABLE ({e})")

# Fallback to simple RL enhancer if hybrid AI fails
try:
    from simple_rl_enhancer import rl_enhancer
    RL_ENHANCEMENT_AVAILABLE = True
    print("🤖 Fallback RL Enhancement: LOADED")
except ImportError:
    RL_ENHANCEMENT_AVAILABLE = False
    rl_enhancer = None
    print("📋 Fallback RL Enhancement: NOT AVAILABLE")

app = Flask(__name__)

# Global simulation state
simulation_state = {
    'trains': {},
    'railway_network': None,
    'stations': [],  # Add stations list
    'ai_decisions': [],
    'running': False,
    'stats': {
        'total_trains': 0,
        'active_trains': 0,
        'collisions_prevented': 0,
        'ai_interventions': 0,
        'average_speed': 0,
        'on_time_percentage': 0,
        'safety_score': 100.0
    }
}

class Train:
    """Individual train with AI decision making and station scheduling"""
    
    def __init__(self, train_id: str, train_type: str, route_coords: List, start_pos: int = 0):
        self.id = train_id
        self.type = train_type
        self.route_coords = route_coords
        self.position_index = start_pos
        self.speed = self._get_base_speed()
        self.max_speed = self._get_max_speed()
        self.status = 'MOVING'
        self.delay_minutes = random.randint(0, 8)  # Reduced from 0-15 for better on-time performance
        self.direction = 1  # 1 forward, -1 backward
        self.last_decision = 'MAINTAIN_SPEED'
        self.risk_level = 'LOW'
        self.passengers = random.randint(50, 1200)
        self.fuel_efficiency = random.uniform(0.7, 1.0)
        
        # Station and scheduling information
        self.origin_station, self.destination_station = self._assign_stations()
        self.scheduled_departure = datetime.now() + timedelta(minutes=random.randint(-30, 60))
        self.scheduled_arrival = self.scheduled_departure + timedelta(minutes=random.randint(60, 480))
        self.current_destination_index = len(route_coords) - 1 if self.direction == 1 else 0
        self.has_arrived = False
        self.journey_progress = 0.0  # 0.0 to 1.0
        
    def _assign_stations(self):
        """Assign realistic Indian railway stations as origin and destination"""
        major_stations = [
            ('New Delhi', 'DEL'), ('Mumbai Central', 'BCT'), ('Chennai Central', 'MAS'),
            ('Kolkata', 'HWH'), ('Bangalore City', 'SBC'), ('Hyderabad', 'HYB'),
            ('Pune Junction', 'PUNE'), ('Ahmedabad', 'ADI'), ('Jaipur', 'JP'),
            ('Lucknow', 'LJN'), ('Patna Junction', 'PNBE'), ('Bhopal', 'BPL'),
            ('Indore', 'INDB'), ('Kanpur Central', 'CNB'), ('Agra Cantt', 'AGC'),
            ('Gwalior', 'GWL'), ('Ujjain', 'UJN'), ('Kota Junction', 'KOTA'),
            ('Jodhpur', 'JU'), ('Bikaner', 'BKN'), ('Ajmer', 'AII'),
            ('Udaipur City', 'UDZ'), ('Nagpur', 'NGP'), ('Raipur', 'R'),
            ('Bilaspur', 'BSP'), ('Durg', 'DURG'), ('Bhilai', 'BIA'),
            ('Rourkela', 'ROU'), ('Bhubaneswar', 'BBS'), ('Mysore', 'MYS'),
            ('Trivandrum Central', 'TVC'), ('Cochin', 'ERS'), ('Mangalore', 'MAQ'),
            ('Hubli', 'UBL'), ('Belgaum', 'BGM'), ('Surat', 'ST'),
            ('Vadodara', 'BRC'), ('Rajkot', 'RJT'), ('Amritsar', 'ASR')
        ]
        
        # Select random origin and destination
        origin = random.choice(major_stations)
        destination = random.choice([s for s in major_stations if s != origin])
        
        return origin, destination
        
    def _get_base_speed(self) -> float:
        """Get base speed based on train type"""
        speeds = {
            'RAJDHANI': random.uniform(110, 130),
            'SHATABDI': random.uniform(100, 120),
            'EXPRESS': random.uniform(80, 100),
            'PASSENGER': random.uniform(40, 60),
            'FREIGHT': random.uniform(50, 70),
            'METRO': random.uniform(60, 80)
        }
        return speeds.get(self.type, 60.0)
    
    def _get_max_speed(self) -> float:
        """Get maximum speed for train type"""
        return self.speed * 1.3
    
    def get_current_position(self) -> Tuple[float, float]:
        """Get current geographical position"""
        if not self.route_coords or self.position_index >= len(self.route_coords):
            return (0.0, 0.0)
        
        coord = self.route_coords[self.position_index]
        return (coord[1], coord[0])  # lat, lon
    
    def move(self) -> bool:
        """Move train along route towards destination"""
        if self.status == 'EMERGENCY_STOP':
            # Trains in emergency stop can resume after some time
            if random.random() < 0.6:  # 60% chance to resume each update (much higher)
                self.status = 'MOVING'
                self.speed = max(30, self.speed * 1.1)  # Resume at higher speed
            return True
            
        if self.status != 'MOVING' or not self.route_coords:
            return False
        
        # Check if train has reached destination
        if self.has_arrived:
            return self._handle_arrival()
        
        # Balanced movement - more responsive for better visualization
        speed_factor = self.speed / 120.0  # Higher responsiveness (lower denominator)
        movement_probability = max(0.5, min(0.8, speed_factor))  # 50% to 80% chance to move (higher)
        
        # Move based on probability - much more responsive
        if random.random() < movement_probability:
            steps = 1
            old_position = self.position_index
            self.position_index += steps * self.direction
            
            # Update journey progress
            self.journey_progress = abs(self.position_index) / max(1, len(self.route_coords) - 1)
        
        # Check if reached destination (end of route)
        if self.position_index >= len(self.route_coords) - 1:
            self.position_index = len(self.route_coords) - 1
            self.has_arrived = True
            self.status = 'ARRIVED'
            self.journey_progress = 1.0
            return True
        elif self.position_index <= 0:
            self.position_index = 0
            self.has_arrived = True 
            self.status = 'ARRIVED'
            self.journey_progress = 1.0
            return True
        
        return True
    
    def _handle_arrival(self) -> bool:
        """Handle train arrival at destination station - ensure continuous operation"""
        # Much higher chance to start return journey immediately
        if random.random() < 0.95:  # 95% chance to start return journey immediately
            self._start_return_journey()
            return True
        else:
            # Even if staying at station, restart after a short delay
            if random.random() < 0.8:  # 80% chance to restart even if "staying"
                self._start_return_journey()
                return True
        return True
    
    def _start_return_journey(self):
        """Start return journey to origin station - guaranteed restart"""
        # Swap origin and destination
        self.origin_station, self.destination_station = self.destination_station, self.origin_station
        
        # Reset journey status - CRITICAL for continuous operation
        self.has_arrived = False
        self.status = 'MOVING'  # Ensure status is MOVING
        self.journey_progress = 0.0
        
        # Reverse direction and reset position properly
        self.direction = -self.direction
        
        # Reset position to start of new journey
        if self.direction == 1:
            self.position_index = 0  # Start from beginning
        else:
            self.position_index = len(self.route_coords) - 1  # Start from end
        
        # Update scheduled times
        self.scheduled_departure = datetime.now() + timedelta(minutes=random.randint(1, 10))  # Shorter wait
        self.scheduled_arrival = self.scheduled_departure + timedelta(minutes=random.randint(60, 480))
        
        # Add some passengers for return journey
        self.passengers = random.randint(30, 800)
        
        # Reset delay for new journey
        self.delay_minutes = random.randint(0, 10)
    
    def to_dict(self) -> Dict:
        """Convert train to dictionary for JSON serialization"""
        lat, lon = self.get_current_position()
        
        # Ensure status is never truly stuck - auto-restart if needed
        if self.status not in ['MOVING', 'EMERGENCY_STOP', 'ARRIVED'] or \
           (self.status == 'ARRIVED' and random.random() < 0.1):  # 10% chance to auto-restart arrived trains
            self.status = 'MOVING'
            self.has_arrived = False
        
        return {
            'id': self.id,
            'type': self.type,
            'position': {'lat': lat, 'lon': lon},
            'speed': self.speed,
            'max_speed': self.max_speed,
            'status': self.status,
            'delay_minutes': self.delay_minutes,
            'last_decision': self.last_decision,
            'risk_level': self.risk_level,
            'passengers': self.passengers,
            'fuel_efficiency': self.fuel_efficiency,
            'origin_station': f"{self.origin_station[0]} ({self.origin_station[1]})",
            'destination_station': f"{self.destination_station[0]} ({self.destination_station[1]})",
            'scheduled_departure': self.scheduled_departure.strftime('%H:%M'),
            'scheduled_arrival': self.scheduled_arrival.strftime('%H:%M'),
            'journey_progress': round(self.journey_progress * 100, 1),
            'has_arrived': self.has_arrived
        }

class AIDecisionEngine:
    """AI system for making train control decisions"""
    
    def __init__(self):
        self.decision_history = []
        self.collision_threshold = 0.005  # Even smaller threshold - only extremely close trains
        
    def analyze_train_situation(self, train: Train, all_trains: Dict[str, Train]) -> Dict:
        """Analyze current situation and make AI decision using hybrid AI system"""
        decision = {
            'train_id': train.id,
            'timestamp': datetime.now().strftime('%H:%M:%S'),
            'situation': '',
            'action': 'MAINTAIN_SPEED',
            'reason': '',
            'risk_level': 'LOW',
            'confidence': 0.95,
            'ai_system': 'rule_based'  # Track which AI system made the decision
        }
        
        # Use Hybrid AI System if available
        if HYBRID_AI_AVAILABLE and hybrid_ai:
            return self._use_hybrid_ai_decision(train, all_trains, decision)
        
        # Fallback to enhanced RL system
        if RL_ENHANCEMENT_AVAILABLE and rl_enhancer:
            return self._use_enhanced_rl_decision(train, all_trains, decision)
        
        # Final fallback to rule-based system
        return self._use_rule_based_decision(train, all_trains, decision)
    
    def _use_hybrid_ai_decision(self, train: Train, all_trains: Dict[str, Train], base_decision: Dict) -> Dict:
        """Use the hybrid GNN + RL + OR system for decision making"""
        try:
            # Convert current state to format expected by hybrid AI
            railway_state = self._build_railway_state(train, all_trains)
            
            # Process through hybrid AI system
            ai_result = hybrid_ai.process_state(railway_state)
            
            # Create train-specific decision based on hybrid AI analysis
            decision = {
                'train_id': train.id,
                'timestamp': datetime.now().strftime('%H:%M:%S'),
                'ai_system': 'hybrid_gnn_rl_or',
                'hybrid_stats': ai_result.get('stats', {}),
                'processing_time': ai_result.get('processing_time', 0),
                'conflicts_detected': len(ai_result.get('conflicts', []))
            }
            
            # Analyze if this train needs intervention based on hybrid AI insights
            if ai_result.get('conflicts') and len(ai_result['conflicts']) > 0:
                # High-priority intervention needed
                decision.update({
                    'situation': f'Conflict detected - {len(ai_result["conflicts"])} conflicts',
                    'action': 'OPTIMIZE_SPEED',
                    'reason': 'Hybrid AI conflict resolution',
                    'risk_level': 'MEDIUM',
                    'confidence': 0.92
                })
                self._apply_decision(train, decision)
                simulation_state['stats']['ai_interventions'] += 1
                
            elif train.delay_minutes > 5 or train.speed < train.max_speed * 0.7:  # More aggressive delay recovery
                # Performance optimization - lower threshold for intervention
                action = 'ACCELERATE' if train.speed < train.max_speed * 0.85 else 'OPTIMIZE_ROUTE'
                decision.update({
                    'situation': f'Schedule recovery needed - {train.delay_minutes}min delay',
                    'action': action,
                    'reason': 'Hybrid AI schedule optimization',
                    'risk_level': 'LOW',
                    'confidence': 0.88
                })
                self._apply_decision(train, decision)
                simulation_state['stats']['ai_interventions'] += 1
                
            else:
                # Normal operation - no intervention needed
                decision.update({
                    'situation': 'Normal operation under hybrid AI monitoring',
                    'action': 'MAINTAIN_SPEED',
                    'reason': 'All parameters optimal per hybrid AI analysis',
                    'risk_level': 'LOW',
                    'confidence': 0.95
                })
            
            return decision
            
        except Exception as e:
            print(f"🚨 Hybrid AI Error: {e}")
            # Fall back to enhanced RL
            return self._use_enhanced_rl_decision(train, all_trains, base_decision)
    
    def _use_enhanced_rl_decision(self, train: Train, all_trains: Dict[str, Train], base_decision: Dict) -> Dict:
        """Use enhanced RL system as fallback"""
        decision = self._use_rule_based_decision(train, all_trains, base_decision)
        decision['ai_system'] = 'enhanced_rl'
        
        # Enhance with RL if available
        if RL_ENHANCEMENT_AVAILABLE and rl_enhancer:
            decision = rl_enhancer.enhance_decision(train, all_trains, decision)
            if decision.get('rl_enhanced', False):
                self._apply_decision(train, decision)
        
        return decision
    
    def _use_rule_based_decision(self, train: Train, all_trains: Dict[str, Train], decision: Dict) -> Dict:
        """Original rule-based decision system"""
        decision['ai_system'] = 'rule_based'
        
        # Check for nearby trains (collision risk) - be more selective
        nearby_trains = self._find_nearby_trains(train, all_trains)
        
        if nearby_trains and len(nearby_trains) > 0:
            decision = self._handle_collision_risk(train, nearby_trains[0], decision)
        elif train.delay_minutes > 8:  # More aggressive - reduced from 15 minutes
            decision = self._handle_delay_recovery(train, decision)
        elif train.speed < train.max_speed * 0.5:  # Only optimize if very slow
            decision = self._handle_speed_optimization(train, decision)
        else:
            decision['situation'] = 'Normal operation'
            decision['action'] = 'MAINTAIN_SPEED'
            decision['reason'] = 'All parameters within normal range'
            # Don't count normal operations as interventions
            return decision  # Skip _apply_decision for normal operations
        
        # Apply decision to train
        self._apply_decision(train, decision)
        
        return decision
    
    def _build_railway_state(self, current_train: Train, all_trains: Dict[str, Train]) -> Dict:
        """Convert current simulation state to format for hybrid AI"""
        trains_data = {}
        tracks_data = {}
        stations_data = {}
        
        # Build trains data
        for train_id, train in all_trains.items():
            lat, lon = train.get_current_position()
            trains_data[train_id] = {
                'type': train.type,
                'priority': self._get_train_priority(train.type),
                'speed': train.speed,
                'acceleration': 0,  # Placeholder
                'delay': train.delay_minutes,
                'source': train.origin_station[0],
                'destination': train.destination_station[0],
                'position': train.journey_progress,
                'lat': lat,
                'lon': lon,
                'status': train.status
            }
        
        # Build tracks data (simplified)
        for i in range(20):  # Create some dummy track segments
            track_id = f"TRK{i:03d}"
            tracks_data[track_id] = {
                'length': random.uniform(10, 30),
                'max_speed': random.uniform(80, 120),
                'gradient': random.uniform(-2, 3),
                'status': random.choice(['free', 'occupied']),
                'occupying_train': random.choice(list(trains_data.keys())) if random.random() < 0.3 else None
            }
        
        # Build stations data (simplified)
        station_names = ['Delhi', 'Mumbai', 'Chennai', 'Kolkata', 'Bangalore']
        for station_name in station_names:
            stations_data[station_name] = {
                'platforms': random.randint(2, 6),
                'platform_lengths': [random.randint(300, 450) for _ in range(3)],
                'occupancy': random.randint(0, 2)
            }
        
        return {
            'trains': trains_data,
            'tracks': tracks_data,
            'stations': stations_data,
            'timestamp': time.time()
        }
    
    def _get_train_priority(self, train_type: str) -> int:
        """Get priority class for train type (1=highest, 5=lowest)"""
        priorities = {
            'RAJDHANI': 1,
            'SHATABDI': 1,
            'EXPRESS': 2,
            'PASSENGER': 3,
            'METRO': 3,
            'FREIGHT': 4
        }
        return priorities.get(train_type, 3)
    
    def _find_nearby_trains(self, train: Train, all_trains: Dict[str, Train]) -> List[Train]:
        """Find trains within collision risk distance"""
        nearby = []
        train_lat, train_lon = train.get_current_position()
        
        for other_id, other_train in all_trains.items():
            if other_id == train.id or other_train.status != 'MOVING':
                continue
                
            other_lat, other_lon = other_train.get_current_position()
            
            # Calculate distance
            distance = math.sqrt((train_lat - other_lat)**2 + (train_lon - other_lon)**2)
            
            if distance < self.collision_threshold:
                nearby.append(other_train)
        
        return nearby
    
    def _handle_collision_risk(self, train: Train, other_train: Train, decision: Dict) -> Dict:
        """Handle potential collision scenario"""
        decision['situation'] = f'Collision risk with {other_train.id}'
        decision['risk_level'] = 'HIGH'
        
        # Much less aggressive - prefer slight deceleration
        if train.speed > other_train.speed + 10:  # Only if significantly faster
            decision['action'] = 'DECELERATE'
            decision['reason'] = f'Slowing down due to slower train {other_train.id} ahead'
        elif random.random() < 0.1:  # Only 10% chance of emergency brake
            decision['action'] = 'EMERGENCY_BRAKE'
            decision['reason'] = f'Emergency brake to avoid collision with {other_train.id}'
            simulation_state['stats']['collisions_prevented'] += 1
        else:
            decision['action'] = 'MAINTAIN_SPEED'  # Most of the time, just maintain speed
            decision['reason'] = f'Monitoring proximity to {other_train.id}'
            decision['risk_level'] = 'MEDIUM'  # Reduce risk level
        
        train.risk_level = decision['risk_level']
        return decision
    
    def _handle_delay_recovery(self, train: Train, decision: Dict) -> Dict:
        """Handle delayed train recovery with enhanced effectiveness"""
        destination = train.destination_station[0]
        decision['situation'] = f'Train delayed by {train.delay_minutes} minutes en route to {destination}'
        decision['risk_level'] = 'MEDIUM' if train.delay_minutes > 12 else 'LOW'
        
        # More aggressive delay recovery
        if train.delay_minutes > 12:
            decision['action'] = 'ACCELERATE'  # Always accelerate for high delays
            decision['reason'] = f'Priority acceleration for {train.delay_minutes}min delay'
        elif train.delay_minutes > 6:
            decision['action'] = 'OPTIMIZE_SPEED'  # Optimize for medium delays
            decision['reason'] = f'Speed optimization for {train.delay_minutes}min delay'
        else:
            decision['action'] = 'MAINTAIN_SPEED'  # Maintain for small delays
            decision['reason'] = f'Monitoring {train.delay_minutes}min delay'
        
        train.risk_level = decision['risk_level']
        return decision
    
    def _handle_speed_optimization(self, train: Train, decision: Dict) -> Dict:
        """Optimize train speed for efficiency"""
        destination = train.destination_station[0]
        progress_msg = f"({train.journey_progress*100:.0f}% to {destination})"
        
        decision['situation'] = f'Speed optimization opportunity {progress_msg}'
        decision['action'] = 'ACCELERATE'
        decision['reason'] = f'Increasing speed for better schedule adherence to {destination}'
        decision['risk_level'] = 'LOW'
        
        return decision
    
    def _apply_decision(self, train: Train, decision: Dict):
        """Apply AI decision to train with enhanced delay recovery"""
        action = decision['action']
        
        if action == 'ACCELERATE':
            train.speed = min(train.max_speed, train.speed * 1.15)  # 15% speed boost
            # Better delay recovery
            if train.delay_minutes > 0:
                train.delay_minutes = max(0, train.delay_minutes - 3)  # Reduce delay by 3 minutes
        elif action == 'OPTIMIZE_SPEED':
            train.speed = min(train.max_speed, train.speed * 1.10)  # 10% speed boost
            # Moderate delay recovery
            if train.delay_minutes > 0:
                train.delay_minutes = max(0, train.delay_minutes - 2)  # Reduce delay by 2 minutes
        elif action == 'OPTIMIZE_ROUTE':
            train.speed = min(train.max_speed, train.speed * 1.08)  # 8% speed boost
            # Small delay recovery
            if train.delay_minutes > 0:
                train.delay_minutes = max(0, train.delay_minutes - 1)  # Reduce delay by 1 minute
        elif action == 'DECELERATE':
            train.speed = max(30, train.speed * 0.95)  # Less aggressive deceleration
        elif action == 'EMERGENCY_BRAKE':
            train.speed = max(15, train.speed * 0.6)  # Less severe emergency braking
            train.status = 'EMERGENCY_STOP'
        
        train.last_decision = action
        simulation_state['stats']['ai_interventions'] += 1

# Initialize AI system
ai_engine = AIDecisionEngine()

def load_railway_network():
    """Load railway network from GeoJSON"""
    try:
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        geojson_path = os.path.join(script_dir, 'archive', 'largest_component.geojson')
        with open(geojson_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract valid routes
        routes = []
        for feature in data.get('features', []):
            coords = feature.get('geometry', {}).get('coordinates', [])
            if len(coords) > 10:  # Only use substantial routes
                # Filter coordinates within India
                valid_coords = []
                for coord in coords:
                    if len(coord) >= 2:
                        lon, lat = coord[0], coord[1]
                        if 68 <= lon <= 97 and 8 <= lat <= 37:
                            valid_coords.append(coord)
                
                if len(valid_coords) > 10:
                    routes.append(valid_coords)
        
        simulation_state['railway_network'] = routes[:50]  # Use first 50 routes
        return True
    except Exception as e:
        print(f"Error loading railway network: {e}")
        return False

def load_railway_stations():
    """Load railway stations from JSON"""
    try:
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        stations_path = os.path.join(script_dir, 'archive', 'stations.json')
        with open(stations_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Extract station data
        stations = []
        for feature in data.get('features', []):
            geometry = feature.get('geometry', {})
            # Skip features with null geometry
            if geometry is None:
                continue
                
            if geometry.get('type') == 'Point':
                coords = geometry.get('coordinates', [])
                properties = feature.get('properties', {})
                
                if len(coords) >= 2:
                    lon, lat = coords[0], coords[1]
                    # Filter stations within India
                    if 68 <= lon <= 97 and 8 <= lat <= 37:
                        station = {
                            'coordinates': [lon, lat],
                            'name': properties.get('name', 'Unknown Station'),
                            'code': properties.get('code', ''),
                            'state': properties.get('state', ''),
                            'zone': properties.get('zone', '')
                        }
                        stations.append(station)
        
        # Limit to reasonable number of stations for visualization
        simulation_state['stations'] = stations[:200]  # Use first 200 stations
        print(f"Loaded {len(simulation_state['stations'])} railway stations")
        return True
    except Exception as e:
        print(f"Error loading railway stations: {e}")
        return False

def create_trains():
    """Create exactly 100 trains on different routes"""
    if not simulation_state['railway_network']:
        return
    
    train_types = ['RAJDHANI', 'SHATABDI', 'EXPRESS', 'PASSENGER', 'FREIGHT', 'METRO']
    indian_train_names = [
        'RAJDHANI_EXP', 'SHATABDI_EXP', 'DURONTO_EXP', 'GARIB_RATH', 'JAN_SHATABDI',
        'INTERCITY_EXP', 'SUPERFAST_EXP', 'MAIL_EXP', 'PASSENGER_TRN', 'LOCAL_TRN',
        'MUMBAI_RAJDHANI', 'DELHI_DURONTO', 'CHENNAI_EXP', 'KOLKATA_MAIL', 'BANGALORE_SF',
        'HYDERABAD_EXP', 'PUNE_INTERCITY', 'AHMEDABAD_JAN', 'JAIPUR_SUPERFAST', 'LUCKNOW_MAIL',
        'PATNA_EXP', 'BHOPAL_INTERCITY', 'INDORE_PASSENGER', 'KANPUR_LOCAL', 'AGRA_EXP',
        'GWALIOR_MAIL', 'UJJAIN_PASSENGER', 'KOTA_INTERCITY', 'JODHPUR_EXP', 'BIKANER_MAIL',
        'AJMER_PASSENGER', 'UDAIPUR_LOCAL', 'NAGPUR_EXP', 'RAIPUR_MAIL', 'BILASPUR_PASSENGER',
        'DURG_INTERCITY', 'BHILAI_LOCAL', 'KORBA_EXP', 'ROURKELA_MAIL', 'BHUBANESWAR_EXP',
        'MYSORE_EXP', 'TRIVANDRUM_MAIL', 'COCHIN_EXP', 'MANGALORE_PASS', 'HUBLI_INT',
        'BELGAUM_LOC', 'GULBARGA_EXP', 'BELLARY_MAIL', 'HOSPET_PASS', 'GADAG_LOC',
        'SURAT_EXP', 'VADODARA_INT', 'RAJKOT_MAIL', 'BHAVNAGAR_PASS', 'JUNAGADH_LOC',
        'AMRITSAR_EXP', 'JALANDHAR_INT', 'LUDHIANA_MAIL', 'BATHINDA_PASS', 'PATIALA_LOC'
    ]
    
    # Create exactly 100 trains
    num_trains = 100
    
    for i in range(num_trains):
        # Cycle through available routes
        route = simulation_state['railway_network'][i % len(simulation_state['railway_network'])]
        train_type = train_types[i % len(train_types)]
        train_name = indian_train_names[i % len(indian_train_names)]
        train_id = f"{train_name}_{i+1:04d}"
        
        # Distribute trains along routes with staggered start positions
        route_length = len(route)
        start_pos = int((i / num_trains) * max(0, route_length - 20))
        
        train = Train(train_id, train_type, route, start_pos)
        simulation_state['trains'][train_id] = train
    
    simulation_state['stats']['total_trains'] = len(simulation_state['trains'])
    print(f"Created exactly {len(simulation_state['trains'])} trains")

def replenish_trains(count: int):
    """Add new trains to maintain train count"""
    if not simulation_state['railway_network'] or count <= 0:
        return
    
    train_types = ['RAJDHANI', 'SHATABDI', 'EXPRESS', 'PASSENGER', 'FREIGHT', 'METRO']
    indian_train_names = [
        'RAJDHANI_EXP', 'SHATABDI_EXP', 'DURONTO_EXP', 'GARIB_RATH', 'JAN_SHATABDI',
        'INTERCITY_EXP', 'SUPERFAST_EXP', 'MAIL_EXP', 'PASSENGER_TRN', 'LOCAL_TRN',
        'MUMBAI_RAJDHANI', 'DELHI_DURONTO', 'CHENNAI_EXP', 'KOLKATA_MAIL', 'BANGALORE_SF',
        'HYDERABAD_EXP', 'PUNE_INTERCITY', 'AHMEDABAD_JAN', 'JAIPUR_SUPERFAST', 'LUCKNOW_MAIL'
    ]
    
    current_train_count = len(simulation_state['trains'])
    
    for i in range(count):
        route = simulation_state['railway_network'][i % len(simulation_state['railway_network'])]
        train_type = train_types[i % len(train_types)]
        train_name = indian_train_names[i % len(indian_train_names)]
        train_id = f"{train_name}_{current_train_count + i + 1:04d}"
        
        # Start at beginning of route
        train = Train(train_id, train_type, route, 0)
        simulation_state['trains'][train_id] = train
    
    print(f"Replenished {count} trains. Total: {len(simulation_state['trains'])}")

def simulation_loop():
    """Main simulation loop"""
    simulation_state['running'] = True
    
    while simulation_state['running']:
        active_trains = 0
        total_speed = 0
        on_time_trains = 0
        
        # Process each train
        for train_id, train in list(simulation_state['trains'].items()):
            # Process ALL trains regardless of status
            moved = train.move()  # Always try to move
            
            # Count as active if train is supposed to be moving or has moved
            if train.status in ['MOVING', 'EMERGENCY_STOP'] or moved:
                # AI Decision Making for active trains
                decision = ai_engine.analyze_train_situation(train, simulation_state['trains'])
                simulation_state['ai_decisions'].append(decision)
                
                # Keep only last 50 decisions
                if len(simulation_state['ai_decisions']) > 50:
                    simulation_state['ai_decisions'] = simulation_state['ai_decisions'][-50:]
                
                active_trains += 1
                total_speed += train.speed
                
                if train.delay_minutes <= 8:  # More realistic on-time threshold (increased from 5)
                    on_time_trains += 1
            
            # Force restart for stuck trains
            elif train.status == 'ARRIVED' and train.has_arrived:
                # Force immediate restart for any stuck arrived trains
                train._start_return_journey()
                active_trains += 1
                total_speed += train.speed
        
        # Update statistics
        simulation_state['stats']['active_trains'] = active_trains
        if active_trains > 0:
            simulation_state['stats']['average_speed'] = total_speed / active_trains
            simulation_state['stats']['on_time_percentage'] = (on_time_trains / active_trains) * 100
        
        # Safety score calculation
        high_risk_trains = sum(1 for train in simulation_state['trains'].values() 
                              if train.risk_level == 'HIGH')
        total_trains = len(simulation_state['trains'])
        if total_trains > 0:
            simulation_state['stats']['safety_score'] = max(0, 100 - (high_risk_trains / total_trains) * 50)
        
        # Train replenishment and stuck train recovery
        if total_trains < 100:
            replenish_trains(100 - total_trains)
        
        # Detect and restart stuck trains
        stuck_trains = [train for train in simulation_state['trains'].values() 
                       if train.status not in ['MOVING', 'EMERGENCY_STOP'] and not train.has_arrived]
        
        for train in stuck_trains:
            print(f"Restarting stuck train: {train.id}")
            train.status = 'MOVING'
            train.has_arrived = False
            train._start_return_journey()
        
        time.sleep(0.6)  # Faster updates for more responsive movement

@app.route('/')
def home():
    """Main simulation interface"""
    return render_template_string(HTML_TEMPLATE)

@app.route('/api/start-simulation')
def start_simulation():
    """Start the railway simulation"""
    try:
        # Load railway network first
        if not load_railway_network():
            return jsonify({
                'success': False,
                'error': 'Failed to load railway network'
            }), 500
        
        # Load railway stations
        if not load_railway_stations():
            return jsonify({
                'success': False,
                'error': 'Failed to load railway stations'
            }), 500
        
        # Reset simulation state
        simulation_state['trains'].clear()
        simulation_state['ai_decisions'].clear()
        simulation_state['running'] = False
        
        # Create trains
        create_trains()
        
        # Start simulation loop in background thread
        if not simulation_state['running']:
            simulation_thread = threading.Thread(target=simulation_loop, daemon=True)
            simulation_thread.start()
        
        return jsonify({
            'success': True,
            'message': f'Simulation started with {len(simulation_state["trains"])} trains',
            'train_count': len(simulation_state['trains'])
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/stop-simulation')
def stop_simulation():
    """Stop the simulation"""
    simulation_state['running'] = False
    return jsonify({'success': True, 'message': 'Simulation stopped'})

@app.route('/api/trains')
def get_trains():
    """Get current train positions and status"""
    trains_data = []
    for train in simulation_state['trains'].values():
        trains_data.append(train.to_dict())
    
    return jsonify({
        'success': True,
        'trains': trains_data,
        'stats': simulation_state['stats']
    })

@app.route('/api/ai-decisions')
def get_ai_decisions():
    """Get recent AI decisions"""
    return jsonify({
        'total_decisions': len(simulation_state['ai_decisions']),
        'decisions': simulation_state['ai_decisions'][-20:]  # Last 20 decisions
    })

@app.route('/api/ai-stats')
def get_ai_stats():
    """Get comprehensive AI system statistics"""
    ai_stats = {
        'systems_available': [],
        'active_system': 'rule_based',
        'statistics': {}
    }
    
    # Check Hybrid AI System
    if HYBRID_AI_AVAILABLE and hybrid_ai:
        ai_stats['systems_available'].append('hybrid_gnn_rl_or')
        ai_stats['active_system'] = 'hybrid_gnn_rl_or'
        ai_stats['statistics']['hybrid'] = hybrid_ai.get_system_status()
    
    # Check Enhanced RL System
    if RL_ENHANCEMENT_AVAILABLE and rl_enhancer:
        ai_stats['systems_available'].append('enhanced_rl')
        if ai_stats['active_system'] == 'rule_based':
            ai_stats['active_system'] = 'enhanced_rl'
        
        rl_stats = rl_enhancer.get_rl_statistics()
        ai_stats['statistics']['rl'] = {
            'available': True,
            'active': rl_enhancer.enhancement_active,
            'stats': rl_stats
        }
    
    # Add rule-based stats
    ai_stats['systems_available'].append('rule_based')
    ai_stats['statistics']['rule_based'] = {
        'available': True,
        'active': True,
        'fallback_for': ['hybrid_gnn_rl_or', 'enhanced_rl']
    }
    
    return jsonify(ai_stats)

@app.route('/api/rl-stats')
def get_rl_stats():
    """Get RL enhancement statistics (legacy endpoint)"""
    if HYBRID_AI_AVAILABLE and hybrid_ai:
        # Return hybrid AI stats in RL format for backward compatibility
        hybrid_stats = hybrid_ai.get_system_status()
        return jsonify({
            'rl_available': True,
            'rl_active': True,
            'hybrid_ai_active': True,
            'statistics': hybrid_stats
        })
    elif RL_ENHANCEMENT_AVAILABLE and rl_enhancer:
        rl_stats = rl_enhancer.get_rl_statistics()
        return jsonify({
            'rl_available': True,
            'rl_active': rl_enhancer.enhancement_active,
            'hybrid_ai_active': False,
            'statistics': rl_stats
        })
    else:
        return jsonify({
            'rl_available': False,
            'rl_active': False,
            'hybrid_ai_active': False,
            'statistics': {}
        })

@app.route('/api/hybrid-ai-stats')
def get_hybrid_ai_stats():
    """Get Hybrid AI system statistics"""
    if HYBRID_AI_AVAILABLE and hybrid_ai:
        system_status = hybrid_ai.get_system_status()
        return jsonify({
            'hybrid_ai_active': True,
            'hybrid_ai_available': True,
            'system_status': system_status,
            'architecture': 'GNN + RL + OR',
            'mode': 'AI Proposes, OR Disposes'
        })
    else:
        return jsonify({
            'hybrid_ai_active': False,
            'hybrid_ai_available': False,
            'system_status': {},
            'fallback': 'Enhanced RL' if RL_ENHANCEMENT_AVAILABLE else 'Rule-based'
        })

@app.route('/api/stations')
def get_stations():
    """Get railway stations data"""
    return jsonify({
        'success': True,
        'stations': simulation_state['stations']
    })

@app.route('/api/railway-network')
def get_railway_network():
    """Get railway network data for visualization"""
    return jsonify({
        'success': True,
        'network': simulation_state['railway_network']
    })

# HTML Template with live simulation interface
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Live Railway AI Simulation</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.7.1/dist/leaflet.css">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.7.2/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        body {
            background: linear-gradient(135deg, #0f172a, #1e293b);
            color: white;
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 0;
        }
        
        .navbar {
            background: rgba(15, 23, 42, 0.95) !important;
            backdrop-filter: blur(10px);
            border-bottom: 1px solid rgba(59, 130, 246, 0.3);
        }
        
        .control-panel {
            background: rgba(30, 41, 59, 0.95);
            border-radius: 15px;
            padding: 20px;
            margin: 15px;
            border: 1px solid rgba(59, 130, 246, 0.3);
            backdrop-filter: blur(10px);
            height: calc(100vh - 100px);
            overflow-y: auto;
        }
        
        .btn {
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.3s ease;
            border: none;
            margin: 5px 0;
        }
        
        .btn-success { background: linear-gradient(135deg, #10b981, #059669); }
        .btn-danger { background: linear-gradient(135deg, #ef4444, #dc2626); }
        .btn-primary { background: linear-gradient(135deg, #3b82f6, #1d4ed8); }
        
        #map {
            height: calc(100vh - 100px);
            border-radius: 15px;
            box-shadow: 0 20px 40px rgba(0,0,0,0.3);
            border: 1px solid rgba(59, 130, 246, 0.3);
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin: 15px 0;
        }
        
        .stat-card {
            background: rgba(59, 130, 246, 0.1);
            border: 1px solid rgba(59, 130, 246, 0.3);
            border-radius: 10px;
            padding: 15px;
            text-align: center;
        }
        
        .stat-value {
            font-size: 1.5rem;
            font-weight: bold;
            color: #3b82f6;
        }
        
        .decisions-list {
            max-height: 200px;
            overflow-y: auto;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 10px;
            padding: 10px;
        }
        
        .decision-item {
            padding: 8px;
            margin: 5px 0;
            border-radius: 5px;
            border-left: 3px solid #3b82f6;
            background: rgba(255, 255, 255, 0.05);
            font-size: 0.85rem;
            transition: all 0.3s ease;
        }
        
        .decision-item:hover {
            background: rgba(59, 130, 246, 0.2);
            transform: translateX(5px);
            cursor: pointer;
        }
        
        .arrivals-list {
            max-height: 200px;
            overflow-y: auto;
            background: rgba(0, 0, 0, 0.2);
            border-radius: 10px;
            padding: 10px;
        }
        
        .arrival-item {
            padding: 8px;
            margin: 5px 0;
            border-radius: 5px;
            border-left: 3px solid #10b981;
            background: rgba(255, 255, 255, 0.05);
            font-size: 0.85rem;
            transition: all 0.3s ease;
        }
        
        .arrival-item:hover {
            background: rgba(16, 185, 129, 0.2);
            transform: translateX(5px);
            cursor: pointer;
        }
        
        .decision-high-risk {
            border-left-color: #ef4444;
            background: rgba(239, 68, 68, 0.1);
        }
        
        .decision-medium-risk {
            border-left-color: #f59e0b;
            background: rgba(245, 158, 11, 0.1);
        }
        
        .train-marker {
            border-radius: 50%;
            border: 2px solid white;
            box-shadow: 0 2px 4px rgba(0,0,0,0.3);
        }
        
        .status-indicator {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            margin-right: 5px;
        }
        
        .status-moving { background: #10b981; }
        .status-delayed { background: #f59e0b; }
        .status-emergency { background: #ef4444; }
        .status-arrived { background: #6b7280; }
        
        .jump-notification {
            position: fixed;
            top: 20px;
            right: 20px;
            background: rgba(59, 130, 246, 0.9);
            color: white;
            padding: 10px 20px;
            border-radius: 10px;
            z-index: 1000;
            animation: slideIn 0.3s ease;
        }
        
        @keyframes slideIn {
            from { transform: translateX(100%); opacity: 0; }
            to { transform: translateX(0); opacity: 1; }
        }
    </style>
</head>
<body>
    <!-- Navigation -->
    <nav class="navbar navbar-dark">
        <div class="container-fluid">
            <span class="navbar-brand h1">
                <i class="bi bi-cpu"></i>
                Live Railway AI Simulation
            </span>
            <span class="badge bg-success" id="simulation-status">Ready</span>
        </div>
    </nav>

    <div class="container-fluid">
        <div class="row">
            <!-- Control Panel -->
            <div class="col-md-3">
                <div class="control-panel">
                    <h5><i class="bi bi-gear"></i> Simulation Control</h5>
                    
                    <!-- Control Buttons -->
                    <div class="mb-3">
                        <button class="btn btn-success w-100" onclick="startSimulation()">
                            <i class="bi bi-play-fill"></i> Start 100 Trains
                        </button>
                        <button class="btn btn-danger w-100" onclick="stopSimulation()">
                            <i class="bi bi-stop-fill"></i> Stop Simulation
                        </button>
                    </div>
                    
                    <!-- Statistics -->
                    <h6><i class="bi bi-bar-chart"></i> Live Statistics</h6>
                    <div class="stats-grid">
                        <div class="stat-card">
                            <div class="stat-value" id="total-trains">0</div>
                            <small>Total Trains</small>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="active-trains">0</div>
                            <small>Active</small>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="avg-speed">0</div>
                            <small>Avg Speed</small>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="on-time">0%</div>
                            <small>On Time</small>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="safety-score">100%</div>
                            <small>Safety Score</small>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value" id="ai-interventions">0</div>
                            <small>AI Actions</small>
                        </div>
                    </div>
                    
                    <!-- AI Decisions -->
                    <h6><i class="bi bi-cpu-fill"></i> Recent AI Decisions</h6>
                    <div class="decisions-list" id="ai-decisions">
                        <p class="text-muted">AI decisions will appear here...</p>
                    </div>
                    
                    <!-- Train Arrivals -->
                    <h6><i class="bi bi-geo-alt-fill"></i> Train Arrivals</h6>
                    <div class="arrivals-list" id="train-arrivals">
                        <p class="text-muted">Train arrivals will appear here...</p>
                    </div>
                </div>
            </div>
            
            <!-- Map -->
            <div class="col-md-9">
                <div class="m-3">
                    <div id="map"></div>
                </div>
            </div>
        </div>
    </div>

    <!-- Scripts -->
    <script src="https://unpkg.com/leaflet@1.7.1/dist/leaflet.js"></script>
    <script>
        let map;
        let trainMarkers = {};
        let stationMarkers = {};
        let simulationInterval;
        let decisionsInterval;
        let arrivedTrains = new Set();  // Track which trains have arrived
        
        // Train type colors
        const trainColors = {
            'RAJDHANI': '#ff0000',
            'SHATABDI': '#00ff00',
            'EXPRESS': '#0000ff',
            'PASSENGER': '#ffff00',
            'FREIGHT': '#ff8800',
            'METRO': '#8800ff'
        };

        // Initialize map
        function initMap() {
            map = L.map('map').setView([20.5937, 78.9629], 5);
            
            L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {
                attribution: '© OpenStreetMap contributors'
            }).addTo(map);
            
            // Load and display railway network tracks
            loadRailwayNetwork();
            
            // Load and display railway stations
            loadStations();
        }

        // Load and display railway network tracks
        async function loadRailwayNetwork() {
            try {
                const response = await fetch('/api/railway-network');
                const result = await response.json();
                
                if (result.success && result.network) {
                    result.network.forEach(route => {
                        if (route && route.length > 1) {
                            // Convert coordinates to Leaflet format
                            const latLngs = route.map(coord => [coord[1], coord[0]]);
                            
                            // Create polyline with black color for better visibility
                            const trackLine = L.polyline(latLngs, {
                                color: '#000000',        // Black color
                                weight: 2,               // Line thickness
                                opacity: 0.8,           // Slightly transparent
                                dashArray: '3, 6'        // Dashed line for railway effect
                            });
                            
                            trackLine.addTo(map);
                        }
                    });
                    
                    console.log(`Loaded ${result.network.length} railway track segments`);
                }
            } catch (error) {
                console.error('Error loading railway network:', error);
            }
        }

        // Load railway stations and display as square markers
        async function loadStations() {
            try {
                const response = await fetch('/api/stations');
                const result = await response.json();
                
                if (result.success && result.stations) {
                    result.stations.forEach(station => {
                        const [lon, lat] = station.coordinates;
                        
                        // Create square marker for station
                        const stationMarker = L.marker([lat, lon], {
                            icon: L.divIcon({
                                className: 'station-marker',
                                html: '<div style="width: 8px; height: 8px; background: #ff4444; border: 1px solid #fff; transform: rotate(45deg);"></div>',
                                iconSize: [10, 10],
                                iconAnchor: [5, 5]
                            })
                        });
                        
                        stationMarker.bindPopup(`
                            <div style="color: black;">
                                <h6><i class="bi bi-building"></i> ${station.name}</h6>
                                <p><strong>Code:</strong> ${station.code}</p>
                                <p><strong>State:</strong> ${station.state || 'N/A'}</p>
                                <p><strong>Zone:</strong> ${station.zone || 'N/A'}</p>
                                <p><strong>Type:</strong> Railway Station</p>
                            </div>
                        `);
                        
                        stationMarker.addTo(map);
                    });
                    
                    console.log(`Loaded ${result.stations.length} railway stations`);
                }
            } catch (error) {
                console.error('Error loading stations:', error);
            }
        }

        // Start simulation
        async function startSimulation() {
            const btn = event.target;
            btn.disabled = true;
            btn.innerHTML = '<i class="bi bi-hourglass-split"></i> Starting...';
            
            try {
                const response = await fetch('/api/start-simulation');
                const result = await response.json();
                
                if (result.success) {
                    document.getElementById('simulation-status').textContent = 'Running';
                    document.getElementById('simulation-status').className = 'badge bg-success';
                    
                    // Start real-time updates
                    simulationInterval = setInterval(updateTrainPositions, 1000);
                    decisionsInterval = setInterval(updateAIDecisions, 2000);
                    
                    btn.innerHTML = '<i class="bi bi-check"></i> Started!';
                    setTimeout(() => {
                        btn.innerHTML = '<i class="bi bi-play-fill"></i> Start Simulation';
                        btn.disabled = false;
                    }, 2000);
                    
                } else {
                    alert('Failed to start simulation: ' + result.error);
                    btn.innerHTML = '<i class="bi bi-exclamation-triangle"></i> Failed';
                    setTimeout(() => {
                        btn.innerHTML = '<i class="bi bi-play-fill"></i> Start Simulation';
                        btn.disabled = false;
                    }, 2000);
                }
            } catch (error) {
                console.error('Error:', error);
                alert('Error starting simulation: ' + error.message);
                btn.innerHTML = '<i class="bi bi-exclamation-triangle"></i> Error';
                setTimeout(() => {
                    btn.innerHTML = '<i class="bi bi-play-fill"></i> Start Simulation';
                    btn.disabled = false;
                }, 2000);
            }
        }

        // Stop simulation
        async function stopSimulation() {
            try {
                await fetch('/api/stop-simulation');
                
                document.getElementById('simulation-status').textContent = 'Stopped';
                document.getElementById('simulation-status').className = 'badge bg-danger';
                
                if (simulationInterval) clearInterval(simulationInterval);
                if (decisionsInterval) clearInterval(decisionsInterval);
                
                // Clear train markers
                Object.values(trainMarkers).forEach(marker => map.removeLayer(marker));
                trainMarkers = {};
                
            } catch (error) {
                console.error('Error stopping simulation:', error);
            }
        }

        // Update train positions
        async function updateTrainPositions() {
            try {
                const response = await fetch('/api/trains');
                const data = await response.json();
                
                if (data.success) {
                    // Update statistics
                    document.getElementById('total-trains').textContent = data.stats.total_trains;
                    document.getElementById('active-trains').textContent = data.stats.active_trains;
                    document.getElementById('avg-speed').textContent = data.stats.average_speed.toFixed(1);
                    document.getElementById('on-time').textContent = data.stats.on_time_percentage.toFixed(1) + '%';
                    document.getElementById('safety-score').textContent = data.stats.safety_score.toFixed(1) + '%';
                    document.getElementById('ai-interventions').textContent = data.stats.ai_interventions;
                    
                    // Update train markers
                    const currentTrainIds = new Set(data.trains.map(t => t.id));
                    
                    // Remove markers for trains that no longer exist
                    Object.keys(trainMarkers).forEach(trainId => {
                        if (!currentTrainIds.has(trainId)) {
                            map.removeLayer(trainMarkers[trainId]);
                            delete trainMarkers[trainId];
                        }
                    });
                    
                    // Update/create markers for current trains
                    data.trains.forEach(train => {
                        const color = trainColors[train.type] || '#666666';
                        const lat = train.position.lat;
                        const lon = train.position.lon;
                        
                        // Check for new arrivals
                        if (train.status === 'Arrived' && !arrivedTrains.has(train.id)) {
                            arrivedTrains.add(train.id);
                            addArrivalNotification(train);
                        }
                        
                        if (lat && lon && lat !== 0 && lon !== 0) {
                            if (trainMarkers[train.id]) {
                                // Update existing marker
                                trainMarkers[train.id].setLatLng([lat, lon]);
                            } else {
                                // Create new marker
                                const marker = L.circleMarker([lat, lon], {
                                    radius: 6,
                                    fillColor: color,
                                    color: '#ffffff',
                                    weight: 2,
                                    opacity: 1,
                                    fillOpacity: 0.8
                                });
                                
                                marker.bindPopup(`
                                    <div style="color: black;">
                                        <h6>${train.id}</h6>
                                        <p><strong>Type:</strong> ${train.type}</p>
                                        <p><strong>Speed:</strong> ${train.speed.toFixed(1)} km/h</p>
                                        <p><strong>Status:</strong> ${train.status}</p>
                                        <p><strong>Last Decision:</strong> ${train.last_decision}</p>
                                        <p><strong>Risk Level:</strong> ${train.risk_level}</p>
                                        <p><strong>Passengers:</strong> ${train.passengers}</p>
                                        <p><strong>Delay:</strong> ${train.delay_minutes} min</p>
                                    </div>
                                `);
                                
                                marker.addTo(map);
                                trainMarkers[train.id] = marker;
                            }
                        }
                    });
                }
            } catch (error) {
                console.error('Error updating train positions:', error);
            }
        }

        // Update AI decisions
        async function updateAIDecisions() {
            try {
                const response = await fetch('/api/ai-decisions');
                const data = await response.json();
                
                if (data.success && data.decisions.length > 0) {
                    const decisionsDiv = document.getElementById('ai-decisions');
                    decisionsDiv.innerHTML = '';
                    
                    data.decisions.slice(-10).reverse().forEach(decision => {
                        const div = document.createElement('div');
                        div.className = `decision-item decision-${decision.risk_level.toLowerCase()}-risk`;
                        
                        div.innerHTML = `
                            <div style="font-weight: bold; cursor: pointer; color: #3b82f6;" onclick="jumpToTrain('${decision.train_id}')">${decision.train_id}</div>
                            <div style="font-size: 0.8em;">${decision.timestamp} - ${decision.action}</div>
                            <div style="font-size: 0.75em; opacity: 0.8;">${decision.reason}</div>
                        `;
                        
                        div.style.cursor = 'pointer';
                        div.onclick = () => jumpToTrain(decision.train_id);
                        
                        decisionsDiv.appendChild(div);
                    });
                }
            } catch (error) {
                console.error('Error updating AI decisions:', error);
            }
        }

        // Add arrival notification
        function addArrivalNotification(train) {
            const arrivalsDiv = document.getElementById('train-arrivals');
            
            // Clear placeholder text if this is the first arrival
            if (arrivalsDiv.children.length === 1 && arrivalsDiv.children[0].textContent.includes('will appear here')) {
                arrivalsDiv.innerHTML = '';
            }
            
            const div = document.createElement('div');
            div.className = 'arrival-item';
            
            const now = new Date();
            const timestamp = now.toLocaleTimeString();
            
            div.innerHTML = `
                <div style="font-weight: bold; cursor: pointer; color: #10b981;" onclick="jumpToTrain('${train.id}')">${train.id}</div>
                <div style="font-size: 0.8em;">${timestamp} - Arrived at destination</div>
                <div style="font-size: 0.75em; opacity: 0.8;">Type: ${train.type} | Passengers: ${train.passengers}</div>
            `;
            
            div.style.cursor = 'pointer';
            div.onclick = () => jumpToTrain(train.id);
            
            // Add to top of list
            arrivalsDiv.insertBefore(div, arrivalsDiv.firstChild);
            
            // Keep only last 10 arrivals
            while (arrivalsDiv.children.length > 10) {
                arrivalsDiv.removeChild(arrivalsDiv.lastChild);
            }
            
            console.log(`Train ${train.id} arrived at destination`);
        }

        // Jump to specific train on map
        function jumpToTrain(trainId) {
            const marker = trainMarkers[trainId];
            if (marker) {
                // Zoom to train location
                const latLng = marker.getLatLng();
                map.setView(latLng, 12, {
                    animate: true,
                    pan: {
                        duration: 1
                    }
                });
                
                // Open popup with train info
                marker.openPopup();
                
                // Highlight the marker temporarily
                const originalStyle = {
                    radius: marker.options.radius,
                    fillColor: marker.options.fillColor
                };
                
                // Pulse effect
                marker.setStyle({
                    radius: 12,
                    fillColor: '#ff0000'
                });
                
                setTimeout(() => {
                    marker.setStyle(originalStyle);
                }, 2000);
                
                console.log(`Jumped to train: ${trainId}`);
            } else {
                console.log(`Train ${trainId} not found on map`);
            }
        }

        // Initialize on page load
        document.addEventListener('DOMContentLoaded', function() {
            initMap();
        });
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("🚂 Live Railway AI Simulation Starting...")
    print("🤖 Features: 100 moving trains, AI decision making, collision prevention")
    print("📊 Real-time monitoring: Speed, delays, safety, AI interventions")
    print("🔍 Click on AI decisions to jump to specific trains on map")
    print("🌐 Access: http://localhost:5003")
    
    # Load railway network and stations on startup for immediate access
    print("🚄 Loading railway network...")
    load_railway_network()
    print("🚉 Loading railway stations...")
    load_railway_stations()
    
    app.run(debug=True, host='0.0.0.0', port=5003)