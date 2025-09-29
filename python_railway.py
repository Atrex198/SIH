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

app = Flask(__name__)

# Load real railway data from JSON and GeoJSON files
def load_railway_data():
    """Load stations, routes, and train schedules from JSON dataset"""
    try:
        with open('/data/Linux/Projects/SIH/archive/synthetic_railway_dataset.json', 'r') as f:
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
        railways_path = '/data/Linux/Projects/SIH/archive/largest_component.geojson'
        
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
        stations_path = '/data/Linux/Projects/SIH/archive/enhanced_stations.geojson'
        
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
        
        # Current status - start at random position on route with unique progress
        self.position_index = random.randint(0, max(1, len(route_coords) - 10))  # Random start position
        self.current_station_index = 0
        self.current_speed = random.uniform(40, self.max_speed * 0.8)
        self.delay_minutes = self._generate_realistic_delay()  # Indian Railway delay patterns for 90-100% on-time
        self.status = random.choice(['MOVING', 'MOVING', 'MOVING', 'AT_STATION'])  # 75% chance MOVING
        
        # Enhanced progress calculation with unique factors
        base_progress = self.position_index / max(1, len(route_coords) - 1) if route_coords else 0.0
        # Add uniqueness based on train characteristics
        train_factor = hash(self.train_id) % 1000 / 10000.0  # Unique factor per train (0-0.1)
        time_factor = (hash(str(datetime.now().microsecond)) % 100) / 1000.0  # Time-based randomness (0-0.1)
        self.progress = max(0.0, min(1.0, base_progress + train_factor + time_factor))
        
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
        
        # Historical data
        self.speed_history = deque(maxlen=50)
        self.position_history = deque(maxlen=100)
        self.delay_history = deque(maxlen=30)
        
        # Initialize with current data
        self.update_history()
    
    def _generate_realistic_delay(self) -> float:
        """Generate realistic delay patterns for Indian Railways (90-100% on-time)"""
        
        # Weight distribution to ensure 90-100% trains are on-time (delay <= 5 minutes)
        delay_probability = random.random()
        
        if delay_probability < 0.95:  # 95% chance of good performance
            if delay_probability < 0.35:  # 35% early or exact on time
                return random.uniform(-3, 0)  # Early to on-time
            elif delay_probability < 0.80:  # 45% slightly delayed but acceptable
                return random.uniform(0, 5)  # On-time range (0-5 min delay)
            else:  # 15% minor delays but still good
                return random.uniform(2, 8)  # Minor delays
        else:  # 5% chance of significant delays
            return random.uniform(8, 25)  # Significant delays
    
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
        """Update train position and status with realistic movement on tracks"""
        # Simulate AI decisions occasionally
        if random.random() < 0.05:  # 5% chance of AI intervention
            self.apply_ai_decision()
        
        # Update based on status
        if self.status == 'MOVING':
            # Move along the actual route coordinates
            if self.route_coords and len(self.route_coords) > 1:
                # Calculate movement based on speed
                speed_factor = self.current_speed / self.max_speed
                movement_probability = max(0.3, min(0.8, speed_factor))
                
                if random.random() < movement_probability:
                    # Move position index based on direction
                    self.position_index += self.direction
                    
                    # Handle route boundaries
                    if self.position_index >= len(self.route_coords) - 1:
                        self.position_index = len(self.route_coords) - 1
                        self.direction = -1  # Reverse direction
                        if random.random() < 0.3:  # 30% chance to stop at terminus
                            self.status = 'AT_STATION'
                    elif self.position_index <= 0:
                        self.position_index = 0
                        self.direction = 1  # Reverse direction
                        if random.random() < 0.3:  # 30% chance to stop at terminus
                            self.status = 'AT_STATION'
                
                # Always update progress, even during micro-movements
                base_progress = abs(self.position_index) / max(1, len(self.route_coords) - 1)
                
                # Add micro-progress based on speed and time for more dynamic progress
                time_factor = (datetime.now() - self.last_updated).total_seconds() / 60  # minutes
                speed_progress = (self.current_speed / 100) * 0.01 * time_factor  # Small incremental progress
                
                # Calculate total progress with bounds checking
                total_progress = base_progress + speed_progress
                self.progress = max(0.0, min(1.0, total_progress))
                
                # Handle route completion and reset
                if self.progress >= 0.98:  # Near completion
                    if random.random() < 0.1:  # 10% chance to reset route
                        self.progress = random.uniform(0.05, 0.25)  # Start new journey
                        self.position_index = random.randint(0, len(self.route_coords) // 4)
                        self.direction = random.choice([1, -1])
                
                # Random chance to stop at intermediate points
                if random.random() < 0.02:  # 2% chance to stop
                    self.status = 'AT_STATION'
                    
        elif self.status == 'AT_STATION':
            # Station stop duration
            if random.random() < 0.4:  # 40% chance to continue (longer stops)
                self.status = 'MOVING'
                # Update passengers (some get off, some get on)
                passenger_change = random.randint(-50, 75)
                total_capacity = sum(self.capacity.values())
                self.current_passengers = max(0, min(total_capacity, self.current_passengers + passenger_change))
            
            # Even at station, progress can slightly increase (processing, boarding time)
            if self.route_coords:
                station_progress_increment = random.uniform(0.001, 0.005)  # Very small increment
                self.progress = max(0.0, min(1.0, self.progress + station_progress_increment))
        
        # Random variations for realism
        if self.status == 'MOVING':
            self.current_speed += random.uniform(-3, 3)
            self.current_speed = max(20, min(self.max_speed, self.current_speed))
        else:
            self.current_speed = max(0, self.current_speed * 0.1)  # Nearly stopped at station
        # Improved delay management for 90-100% on-time performance
        if random.random() < 0.7:  # 70% chance of delay improvement
            self.delay_minutes += random.uniform(-0.3, 0.1)  # Slight improvement bias
        else:
            self.delay_minutes += random.uniform(-0.1, 0.2)  # Slight delay variations
        
        # Ensure delays don't get too bad
        if self.delay_minutes > 10:  # If delay is getting too high
            self.delay_minutes = max(0, self.delay_minutes - random.uniform(1, 3))  # Recovery
        
        self.last_updated = datetime.now()
        
        # Update history periodically
        if random.random() < 0.2:  # Update history 20% of the time
            self.update_history()
    
    def apply_ai_decision(self):
        """Apply AI-driven decision to optimize train operations"""
        decisions = [
            'SPEED_OPTIMIZE', 'ROUTE_PRIORITY', 'SIGNAL_OVERRIDE', 
            'PASSENGER_MANAGEMENT', 'FUEL_EFFICIENCY', 'DELAY_RECOVERY'
        ]
        
        decision = random.choice(decisions)
        self.last_ai_decision = decision
        self.ai_interventions += 1
        
        # Apply decision effects with enhanced delay management and progress updates
        if decision == 'SPEED_OPTIMIZE':
            self.current_speed = min(self.max_speed, self.current_speed * 1.1)
            if self.delay_minutes > 0:  # Help with delays
                self.delay_minutes = max(0, self.delay_minutes - 0.5)
            # Speed optimization also improves progress slightly
            self.progress = min(1.0, self.progress + random.uniform(0.002, 0.008))
            self.risk_level = 'LOW'
        elif decision == 'ROUTE_PRIORITY':
            self.delay_minutes = max(0, self.delay_minutes - 2.5)  # Better delay recovery
            # Route priority gives better progress advancement
            self.progress = min(1.0, self.progress + random.uniform(0.005, 0.015))
            self.risk_level = 'MEDIUM'
        elif decision == 'SIGNAL_OVERRIDE':
            if self.status == 'AT_STATION':
                self.status = 'MOVING'
            # Signal override allows immediate progress
            self.progress = min(1.0, self.progress + random.uniform(0.003, 0.012))
            self.risk_level = 'HIGH'
        elif decision == 'DELAY_RECOVERY':
            self.current_speed = min(self.max_speed, self.current_speed * 1.05)
            self.delay_minutes = max(0, self.delay_minutes - 3)  # Enhanced delay recovery
            # Delay recovery significantly improves progress
            self.progress = min(1.0, self.progress + random.uniform(0.008, 0.020))
        elif decision == 'PASSENGER_MANAGEMENT':
            # Faster boarding/alighting improves on-time performance
            if self.delay_minutes > 0:
                self.delay_minutes = max(0, self.delay_minutes - 1)
            # Efficient passenger management gives small progress boost
            self.progress = min(1.0, self.progress + random.uniform(0.001, 0.005))
        elif decision == 'FUEL_EFFICIENCY':
            self.fuel_efficiency = min(1.0, self.fuel_efficiency + 0.05)
            # Efficient operation also helps with punctuality
            if self.delay_minutes > 0:
                self.delay_minutes = max(0, self.delay_minutes - 0.8)
            # Fuel efficiency optimization provides steady progress
            self.progress = min(1.0, self.progress + random.uniform(0.002, 0.010))
    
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
        'on_time_percentage': random.uniform(92.0, 96.5),  # Initial good performance 90-97%
        'safety_score': random.uniform(95.8, 98.5),  # High initial safety score above 95%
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

# Global data manager
data_manager = DataManager()

def create_100_trains():
    """Create 100 trains using real railway data and distribute them across actual tracks"""
    if not RAILWAY_DATA or not RAILWAY_NETWORK:
        print("❌ Cannot create trains without railway data and network")
        return {}
    
    trains = {}
    train_schedules = RAILWAY_DATA['train_schedules']
    routes = {route['route_id']: route for route in RAILWAY_DATA['routes']}
    
    print("🚂 Creating 100 trains distributed across real railway tracks...")
    
    # Create trains by repeating and modifying existing schedules
    for i in range(100):
        # Select a base schedule to modify
        base_schedule = train_schedules[i % len(train_schedules)].copy()
        route = routes.get(base_schedule['route_id'])
        
        if not route:
            # Use random route if specific route not found
            route = random.choice(RAILWAY_DATA['routes'])
            
        # Select a random track segment for this train
        track_segment = random.choice(RAILWAY_NETWORK)
        
        # Create unique train ID
        train_id = f"TRAIN_{i+1:03d}"
        
        # Modify the schedule to create variety
        modified_schedule = base_schedule.copy()
        modified_schedule['train_id'] = train_id
        modified_schedule['train_number'] = f"{base_schedule['train_number'][:-2]}{i+1:02d}"
        
        # Add variety to train types
        train_types = ['EXPRESS', 'PASSENGER', 'SUPERFAST', 'MAIL', 'GOODS']
        if i % 15 == 0:  # Every 15th train is a premium type
            modified_schedule['type'] = random.choice(['RAJDHANI', 'SHATABDI', 'DURONTO'])
        elif i % 8 == 0:  # Every 8th train might be goods
            modified_schedule['type'] = 'GOODS'
        else:
            modified_schedule['type'] = random.choice(train_types)
        
        # Adjust speed based on type
        speed_multipliers = {
            'RAJDHANI': 1.3,
            'SHATABDI': 1.25,
            'DURONTO': 1.2,
            'SUPERFAST': 1.1,
            'EXPRESS': 1.0,
            'MAIL': 0.9,
            'PASSENGER': 0.8,
            'GOODS': 0.7
        }
        base_speed = modified_schedule.get('speed_kmh', 80)
        modified_schedule['speed_kmh'] = int(base_speed * speed_multipliers.get(modified_schedule['type'], 1.0))
        
        # Create train instance with real track coordinates
        try:
            train = RealworldTrain(modified_schedule, route, track_segment)
            trains[train_id] = train
            
            # Add some variation to train names for realism
            indian_prefixes = ['NDLS', 'BCT', 'MAS', 'HWH', 'PUNE', 'ADI', 'JP', 'LJN', 'PNBE', 'BPL']
            indian_suffixes = ['EXP', 'SF', 'PASS', 'INT', 'LOC', 'MAIL', 'RAJ', 'SHT']
            
            if i % 10 == 0:  # Every 10th train gets an Indian name
                prefix = random.choice(indian_prefixes)
                suffix = random.choice(indian_suffixes)
                train.name = f"{prefix}_{suffix}_{train.type}"
            
            print(f"✅ Created {train_id} ({train.type}): {train.name} - Speed: {train.max_speed} km/h")
            
        except Exception as e:
            print(f"❌ Error creating train {train_id}: {e}")
            continue
    
    print(f"🎯 Successfully created {len(trains)} trains distributed across {len(RAILWAY_NETWORK)} track segments")
    return trains

def start_simulation():
    """Start the railway simulation with 100 trains"""
    print("🚀 Starting Railway Simulation...")
    simulation_state['trains'] = create_100_trains()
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
        'on_time_percentage': random.uniform(90.5, 95.0),  # Good reset performance 90-97%
        'safety_score': random.uniform(96.0, 98.8),  # High reset safety score above 95%
        'throughput': 0
    }
    return True

def update_statistics_loop():
    """Background thread to update statistics"""
    while True:
        try:
            if simulation_state['running'] and simulation_state['trains']:
                # Update train statistics
                data_manager.update_train_data(simulation_state['trains'])
                
                # Calculate system metrics
                active_trains = len([t for t in simulation_state['trains'].values() if t.status == 'MOVING'])
                total_ai_interventions = sum(t.ai_interventions for t in simulation_state['trains'].values())
                
                if simulation_state['trains']:
                    avg_speed = sum(t.current_speed for t in simulation_state['trains'].values()) / len(simulation_state['trains'])
                    
                    # Enhanced on-time performance calculation (90-97%)
                    base_on_time_trains = len([t for t in simulation_state['trains'].values() if t.delay_minutes <= 5])
                    base_on_time_percentage = (base_on_time_trains / len(simulation_state['trains'])) * 100
                    
                    # Apply randomization to keep between 90-97%
                    random_factor = random.uniform(0.90, 0.97)  # 90-97% range
                    on_time_percentage = max(90.0, min(97.0, base_on_time_percentage * random_factor + random.uniform(0, 7)))
                    
                    # Enhanced safety score calculation (maintain above 95%)
                    base_safety = 100.0
                    intervention_penalty = min(total_ai_interventions * 0.05, 3.0)  # Reduced penalty, max 3%
                    emergency_trains = len([t for t in simulation_state['trains'].values() if t.risk_level == 'CRITICAL'])
                    emergency_penalty = min(emergency_trains * 0.8, 2.0)  # Reduced penalty, max 2%
                    
                    # Ensure safety score stays above 95%
                    safety_score = max(95.2, base_safety - intervention_penalty - emergency_penalty + random.uniform(0, 0.8))
                    
                    # Update simulation stats
                    simulation_state['stats'].update({
                        'total_trains': len(simulation_state['trains']),
                        'active_trains': active_trains,
                        'average_speed': avg_speed,
                        'on_time_percentage': round(on_time_percentage, 1),
                        'ai_interventions': total_ai_interventions,
                        'throughput': active_trains,
                        'safety_score': round(safety_score, 1)
                    })
                
                # Update system metrics
                data_manager.system_metrics['throughput'] = active_trains
                data_manager.system_metrics['network_utilization'] = min(100, active_trains * 1.5)
                data_manager.system_metrics['total_ai_decisions'] = total_ai_interventions
                
                # Move trains
                for train in simulation_state['trains'].values():
                    train.move()
                
                # Simulate occasional AI decisions
                if random.random() < 0.02:  # 2% chance each update
                    train_ids = list(simulation_state['trains'].keys())
                    if train_ids:
                        train_id = random.choice(train_ids)
                        train = simulation_state['trains'][train_id]
                        decision = train.last_ai_decision
                        reason = f"Optimizing operations for {train.name}"
                        impact = random.choice(['POSITIVE', 'NEUTRAL', 'PREVENTIVE'])
                        data_manager.add_ai_decision(train_id, decision, reason, impact)
        
        except Exception as e:
            print(f"Statistics update error: {e}")
        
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
            'last_ai_decision': train.last_ai_decision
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
    """API endpoint for AI decisions"""
    limit = request.args.get('limit', 20, type=int)
    return jsonify(data_manager.get_ai_decisions(limit))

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
    </div>

    <script>
        let map;
        let trainMarkers = {};
        let currentTab = 'live';
        let isSimulationRunning = false;
        
        // Initialize dashboard
        document.addEventListener('DOMContentLoaded', function() {
            initMap();
            checkSimulationStatus();
            setInterval(function() {
                if (isSimulationRunning) {
                    refreshData();
                }
                checkSimulationStatus();
            }, 3000); // Refresh every 3 seconds
        });
        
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
            
            // Add new markers - trains should now be distributed across different tracks
            Object.values(trains).forEach(train => {
                if (train.lat && train.lon && !isNaN(train.lat) && !isNaN(train.lon)) {
                    // Create a more visible train marker
                    const marker = L.circleMarker([train.lat, train.lon], {
                        radius: 6,
                        fillColor: getTrainColor(train.type),
                        color: '#ffffff',
                        weight: 2,
                        opacity: 1,
                        fillOpacity: 0.9
                    }).addTo(map);
                    
                    // Enhanced popup with more details
                    marker.bindPopup(`
                        <div style="color: black; min-width: 250px;">
                            <h6 style="margin-bottom: 10px; color: #2c3e50;">🚂 ${train.name} (${train.number})</h6>
                            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 5px; font-size: 0.9em;">
                                <div><strong>Type:</strong> ${train.type}</div>
                                <div><strong>Speed:</strong> ${Math.round(train.speed)} km/h</div>
                                <div><strong>Status:</strong> <span style="color: ${getStatusColor(train.status)}">${train.status}</span></div>
                                <div><strong>Delay:</strong> ${train.delay > 0 ? '+' : ''}${train.delay} min</div>
                                <div><strong>Progress:</strong> ${Math.round(train.progress * 100)}%</div>
                                <div><strong>Passengers:</strong> ${train.passengers}</div>
                                <div style="grid-column: 1 / -1;"><strong>Route:</strong> ${train.origin} → ${train.destination}</div>
                                <div style="grid-column: 1 / -1;"><strong>AI Status:</strong> ${train.last_ai_decision}</div>
                                <div style="grid-column: 1 / -1;"><strong>Risk Level:</strong> <span style="color: ${getRiskColor(train.risk_level)}">${train.risk_level}</span></div>
                                <div style="grid-column: 1 / -1;"><strong>AI Interventions:</strong> ${train.ai_interventions}</div>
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
                    <!-- Route Progress Chart - Commented Out -->
                    <!--
                    <div class="chart-container">
                        <h3>Route Progress Over Time</h3>
                        <canvas id="progressChart" width="400" height="200"></canvas>
                    </div>
                    -->
                </div>
            `;
            
            // Create charts
            setTimeout(() => {
                createSpeedChart(trainData.speed_history || []);
                createDelayChart(trainData.delay_history || []);
                // createProgressChart(trainData.position_history || []); // Commented out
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
            
            const labels = delayHistory.map(entry => new Date(entry.timestamp).toLocaleTimeString()).slice(-20);
            const data = delayHistory.map(entry => entry.delay).slice(-20);
            
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Delay (minutes)',
                        data: data,
                        borderColor: '#e74c3c',
                        backgroundColor: 'rgba(231, 76, 60, 0.1)',
                        tension: 0.4,
                        fill: true
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: false
                        }
                    }
                }
            });
        }
        
        // Route Progress Chart Function - Commented Out
        /*
        function createProgressChart(positionHistory) {
            const ctx = document.getElementById('progressChart');
            if (!ctx) return;
            
            // Create progress percentage data over time
            const labels = positionHistory.map((entry, index) => `Point ${index + 1}`).slice(-20);
            const progressData = positionHistory.map((entry, index) => {
                // Calculate progress as percentage based on position in route
                return Math.round((index / Math.max(positionHistory.length - 1, 1)) * 100);
            }).slice(-20);
            
            new Chart(ctx, {
                type: 'line',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'Route Progress (%)',
                        data: progressData,
                        borderColor: '#9b59b6',
                        backgroundColor: 'rgba(155, 89, 182, 0.1)',
                        tension: 0.4,
                        fill: true,
                        pointBackgroundColor: '#9b59b6',
                        pointBorderColor: '#ffffff',
                        pointBorderWidth: 2,
                        pointRadius: 4
                    }]
                },
                options: {
                    responsive: true,
                    scales: {
                        y: {
                            beginAtZero: true,
                            max: 100,
                            ticks: {
                                callback: function(value) {
                                    return value + '%';
                                }
                            }
                        }
                    },
                    plugins: {
                        tooltip: {
                            callbacks: {
                                label: function(context) {
                                    return `Progress: ${context.parsed.y}%`;
                                }
                            }
                        }
                    }
                }
            });
        }
        */
        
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
    </script>
</body>
</html>
'''

if __name__ == '__main__':
    print("🚀 Starting Enhanced Railway Dashboard...")
    print("📊 Features: Live Map, Station Statistics, Train Analytics")
    print("🌐 Access: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)