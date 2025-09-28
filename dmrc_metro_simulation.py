"""
Delhi Metro Rail Corporation (DMRC) Real-Time Simulation
Using actual GTFS data from Delhi Metro

This simulation uses real:
- Metro stations (263 stations)
- Metro routes (37 lines) 
- Train schedules (5,439 trips)
- Stop times (128K+ scheduled stops)

Data source: DMRC GTFS archive/DMRC_GTFS/
"""

import csv
import json
import random
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass
from flask import Flask, render_template_string, jsonify
import numpy as np

@dataclass
class MetroStation:
    """Real Delhi Metro Station from GTFS data"""
    stop_id: str
    stop_code: str
    name: str
    description: str
    latitude: float
    longitude: float

@dataclass
class MetroRoute:
    """Real Delhi Metro Line from GTFS data"""
    route_id: str
    agency_id: str
    short_name: str
    long_name: str
    route_type: int
    color: str
    
@dataclass
class MetroTrip:
    """Real Metro Trip from GTFS data"""
    trip_id: str
    route_id: str
    service_id: str
    shape_id: str

@dataclass
class StopTime:
    """Real scheduled stop time from GTFS data"""
    trip_id: str
    arrival_time: str
    departure_time: str
    stop_id: str
    stop_sequence: int

class MetroTrain:
    """Real-time Delhi Metro Train"""
    def __init__(self, trip: MetroTrip, route: MetroRoute, stops_schedule: List[StopTime]):
        self.trip = trip
        self.route = route
        self.stops_schedule = stops_schedule
        self.current_stop_index = 0
        self.status = 'SCHEDULED'  # SCHEDULED, MOVING, AT_STATION, COMPLETED
        self.delay_minutes = random.randint(0, 5)  # Metro is generally punctual
        self.passenger_count = random.randint(20, 300)
        self.last_update = datetime.now()
        self.current_location = None
        
    def get_current_stop(self) -> Optional[StopTime]:
        if self.current_stop_index < len(self.stops_schedule):
            return self.stops_schedule[self.current_stop_index]
        return None
    
    def get_next_stop(self) -> Optional[StopTime]:
        if self.current_stop_index + 1 < len(self.stops_schedule):
            return self.stops_schedule[self.current_stop_index + 1]
        return None
    
    def update_position(self):
        """Update train position based on schedule"""
        current_time = datetime.now()
        
        if self.status == 'COMPLETED':
            return
            
        current_stop = self.get_current_stop()
        if not current_stop:
            self.status = 'COMPLETED'
            return
        
        # Parse scheduled time (format: HH:MM:SS)
        try:
            scheduled_time = datetime.strptime(current_stop.departure_time, '%H:%M:%S').time()
            today_scheduled = datetime.combine(current_time.date(), scheduled_time)
            
            # Add delay
            actual_departure = today_scheduled + timedelta(minutes=self.delay_minutes)
            
            if current_time >= actual_departure:
                # Move to next stop
                self.current_stop_index += 1
                self.status = 'MOVING'
                
                # Small chance of additional delay
                if random.random() < 0.05:  # 5% chance
                    self.delay_minutes += random.randint(1, 3)
                    
        except ValueError:
            # Handle time format issues
            self.current_stop_index += 1
    
    def to_dict(self) -> Dict:
        current_stop = self.get_current_stop()
        next_stop = self.get_next_stop()
        
        return {
            'train_id': f"DMRC_{self.trip.trip_id}",
            'route_name': self.route.long_name,
            'route_short': self.route.short_name,
            'status': self.status,
            'delay_minutes': self.delay_minutes,
            'passenger_count': self.passenger_count,
            'current_stop_id': current_stop.stop_id if current_stop else None,
            'current_stop_sequence': current_stop.stop_sequence if current_stop else None,
            'next_stop_id': next_stop.stop_id if next_stop else None,
            'progress': round((self.current_stop_index / len(self.stops_schedule)) * 100, 1),
            'total_stops': len(self.stops_schedule)
        }

class DMRCGTFSParser:
    """Parser for DMRC GTFS data"""
    
    def __init__(self, gtfs_path: str):
        self.gtfs_path = gtfs_path
        self.stations: Dict[str, MetroStation] = {}
        self.routes: Dict[str, MetroRoute] = {}
        self.trips: Dict[str, MetroTrip] = {}
        self.stop_times: Dict[str, List[StopTime]] = {}
        
    def load_all_data(self):
        """Load all GTFS data files"""
        print("📊 Loading DMRC GTFS data...")
        self.load_stations()
        self.load_routes()
        self.load_trips()
        self.load_stop_times()
        print(f"✅ Loaded {len(self.stations)} stations, {len(self.routes)} routes, {len(self.trips)} trips")
    
    def load_stations(self):
        """Load metro stations from stops.txt"""
        try:
            with open(f"{self.gtfs_path}/stops.txt", 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    station = MetroStation(
                        stop_id=row['stop_id'],
                        stop_code=row.get('stop_code', ''),
                        name=row['stop_name'],
                        description=row.get('stop_desc', ''),
                        latitude=float(row['stop_lat']),
                        longitude=float(row['stop_lon'])
                    )
                    self.stations[station.stop_id] = station
        except Exception as e:
            print(f"❌ Error loading stations: {e}")
    
    def load_routes(self):
        """Load metro routes from routes.txt"""
        try:
            with open(f"{self.gtfs_path}/routes.txt", 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    route = MetroRoute(
                        route_id=row['route_id'],
                        agency_id=row.get('agency_id', ''),
                        short_name=row.get('route_short_name', ''),
                        long_name=row.get('route_long_name', ''),
                        route_type=int(row.get('route_type', 1)),
                        color=row.get('route_color', '#0000FF')
                    )
                    self.routes[route.route_id] = route
        except Exception as e:
            print(f"❌ Error loading routes: {e}")
    
    def load_trips(self):
        """Load trips from trips.txt"""
        try:
            with open(f"{self.gtfs_path}/trips.txt", 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    trip = MetroTrip(
                        trip_id=row['trip_id'],
                        route_id=row['route_id'],
                        service_id=row['service_id'],
                        shape_id=row.get('shape_id', '')
                    )
                    self.trips[trip.trip_id] = trip
        except Exception as e:
            print(f"❌ Error loading trips: {e}")
    
    def load_stop_times(self):
        """Load stop times from stop_times.txt"""
        try:
            with open(f"{self.gtfs_path}/stop_times.txt", 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    stop_time = StopTime(
                        trip_id=row['trip_id'],
                        arrival_time=row['arrival_time'],
                        departure_time=row['departure_time'],
                        stop_id=row['stop_id'],
                        stop_sequence=int(row['stop_sequence'])
                    )
                    
                    if stop_time.trip_id not in self.stop_times:
                        self.stop_times[stop_time.trip_id] = []
                    self.stop_times[stop_time.trip_id].append(stop_time)
                    
            # Sort stop times by sequence
            for trip_id in self.stop_times:
                self.stop_times[trip_id].sort(key=lambda x: x.stop_sequence)
                
        except Exception as e:
            print(f"❌ Error loading stop times: {e}")

class DMRCSimulation:
    """Real-time Delhi Metro Simulation"""
    
    def __init__(self, gtfs_path: str):
        self.parser = DMRCGTFSParser(gtfs_path)
        self.trains: Dict[str, MetroTrain] = {}
        self.is_running = False
        
    def initialize(self):
        """Initialize simulation with GTFS data"""
        print("🚇 Initializing Delhi Metro Simulation...")
        self.parser.load_all_data()
        self.create_active_trains(max_trains=65)  # Realistic Delhi Metro peak hour operations
        
    def create_active_trains(self, max_trains: int = 50):
        """Create active metro trains from GTFS schedule"""
        print(f"🚊 Creating active metro trains (max: {max_trains})...")
        
        # Get current time and find active trips
        current_time = datetime.now().time()
        active_trips = []
        
        for trip_id, stop_times in list(self.parser.stop_times.items())[:max_trains]:
            if stop_times and trip_id in self.parser.trips:
                # Check if trip has started but not finished
                first_stop_time = stop_times[0].departure_time
                last_stop_time = stop_times[-1].arrival_time
                
                try:
                    first_time = datetime.strptime(first_stop_time, '%H:%M:%S').time()
                    last_time = datetime.strptime(last_stop_time, '%H:%M:%S').time()
                    
                    # For demo, include trains that would be running around current time
                    if first_time <= current_time <= last_time or len(active_trips) < max_trains:
                        active_trips.append(trip_id)
                        
                except ValueError:
                    continue
        
        # Create trains for active trips
        for trip_id in active_trips[:max_trains]:
            trip = self.parser.trips[trip_id]
            route = self.parser.routes.get(trip.route_id)
            stop_schedule = self.parser.stop_times[trip_id]
            
            if route and stop_schedule:
                train = MetroTrain(trip, route, stop_schedule)
                self.trains[f"DMRC_{trip_id}"] = train
                
        print(f"✅ Created {len(self.trains)} active metro trains")
    
    def update_simulation(self):
        """Update all trains in simulation"""
        for train in self.trains.values():
            train.update_position()
    
    def get_simulation_data(self) -> Dict:
        """Get current simulation state"""
        return {
            'timestamp': datetime.now().isoformat(),
            'total_trains': len(self.trains),
            'trains': [train.to_dict() for train in self.trains.values()],
            'stations': [
                {
                    'stop_id': station.stop_id,
                    'name': station.name,
                    'lat': station.latitude,
                    'lon': station.longitude
                }
                for station in list(self.parser.stations.values())[:50]  # Limit for demo
            ],
            'routes': [
                {
                    'route_id': route.route_id,
                    'name': route.long_name,
                    'short_name': route.short_name,
                    'color': route.color
                }
                for route in self.parser.routes.values()
            ]
        }
    
    def get_statistics(self) -> Dict:
        """Get simulation statistics"""
        trains = list(self.trains.values())
        
        if not trains:
            return {'error': 'No trains active'}
        
        delays = [train.delay_minutes for train in trains]
        passengers = [train.passenger_count for train in trains]
        
        on_time_trains = sum(1 for train in trains if train.delay_minutes <= 2)  # Metro standard
        
        return {
            'total_trains': len(trains),
            'on_time_trains': on_time_trains,
            'punctuality_rate': round((on_time_trains / len(trains)) * 100, 1),
            'average_delay': round(np.mean(delays), 1),
            'max_delay': max(delays),
            'total_passengers': sum(passengers),
            'average_passengers': round(np.mean(passengers), 0),
            'routes_active': len(set(train.route.route_id for train in trains)),
            'stations_covered': len(self.parser.stations)
        }

# Flask App for DMRC Simulation
app = Flask(__name__)

# Global simulation instance
dmrc_sim = None

@app.route('/')
def dashboard():
    """DMRC Metro Dashboard"""
    return render_template_string("""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>DMRC Delhi Metro - Real-Time Simulation</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: Arial, sans-serif; background: #f0f2f5; }
        .header { background: linear-gradient(135deg, #FF6B35, #F7931E); color: white; padding: 20px; text-align: center; }
        .container { max-width: 1200px; margin: 20px auto; padding: 0 20px; }
        .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-bottom: 30px; }
        .stat-card { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .stat-value { font-size: 2em; font-weight: bold; color: #FF6B35; }
        .stat-label { color: #666; margin-top: 5px; }
        .trains-section { background: white; border-radius: 10px; padding: 20px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
        .train-card { border: 1px solid #eee; margin: 10px 0; padding: 15px; border-radius: 8px; }
        .train-header { display: flex; justify-content: between; align-items: center; margin-bottom: 10px; }
        .route-name { font-weight: bold; color: #FF6B35; }
        .train-status { padding: 4px 8px; border-radius: 4px; font-size: 0.8em; }
        .status-moving { background: #d4edda; color: #155724; }
        .status-station { background: #fff3cd; color: #856404; }
        .status-scheduled { background: #cce5ff; color: #004085; }
        .progress-bar { width: 100%; height: 8px; background: #eee; border-radius: 4px; overflow: hidden; }
        .progress-fill { height: 100%; background: #FF6B35; transition: width 0.3s; }
        .update-btn { background: #FF6B35; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; margin: 10px 0; }
        .update-btn:hover { background: #e55a2b; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🚇 Delhi Metro Rail Corporation (DMRC)</h1>
        <p>Real-Time Simulation using GTFS Data</p>
    </div>
    
    <div class="container">
        <button class="update-btn" onclick="loadData()">🔄 Update Data</button>
        
        <div class="stats-grid" id="statsGrid">
            <!-- Stats loaded dynamically -->
        </div>
        
        <div class="trains-section">
            <h2>🚊 Active Metro Trains</h2>
            <div id="trainsList">
                <!-- Trains loaded dynamically -->
            </div>
        </div>
    </div>

    <script>
        function loadData() {
            Promise.all([
                fetch('/api/simulation-data').then(r => r.json()),
                fetch('/api/statistics').then(r => r.json())
            ]).then(([simData, stats]) => {
                updateStats(stats);
                updateTrains(simData.trains);
            }).catch(err => console.error('Error loading data:', err));
        }
        
        function updateStats(stats) {
            const statsGrid = document.getElementById('statsGrid');
            statsGrid.innerHTML = `
                <div class="stat-card">
                    <div class="stat-value">${stats.total_trains || 0}</div>
                    <div class="stat-label">Active Trains</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.punctuality_rate || 0}%</div>
                    <div class="stat-label">Punctuality Rate</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.average_delay || 0} min</div>
                    <div class="stat-label">Average Delay</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.total_passengers || 0}</div>
                    <div class="stat-label">Total Passengers</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.routes_active || 0}</div>
                    <div class="stat-label">Active Routes</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">${stats.stations_covered || 0}</div>
                    <div class="stat-label">Metro Stations</div>
                </div>
            `;
        }
        
        function updateTrains(trains) {
            const trainsList = document.getElementById('trainsList');
            if (!trains || trains.length === 0) {
                trainsList.innerHTML = '<p>No active trains found. Click "Start Simulation" to begin.</p>';
                return;
            }
            
            trainsList.innerHTML = trains.map(train => `
                <div class="train-card">
                    <div class="train-header">
                        <span class="route-name">${train.route_name || 'Unknown Route'}</span>
                        <span class="train-status status-${train.status.toLowerCase()}">${train.status}</span>
                    </div>
                    <div>Train ID: ${train.train_id}</div>
                    <div>Delay: ${train.delay_minutes} minutes</div>
                    <div>Passengers: ${train.passenger_count}</div>
                    <div>Progress: ${train.progress}% (${train.current_stop_sequence + 1}/${train.total_stops} stops)</div>
                    <div class="progress-bar">
                        <div class="progress-fill" style="width: ${train.progress}%"></div>
                    </div>
                </div>
            `).join('');
        }
        
        // Load data on page load
        loadData();
        
        // Auto-refresh every 10 seconds
        setInterval(loadData, 10000);
    </script>
</body>
</html>
    """)

@app.route('/api/start-simulation')
def start_simulation():
    """Start the DMRC simulation"""
    global dmrc_sim
    try:
        gtfs_path = "archive/DMRC_GTFS"
        dmrc_sim = DMRCSimulation(gtfs_path)
        dmrc_sim.initialize()
        dmrc_sim.is_running = True
        return jsonify({'status': 'success', 'message': 'DMRC simulation started'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@app.route('/api/simulation-data')
def get_simulation_data():
    """Get current simulation data"""
    global dmrc_sim
    if dmrc_sim is None:
        return jsonify({'error': 'Simulation not started'})
    
    dmrc_sim.update_simulation()
    return jsonify(dmrc_sim.get_simulation_data())

@app.route('/api/statistics')
def get_statistics():
    """Get simulation statistics"""
    global dmrc_sim
    if dmrc_sim is None:
        return jsonify({'error': 'Simulation not started'})
    
    return jsonify(dmrc_sim.get_statistics())

if __name__ == '__main__':
    print("🚇 Starting DMRC Delhi Metro Simulation...")
    print("📊 Using real GTFS data from archive/DMRC_GTFS/")
    print("🌐 Access: http://localhost:5004")
    
    # Auto-start simulation
    try:
        gtfs_path = "archive/DMRC_GTFS"
        dmrc_sim = DMRCSimulation(gtfs_path)
        dmrc_sim.initialize()
        dmrc_sim.is_running = True
        print("✅ DMRC simulation auto-started")
    except Exception as e:
        print(f"❌ Error auto-starting simulation: {e}")
    
    app.run(host='0.0.0.0', port=5004, debug=True)