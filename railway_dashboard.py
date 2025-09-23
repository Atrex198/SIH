#!/usr/bin/env python3
"""
Real-time Web Dashboard for AI Railway Control System
Monitor trains, AI decisions, collisions, and system performance
"""

from flask import Flask, render_template, jsonify, request
import json
import time
import threading
from datetime import datetime
import os
import sys

# Add paths
sys.path.append('/usr/share/sumo/tools')
sys.path.append(os.path.dirname(__file__))

try:
    import traci
    SUMO_AVAILABLE = True
except ImportError:
    SUMO_AVAILABLE = False

app = Flask(__name__)

class RailwayDashboard:
    """Real-time dashboard for railway system monitoring"""
    
    def __init__(self):
        self.train_data = {}
        self.ai_decisions = []
        self.collision_alerts = []
        self.system_stats = {
            'total_trains': 0,
            'active_trains': 0,
            'ai_decisions_count': 0,
            'collisions': 0,
            'avg_speed': 0,
            'system_load': 0
        }
        self.running = False
        
    def start_monitoring(self):
        """Start monitoring SUMO simulation"""
        self.running = True
        monitoring_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        monitoring_thread.start()
        
    def _monitor_loop(self):
        """Main monitoring loop"""
        while self.running:
            try:
                if SUMO_AVAILABLE and traci.isLoaded():
                    self._update_train_data()
                    self._update_system_stats()
                time.sleep(1)  # Update every second
            except Exception as e:
                print(f"Monitoring error: {e}")
                time.sleep(2)
                
    def _update_train_data(self):
        """Update train positions and status"""
        try:
            current_trains = traci.vehicle.getIDList()
            
            for train_id in current_trains:
                pos = traci.vehicle.getPosition(train_id)
                speed = traci.vehicle.getSpeed(train_id) * 3.6  # m/s to km/h
                lane = traci.vehicle.getLaneID(train_id)
                vehicle_type = traci.vehicle.getTypeID(train_id)
                
                self.train_data[train_id] = {
                    'id': train_id,
                    'position': {'x': pos[0], 'y': pos[1]},
                    'speed': round(speed, 1),
                    'lane': lane,
                    'type': vehicle_type,
                    'status': 'MOVING' if speed > 1 else 'STOPPED',
                    'priority': self._get_priority_level(vehicle_type),
                    'last_updated': datetime.now().isoformat()
                }
                
            # Remove trains that are no longer active
            active_ids = set(current_trains)
            self.train_data = {tid: data for tid, data in self.train_data.items() 
                             if tid in active_ids}
                             
        except Exception as e:
            print(f"Train data update error: {e}")
    
    def _get_priority_level(self, vehicle_type):
        """Get priority level for train type"""
        priority_map = {
            'rajdhani': 'CRITICAL',
            'shatabdi': 'HIGH', 
            'express': 'MEDIUM',
            'passenger': 'LOW',
            'freight': 'LOW',
            'metro': 'MEDIUM'
        }
        return priority_map.get(vehicle_type, 'UNKNOWN')
    
    def _update_system_stats(self):
        """Update system-wide statistics"""
        try:
            active_trains = list(traci.vehicle.getIDList())
            
            if active_trains:
                speeds = [traci.vehicle.getSpeed(tid) * 3.6 for tid in active_trains]
                avg_speed = sum(speeds) / len(speeds)
            else:
                avg_speed = 0
                
            self.system_stats.update({
                'total_trains': len(self.train_data),
                'active_trains': len(active_trains),
                'avg_speed': round(avg_speed, 1),
                'system_load': min(100, len(active_trains) * 10),  # Mock system load
                'timestamp': datetime.now().isoformat()
            })
            
        except Exception as e:
            print(f"System stats update error: {e}")
    
    def add_ai_decision(self, train_id, decision, reason):
        """Log AI decision"""
        decision_entry = {
            'timestamp': datetime.now().isoformat(),
            'train_id': train_id,
            'decision': decision,
            'reason': reason,
            'train_type': self.train_data.get(train_id, {}).get('type', 'UNKNOWN')
        }
        
        self.ai_decisions.append(decision_entry)
        
        # Keep only last 100 decisions
        if len(self.ai_decisions) > 100:
            self.ai_decisions = self.ai_decisions[-100:]
            
        self.system_stats['ai_decisions_count'] += 1
    
    def add_collision_alert(self, train1, train2, distance):
        """Log collision alert"""
        alert = {
            'timestamp': datetime.now().isoformat(),
            'train1': train1,
            'train2': train2,
            'distance': round(distance, 1),
            'severity': 'HIGH' if distance < 50 else 'MEDIUM'
        }
        
        self.collision_alerts.append(alert)
        
        # Keep only last 50 alerts
        if len(self.collision_alerts) > 50:
            self.collision_alerts = self.collision_alerts[-50:]
            
        self.system_stats['collisions'] += 1

# Global dashboard instance
dashboard = RailwayDashboard()

# Flask routes
@app.route('/')
def index():
    """Main dashboard page"""
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>AI Railway Control Dashboard</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body { font-family: Arial, sans-serif; margin: 0; padding: 20px; background-color: #f5f5f5; }
            .header { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; margin-bottom: 20px; }
            .stats-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-bottom: 20px; }
            .stat-card { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); text-align: center; }
            .stat-value { font-size: 2em; font-weight: bold; color: #667eea; }
            .stat-label { color: #666; margin-top: 5px; }
            .content-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
            .panel { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .train-list { max-height: 400px; overflow-y: auto; }
            .train-item { padding: 10px; margin: 5px 0; border-radius: 5px; border-left: 4px solid #667eea; }
            .decisions-list { max-height: 300px; overflow-y: auto; }
            .decision-item { padding: 8px; margin: 5px 0; border-radius: 5px; background: #f8f9fa; }
            .priority-critical { border-left-color: #dc3545; }
            .priority-high { border-left-color: #fd7e14; }
            .priority-medium { border-left-color: #ffc107; }
            .priority-low { border-left-color: #28a745; }
            .status-moving { color: #28a745; }
            .status-stopped { color: #dc3545; }
            .refresh-btn { background: #667eea; color: white; border: none; padding: 10px 20px; border-radius: 5px; cursor: pointer; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🚂 AI Railway Control Dashboard</h1>
            <p>Real-time monitoring of AI-controlled railway traffic system</p>
        </div>
        
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value" id="total-trains">0</div>
                <div class="stat-label">Total Trains</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="active-trains">0</div>
                <div class="stat-label">Active Trains</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="ai-decisions">0</div>
                <div class="stat-label">AI Decisions</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="collisions">0</div>
                <div class="stat-label">Collision Alerts</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="avg-speed">0</div>
                <div class="stat-label">Avg Speed (km/h)</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" id="system-load">0%</div>
                <div class="stat-label">System Load</div>
            </div>
        </div>
        
        <div class="content-grid">
            <div class="panel">
                <h3>🚄 Active Trains</h3>
                <button class="refresh-btn" onclick="refreshData()">Refresh</button>
                <div class="train-list" id="train-list">
                    Loading trains...
                </div>
            </div>
            
            <div class="panel">
                <h3>🤖 Recent AI Decisions</h3>
                <div class="decisions-list" id="decisions-list">
                    Loading decisions...
                </div>
            </div>
        </div>
        
        <div class="panel" style="margin-top: 20px;">
            <h3>⚠️ Collision Alerts</h3>
            <div id="collision-alerts">
                No collision alerts
            </div>
        </div>
        
        <script>
            function refreshData() {
                // Update system stats
                fetch('/api/stats')
                    .then(response => response.json())
                    .then(data => {
                        document.getElementById('total-trains').textContent = data.total_trains;
                        document.getElementById('active-trains').textContent = data.active_trains;
                        document.getElementById('ai-decisions').textContent = data.ai_decisions_count;
                        document.getElementById('collisions').textContent = data.collisions;
                        document.getElementById('avg-speed').textContent = data.avg_speed;
                        document.getElementById('system-load').textContent = data.system_load + '%';
                    });
                
                // Update train list
                fetch('/api/trains')
                    .then(response => response.json())
                    .then(trains => {
                        const trainList = document.getElementById('train-list');
                        if (Object.keys(trains).length === 0) {
                            trainList.innerHTML = '<p>No active trains</p>';
                            return;
                        }
                        
                        let html = '';
                        for (const [trainId, train] of Object.entries(trains)) {
                            html += `
                                <div class="train-item priority-${train.priority.toLowerCase()}">
                                    <strong>${trainId}</strong> 
                                    <span class="status-${train.status.toLowerCase()}">${train.status}</span><br>
                                    Type: ${train.type} | Priority: ${train.priority}<br>
                                    Speed: ${train.speed} km/h | Lane: ${train.lane}
                                </div>
                            `;
                        }
                        trainList.innerHTML = html;
                    });
                
                // Update AI decisions
                fetch('/api/decisions')
                    .then(response => response.json())
                    .then(decisions => {
                        const decisionsList = document.getElementById('decisions-list');
                        if (decisions.length === 0) {
                            decisionsList.innerHTML = '<p>No recent decisions</p>';
                            return;
                        }
                        
                        let html = '';
                        for (const decision of decisions.slice(-10)) {
                            const time = new Date(decision.timestamp).toLocaleTimeString();
                            html += `
                                <div class="decision-item">
                                    <strong>${time}</strong> - ${decision.train_id}<br>
                                    ${decision.decision}: ${decision.reason}
                                </div>
                            `;
                        }
                        decisionsList.innerHTML = html;
                    });
                
                // Update collision alerts
                fetch('/api/collisions')
                    .then(response => response.json())
                    .then(collisions => {
                        const alertsDiv = document.getElementById('collision-alerts');
                        if (collisions.length === 0) {
                            alertsDiv.innerHTML = '<p style="color: green;">✅ No collision alerts</p>';
                            return;
                        }
                        
                        let html = '';
                        for (const alert of collisions.slice(-5)) {
                            const time = new Date(alert.timestamp).toLocaleTimeString();
                            html += `
                                <div style="padding: 10px; margin: 5px 0; background: #ffe6e6; border-radius: 5px; border-left: 4px solid #dc3545;">
                                    <strong>${time}</strong> - ${alert.severity} RISK<br>
                                    ${alert.train1} ↔ ${alert.train2} (${alert.distance}m apart)
                                </div>
                            `;
                        }
                        alertsDiv.innerHTML = html;
                    });
            }
            
            // Auto-refresh every 2 seconds
            setInterval(refreshData, 2000);
            
            // Initial load
            refreshData();
        </script>
    </body>
    </html>
    '''

@app.route('/api/stats')
def get_stats():
    """Get system statistics"""
    return jsonify(dashboard.system_stats)

@app.route('/api/trains')
def get_trains():
    """Get train data"""
    return jsonify(dashboard.train_data)

@app.route('/api/decisions')
def get_decisions():
    """Get AI decisions"""
    return jsonify(dashboard.ai_decisions)

@app.route('/api/collisions')
def get_collisions():
    """Get collision alerts"""
    return jsonify(dashboard.collision_alerts)

@app.route('/api/control', methods=['POST'])
def control_train():
    """Manual train control endpoint"""
    data = request.json
    train_id = data.get('train_id')
    action = data.get('action')  # 'stop' or 'resume'
    
    if SUMO_AVAILABLE and traci.isLoaded():
        try:
            if action == 'stop':
                traci.vehicle.setSpeed(train_id, 0)
                return jsonify({'status': 'success', 'message': f'Train {train_id} stopped'})
            elif action == 'resume':
                traci.vehicle.setSpeed(train_id, -1)  # Resume normal speed
                return jsonify({'status': 'success', 'message': f'Train {train_id} resumed'})
        except Exception as e:
            return jsonify({'status': 'error', 'message': str(e)})
    
    return jsonify({'status': 'error', 'message': 'SUMO not connected'})

def start_dashboard():
    """Start the web dashboard"""
    dashboard.start_monitoring()
    app.run(host='0.0.0.0', port=8053, debug=False)

if __name__ == '__main__':
    print("🌐 Starting Railway Control Dashboard...")
    print("📊 Dashboard will be available at: http://localhost:8053")
    start_dashboard()