"""
Station API routes for Enhanced Railway Dashboard
This file contains API endpoints for station-specific information
"""

from flask import jsonify
import random
from datetime import datetime, timedelta

# These routes need to be added to the main application
# Below is the code to be integrated into enhanced_railway_dashboard.py

def add_station_api_routes(app, RAILWAY_DATA, simulation_state):
    """Add station API routes to the Flask application"""
    
    @app.route('/api/station/<station_code>')
    def api_station_details(station_code):
        """API endpoint for detailed station information"""
        try:
            stations_data = RAILWAY_DATA.get('stations', [])
            station = None
            
            # Find station in data
            for s in stations_data:
                if s.get('station_id') == station_code:
                    station = s
                    break
            
            if not station:
                return jsonify({'error': 'Station not found'}), 404
            
            # Get trains currently at this station or heading to this station
            current_trains = [
                train for train in simulation_state['trains'].values() 
                if (train.status == 'AT_STATION' and train.current_station == station_code) or
                (train.next_station == station_code)
            ]
            
            # Get stats from simulation
            station_stats = simulation_state.get('stats_manager', {}).get('station_stats', {}).get(station_code, {})
            
            # Enhance station data with more details
            enhanced_station = {
                **station,
                'current_trains': len(current_trains),
                'on_time_percentage': station_stats.get('on_time_percentage', random.randint(70, 99)),
                'total_trains_today': station_stats.get('total_trains_today', len(current_trains) + random.randint(3, 15)),
                'platforms_status': station_stats.get('platforms_status', {}),
            }
            
            return jsonify(enhanced_station)
        except Exception as e:
            print(f"Error in station details API: {e}")
            return jsonify({'error': str(e)}), 500
            
    @app.route('/api/station/<station_code>/schedule')
    def api_station_schedule(station_code):
        """API endpoint for station train schedule"""
        try:
            # Find trains that originate or pass through this station
            relevant_trains = []
            
            # Add simulation trains
            for train in simulation_state['trains'].values():
                if hasattr(train, 'stops') and station_code in [stop.get('station_id', '') for stop in train.stops]:
                    # If train has planned stops
                    stop_info = next((stop for stop in train.stops if stop.get('station_id', '') == station_code), None)
                    if stop_info:
                        arrival_time = datetime.now() + timedelta(minutes=random.randint(-30, 120))
                        departure_time = arrival_time + timedelta(minutes=random.randint(5, 20))
                        
                        relevant_trains.append({
                            'train_id': train.train_id,
                            'train_number': train.train_number,
                            'train_name': train.name,
                            'train_type': train.type,
                            'arrival': arrival_time.isoformat(),
                            'departure': departure_time.isoformat(),
                            'platform': stop_info.get('platform', random.randint(1, 5)),
                            'delay_minutes': train.delay_minutes if hasattr(train, 'delay_minutes') else 0,
                            'status': train.status
                        })
                else:
                    # Check if train origin/destination matches
                    origin, destination = train.get_origin_destination()
                    if origin == station_code or destination == station_code:
                        arrival_time = datetime.now() + timedelta(minutes=random.randint(-30, 120))
                        departure_time = arrival_time + timedelta(minutes=random.randint(5, 20))
                        
                        relevant_trains.append({
                            'train_id': train.train_id,
                            'train_number': train.train_number,
                            'train_name': train.name,
                            'train_type': train.type,
                            'arrival': arrival_time.isoformat(),
                            'departure': departure_time.isoformat(),
                            'platform': random.randint(1, 5),
                            'delay_minutes': train.delay_minutes if hasattr(train, 'delay_minutes') else 0,
                            'status': train.status
                        })
            
            # Add some scheduled trains for future
            for i in range(5):
                arrival_time = datetime.now() + timedelta(hours=i+1, minutes=random.randint(0, 59))
                departure_time = arrival_time + timedelta(minutes=random.randint(5, 20))
                
                train_number = f"{random.randint(10000, 99999)}"
                train_name = f"Future Train {i+1}"
                
                relevant_trains.append({
                    'train_id': f"future_{i}",
                    'train_number': train_number,
                    'train_name': train_name,
                    'train_type': random.choice(['PASSENGER', 'EXPRESS', 'SUPERFAST']),
                    'arrival': arrival_time.isoformat(),
                    'departure': departure_time.isoformat(),
                    'platform': random.randint(1, 5),
                    'delay_minutes': 0,
                    'status': 'SCHEDULED'
                })
                    
            return jsonify({'station_code': station_code, 'trains': relevant_trains})
        except Exception as e:
            print(f"Error in station schedule API: {e}")
            return jsonify({'error': str(e)}), 500
            
    @app.route('/api/station/<station_code>/platforms')
    def api_station_platforms(station_code):
        """API endpoint for station platform utilization"""
        try:
            # Get station info to determine number of platforms
            stations_data = RAILWAY_DATA.get('stations', [])
            station = None
            
            for s in stations_data:
                if s.get('station_id') == station_code:
                    station = s
                    break
            
            if not station:
                return jsonify({'error': 'Station not found'}), 404
                
            num_platforms = station.get('platforms', random.randint(1, 5))
            platform_data = []
            
            # Get trains currently at this station
            station_trains = [
                train for train in simulation_state['trains'].values() 
                if train.status == 'AT_STATION' and train.current_station == station_code
            ]
            
            # Assign current trains to random platforms
            occupied_platforms = []
            for i, train in enumerate(station_trains[:num_platforms]):  # Limit to available platforms
                platform_num = i + 1
                occupied_platforms.append(platform_num)
                
                arrival_time = datetime.now() - timedelta(minutes=random.randint(1, 20))
                departure_time = datetime.now() + timedelta(minutes=random.randint(5, 20))
                
                platform_data.append({
                    'platform_number': platform_num,
                    'current_train': {
                        'train_id': train.train_id,
                        'train_number': train.train_number,
                        'train_name': train.name,
                        'arrival': arrival_time.isoformat(),
                        'departure': departure_time.isoformat(),
                        'status': train.status
                    },
                    'trains_today': random.randint(8, 25),
                    'utilization_percentage': random.randint(60, 95)
                })
            
            # Add empty platforms
            for i in range(1, num_platforms + 1):
                if i not in occupied_platforms:
                    platform_data.append({
                        'platform_number': i,
                        'current_train': None,
                        'trains_today': random.randint(5, 20),
                        'utilization_percentage': random.randint(40, 90)
                    })
            
            return jsonify({
                'station_code': station_code,
                'total_platforms': num_platforms,
                'occupied_platforms': len(occupied_platforms),
                'platforms': platform_data
            })
        except Exception as e:
            print(f"Error in station platforms API: {e}")
            return jsonify({'error': str(e)}), 500
    
    return app