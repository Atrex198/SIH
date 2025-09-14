"""
Data loading and preprocessing utilities for railway datasets
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import logging

from .railway_network import (
    RailwayNetwork, Train, Station, TrackSegment, Junction,
    TrainType, NodeType, EdgeType
)

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles loading and preprocessing of railway data from various sources
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories if they don't exist
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def load_station_data(self, filepath: str) -> Dict[str, Station]:
        """
        Load station data from CSV file
        Expected columns: id, name, position_km, num_platforms, platform_lengths_json
        """
        stations = {}
        
        try:
            df = pd.read_csv(filepath)
            
            for _, row in df.iterrows():
                platform_lengths = json.loads(row['platform_lengths_json'])
                
                station = Station(
                    id=row['id'],
                    name=row['name'],
                    position=float(row['position_km']),
                    num_platforms=int(row['num_platforms']),
                    platform_lengths=platform_lengths,
                    dwell_time_avg=row.get('dwell_time_avg', 2.0),
                    is_crossing_station=row.get('is_crossing_station', False)
                )
                
                stations[station.id] = station
                
            logger.info(f"Loaded {len(stations)} stations from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading station data: {e}")
            
        return stations
    
    def load_track_data(self, filepath: str) -> Dict[str, TrackSegment]:
        """
        Load track segment data from CSV file
        Expected columns: id, start_position, end_position, max_speed, gradient, is_single_line
        """
        tracks = {}
        
        try:
            df = pd.read_csv(filepath)
            
            for _, row in df.iterrows():
                track = TrackSegment(
                    id=row['id'],
                    start_position=float(row['start_position']),
                    end_position=float(row['end_position']),
                    max_speed=float(row['max_speed']),
                    gradient=row.get('gradient', 0.0),
                    curvature=row.get('curvature', 0.0),
                    is_single_line=row.get('is_single_line', False)
                )
                
                tracks[track.id] = track
                
            logger.info(f"Loaded {len(tracks)} track segments from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading track data: {e}")
            
        return tracks
    
    def load_train_schedule(self, filepath: str) -> Dict[str, Train]:
        """
        Load train schedule data from CSV file
        Expected columns: train_id, name, type, route_json, schedule_json
        """
        trains = {}
        
        try:
            df = pd.read_csv(filepath)
            
            for _, row in df.iterrows():
                route = json.loads(row['route_json'])
                schedule = json.loads(row['schedule_json'])
                
                # Map train type string to enum
                train_type_map = {
                    'rajdhani': TrainType.RAJDHANI,
                    'shatabdi': TrainType.SHATABDI,
                    'vande_bharat': TrainType.VANDE_BHARAT,
                    'mail_express': TrainType.MAIL_EXPRESS,
                    'passenger': TrainType.PASSENGER,
                    'freight': TrainType.FREIGHT
                }
                
                train_type = train_type_map.get(row['type'].lower(), TrainType.PASSENGER)
                
                train = Train(
                    id=row['train_id'],
                    name=row['name'],
                    train_type=train_type,
                    current_position=0.0,  # Will be set during simulation
                    speed=0.0,
                    target_speed=row.get('max_speed', 100.0),
                    delay=0.0,
                    route=route,
                    scheduled_arrival=schedule
                )
                
                trains[train.id] = train
                
            logger.info(f"Loaded {len(trains)} trains from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading train data: {e}")
            
        return trains
    
    def create_sample_dataset(self):
        """
        Create sample datasets for development and testing
        This generates CSV files that can be used to test the data loading functions
        """
        
        # Sample station data
        stations_data = [
            {
                'id': 'STN001',
                'name': 'Mumbai Central',
                'position_km': 0.0,
                'num_platforms': 6,
                'platform_lengths_json': json.dumps([400, 400, 400, 400, 350, 350]),
                'dwell_time_avg': 2.0,
                'is_crossing_station': False
            },
            {
                'id': 'STN002', 
                'name': 'Andheri',
                'position_km': 15.0,
                'num_platforms': 4,
                'platform_lengths_json': json.dumps([400, 400, 350, 300]),
                'dwell_time_avg': 1.5,
                'is_crossing_station': False
            },
            {
                'id': 'STN003',
                'name': 'Borivali',
                'position_km': 30.0,
                'num_platforms': 4,
                'platform_lengths_json': json.dumps([400, 400, 350, 300]),
                'dwell_time_avg': 2.0,
                'is_crossing_station': True
            },
            {
                'id': 'STN004',
                'name': 'Virar',
                'position_km': 60.0,
                'num_platforms': 3,
                'platform_lengths_json': json.dumps([400, 350, 300]),
                'dwell_time_avg': 3.0,
                'is_crossing_station': False
            }
        ]
        
        stations_df = pd.DataFrame(stations_data)
        stations_df.to_csv(self.raw_dir / "stations.csv", index=False)
        
        # Sample track data
        tracks_data = [
            {
                'id': 'TRK001',
                'start_position': 0.0,
                'end_position': 15.0,
                'max_speed': 100.0,
                'gradient': 0.5,
                'curvature': 0.0,
                'is_single_line': False
            },
            {
                'id': 'TRK002',
                'start_position': 15.0,
                'end_position': 30.0,
                'max_speed': 120.0,
                'gradient': -0.2,
                'curvature': 5.0,
                'is_single_line': False
            },
            {
                'id': 'TRK003',
                'start_position': 30.0,
                'end_position': 45.0,
                'max_speed': 110.0,
                'gradient': 0.0,
                'curvature': 2.0,
                'is_single_line': True
            },
            {
                'id': 'TRK004',
                'start_position': 45.0,
                'end_position': 60.0,
                'max_speed': 100.0,
                'gradient': -1.0,
                'curvature': 0.0,
                'is_single_line': False
            }
        ]
        
        tracks_df = pd.DataFrame(tracks_data)
        tracks_df.to_csv(self.raw_dir / "tracks.csv", index=False)
        
        # Sample train schedule data
        trains_data = [
            {
                'train_id': 'T12001',
                'name': 'Rajdhani Express',
                'type': 'rajdhani',
                'route_json': json.dumps(['STN001', 'STN003', 'STN004']),
                'schedule_json': json.dumps({
                    'STN001': 0.0,      # departure time (minutes from start)
                    'STN003': 25.0,     # arrival at Borivali
                    'STN004': 55.0      # arrival at Virar
                }),
                'max_speed': 130.0
            },
            {
                'train_id': 'T12951',
                'name': 'Mumbai Rajdhani', 
                'type': 'rajdhani',
                'route_json': json.dumps(['STN004', 'STN003', 'STN001']),
                'schedule_json': json.dumps({
                    'STN004': 0.0,
                    'STN003': 30.0,
                    'STN001': 60.0
                }),
                'max_speed': 130.0
            },
            {
                'train_id': 'T19019',
                'name': 'Dehradun Express',
                'type': 'mail_express',
                'route_json': json.dumps(['STN001', 'STN002', 'STN003', 'STN004']),
                'schedule_json': json.dumps({
                    'STN001': 10.0,
                    'STN002': 25.0,
                    'STN003': 45.0,
                    'STN004': 75.0
                }),
                'max_speed': 110.0
            },
            {
                'train_id': 'F50001',
                'name': 'Container Express',
                'type': 'freight',
                'route_json': json.dumps(['STN001', 'STN004']),
                'schedule_json': json.dumps({
                    'STN001': 5.0,
                    'STN004': 90.0
                }),
                'max_speed': 75.0
            },
            {
                'train_id': 'P95001',
                'name': 'Local Passenger',
                'type': 'passenger',
                'route_json': json.dumps(['STN001', 'STN002', 'STN003', 'STN004']),
                'schedule_json': json.dumps({
                    'STN001': 0.0,
                    'STN002': 20.0,
                    'STN003': 40.0,
                    'STN004': 80.0
                }),
                'max_speed': 90.0
            }
        ]
        
        trains_df = pd.DataFrame(trains_data)
        trains_df.to_csv(self.raw_dir / "trains.csv", index=False)
        
        logger.info("Sample datasets created in data/raw/")
        
        return {
            'stations': self.raw_dir / "stations.csv",
            'tracks': self.raw_dir / "tracks.csv", 
            'trains': self.raw_dir / "trains.csv"
        }
    
    def load_complete_network(self, 
                            stations_file: Optional[str] = None,
                            tracks_file: Optional[str] = None,
                            trains_file: Optional[str] = None) -> RailwayNetwork:
        """
        Load complete railway network from data files
        """
        network = RailwayNetwork()
        
        # Use default files if not specified
        if stations_file is None:
            stations_file = self.raw_dir / "stations.csv"
        if tracks_file is None:
            tracks_file = self.raw_dir / "tracks.csv"
        if trains_file is None:
            trains_file = self.raw_dir / "trains.csv"
        
        # Load stations
        if Path(stations_file).exists():
            stations = self.load_station_data(stations_file)
            for station in stations.values():
                network.add_station(station)
        
        # Load tracks
        if Path(tracks_file).exists():
            tracks = self.load_track_data(tracks_file)
            for track in tracks.values():
                network.add_track_segment(track)
        
        # Load trains
        if Path(trains_file).exists():
            trains = self.load_train_schedule(trains_file)
            for train in trains.values():
                network.add_train(train)
        
        # Auto-connect tracks based on positions (simplified heuristic)
        self._auto_connect_network(network)
        
        logger.info(f"Loaded complete network: {len(network.trains)} trains, "
                   f"{len(network.stations)} stations, {len(network.track_segments)} tracks")
        
        return network
    
    def _auto_connect_network(self, network: RailwayNetwork):
        """
        Automatically connect track segments and stations based on positions
        This is a simplified heuristic - real networks would have explicit topology data
        """
        
        # Sort track segments by start position
        sorted_tracks = sorted(network.track_segments.items(), 
                             key=lambda x: x[1].start_position)
        
        # Connect consecutive track segments
        for i in range(len(sorted_tracks) - 1):
            current_id, current_track = sorted_tracks[i]
            next_id, next_track = sorted_tracks[i + 1]
            
            # If end of current track is close to start of next track
            if abs(current_track.end_position - next_track.start_position) < 1.0:
                network.connect_tracks(current_id, next_id)
        
        # Connect tracks to stations
        for station_id, station in network.stations.items():
            for track_id, track in network.track_segments.items():
                # If station is within track segment bounds
                if (track.start_position <= station.position <= track.end_position or
                    track.end_position <= station.position <= track.start_position):
                    network.connect_track_to_station(track_id, station_id)


def get_indian_railways_sample_data():
    """
    Get sample data based on actual Indian Railways routes for realistic testing
    This can be expanded with real data from Indian Railways APIs/datasets
    """
    
    # Sample based on Mumbai-Pune route
    sample_data = {
        'section_name': 'Mumbai-Pune Main Line (Sample)',
        'stations': [
            {'name': 'Chhatrapati Shivaji Maharaj Terminus', 'code': 'CSMT', 'position': 0.0},
            {'name': 'Thane', 'code': 'TNA', 'position': 34.0},
            {'name': 'Kalyan Junction', 'code': 'KYN', 'position': 54.0},
            {'name': 'Lonavala', 'code': 'LNL', 'position': 106.0},
            {'name': 'Pune Junction', 'code': 'PUNE', 'position': 192.0}
        ],
        'premium_trains': [
            {'number': '12127', 'name': 'Mumbai CST - Pune Intercity Express'},
            {'number': '11301', 'name': 'Udyan Express'},
            {'number': '12701', 'name': 'Hussainsagar Express'}
        ],
        'freight_corridors': True,
        'electrified': True,
        'double_line': True
    }
    
    return sample_data


if __name__ == "__main__":
    # Test data loading functionality
    loader = DataLoader()
    
    print("Creating sample datasets...")
    files = loader.create_sample_dataset()
    
    print(f"Created files: {files}")
    
    print("\nLoading complete network...")
    network = loader.load_complete_network()
    
    print(f"Network loaded with:")
    print(f"- {len(network.trains)} trains")
    print(f"- {len(network.stations)} stations")
    print(f"- {len(network.track_segments)} track segments")
    
    # Test HeteroData conversion
    hetero_data = network.get_hetero_data()
    print(f"\nHeteroData created with keys: {list(hetero_data.keys())}")
    
    # Save processed network
    network.save_to_json("data/processed/sample_network.json")
    print("Saved processed network to data/processed/sample_network.json")