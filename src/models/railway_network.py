"""
Railway Network Data Models

This module implements heterogeneous graph representation for railway networks
following the architecture described in the technical guide.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from enum import Enum
import networkx as nx
import torch
from torch_geometric.data import HeteroData
import uuid
import json


class NodeType(Enum):
    """Types of nodes in the railway network graph"""
    TRAIN = "train"
    STATION = "station"
    TRACK_SEGMENT = "track_segment" 
    JUNCTION = "junction"


class EdgeType(Enum):
    """Types of edges in the railway network graph"""
    TRAIN_ON_TRACK = "train_on_track"
    TRACK_CONNECTS_TO = "track_connects_to"
    TRACK_TO_STATION = "track_to_station"
    TRAIN_TO_NEXT_STATION = "train_to_next_station"


class TrainType(Enum):
    """Train priority hierarchy as per Indian Railways"""
    RAJDHANI = "rajdhani"          # Highest priority
    SHATABDI = "shatabdi"          # High priority  
    VANDE_BHARAT = "vande_bharat"  # High priority
    MAIL_EXPRESS = "mail_express"   # Medium priority
    PASSENGER = "passenger"         # Low priority
    FREIGHT = "freight"            # Lowest priority


@dataclass
class Train:
    """Represents a train in the railway network"""
    id: str
    name: str
    train_type: TrainType
    current_position: float  # km from start of section
    speed: float            # km/h
    target_speed: float     # km/h
    delay: float           # minutes
    route: List[str]       # List of station IDs in order
    current_station_idx: int = 0
    
    # Physical properties
    length: float = 400.0   # meters
    max_speed: float = 120.0 # km/h
    acceleration: float = 0.5 # m/s²
    braking_rate: float = 1.0 # m/s²
    
    # Schedule
    scheduled_arrival: Dict[str, float] = field(default_factory=dict)  # station_id -> time
    actual_arrival: Dict[str, float] = field(default_factory=dict)
    
    def get_priority_score(self) -> int:
        """Get numerical priority score (higher = more priority)"""
        priority_map = {
            TrainType.RAJDHANI: 100,
            TrainType.SHATABDI: 90,
            TrainType.VANDE_BHARAT: 90,
            TrainType.MAIL_EXPRESS: 70,
            TrainType.PASSENGER: 50,
            TrainType.FREIGHT: 30
        }
        return priority_map.get(self.train_type, 30)
    
    def get_features(self) -> np.ndarray:
        """Get feature vector for GNN"""
        return np.array([
            self.current_position,
            self.speed,
            self.target_speed,
            self.delay,
            self.get_priority_score(),
            self.length,
            self.max_speed,
            self.current_station_idx / len(self.route) if self.route else 0
        ], dtype=np.float32)


@dataclass  
class Station:
    """Represents a railway station"""
    id: str
    name: str
    position: float        # km from start of section
    num_platforms: int
    platform_lengths: List[float]  # meters
    platform_occupancy: List[Optional[str]] = field(default_factory=list)  # train_ids
    
    # Operational data
    dwell_time_avg: float = 2.0  # average stop time in minutes
    is_crossing_station: bool = False  # for single-line sections
    
    def __post_init__(self):
        if not self.platform_occupancy:
            self.platform_occupancy = [None] * self.num_platforms
    
    def get_available_platforms(self) -> List[int]:
        """Get list of available platform indices"""
        return [i for i, occupied in enumerate(self.platform_occupancy) if not occupied]
    
    def assign_platform(self, train_id: str) -> Optional[int]:
        """Assign train to an available platform"""
        available = self.get_available_platforms()
        if available:
            platform_idx = available[0]
            self.platform_occupancy[platform_idx] = train_id
            return platform_idx
        return None
    
    def release_platform(self, platform_idx: int):
        """Release platform when train departs"""
        if 0 <= platform_idx < len(self.platform_occupancy):
            self.platform_occupancy[platform_idx] = None
    
    def get_features(self) -> np.ndarray:
        """Get feature vector for GNN"""
        return np.array([
            self.position,
            self.num_platforms,
            len(self.get_available_platforms()),
            np.mean(self.platform_lengths),
            self.dwell_time_avg,
            float(self.is_crossing_station)
        ], dtype=np.float32)


@dataclass
class TrackSegment:
    """Represents a track segment (block section)"""
    id: str
    start_position: float  # km
    end_position: float    # km  
    max_speed: float       # km/h
    is_occupied: bool = False
    occupying_train: Optional[str] = None
    signal_aspect: str = "GREEN"  # GREEN, YELLOW, RED
    
    # Physical properties
    gradient: float = 0.0   # percentage grade
    curvature: float = 0.0  # degrees per km
    is_single_line: bool = False
    
    @property
    def length(self) -> float:
        """Get segment length in km"""
        return abs(self.end_position - self.start_position)
    
    def occupy(self, train_id: str):
        """Mark segment as occupied by train"""
        self.is_occupied = True
        self.occupying_train = train_id
        self.signal_aspect = "RED"
    
    def release(self):
        """Release segment when train exits"""
        self.is_occupied = False
        self.occupying_train = None
        self.signal_aspect = "GREEN"
    
    def get_features(self) -> np.ndarray:
        """Get feature vector for GNN"""
        signal_encoding = {"GREEN": 0, "YELLOW": 1, "RED": 2}
        return np.array([
            self.start_position,
            self.end_position,
            self.length,
            self.max_speed,
            float(self.is_occupied),
            signal_encoding.get(self.signal_aspect, 0),
            self.gradient,
            self.curvature,
            float(self.is_single_line)
        ], dtype=np.float32)


@dataclass
class Junction:
    """Represents a railway junction or switch"""
    id: str
    position: float
    connected_tracks: List[str]  # track segment IDs
    switch_position: str = "NORMAL"  # NORMAL, REVERSE
    is_interlocked: bool = True
    
    def get_features(self) -> np.ndarray:
        """Get feature vector for GNN"""
        return np.array([
            self.position,
            len(self.connected_tracks),
            float(self.switch_position == "REVERSE"),
            float(self.is_interlocked)
        ], dtype=np.float32)


class RailwayNetwork:
    """
    Main class representing the complete railway network as a heterogeneous graph
    """
    
    def __init__(self):
        self.trains: Dict[str, Train] = {}
        self.stations: Dict[str, Station] = {}
        self.track_segments: Dict[str, TrackSegment] = {}
        self.junctions: Dict[str, Junction] = {}
        
        # Graph structure
        self.graph = nx.MultiDiGraph()
        
    def add_train(self, train: Train):
        """Add a train to the network"""
        self.trains[train.id] = train
        self.graph.add_node(train.id, node_type=NodeType.TRAIN, data=train)
    
    def add_station(self, station: Station):
        """Add a station to the network"""
        self.stations[station.id] = station
        self.graph.add_node(station.id, node_type=NodeType.STATION, data=station)
    
    def add_track_segment(self, segment: TrackSegment):
        """Add a track segment to the network"""
        self.track_segments[segment.id] = segment
        self.graph.add_node(segment.id, node_type=NodeType.TRACK_SEGMENT, data=segment)
    
    def add_junction(self, junction: Junction):
        """Add a junction to the network"""
        self.junctions[junction.id] = junction
        self.graph.add_node(junction.id, node_type=NodeType.JUNCTION, data=junction)
    
    def connect_tracks(self, track1_id: str, track2_id: str, bidirectional: bool = True):
        """Create connection between track segments"""
        self.graph.add_edge(track1_id, track2_id, edge_type=EdgeType.TRACK_CONNECTS_TO)
        if bidirectional:
            self.graph.add_edge(track2_id, track1_id, edge_type=EdgeType.TRACK_CONNECTS_TO)
    
    def connect_track_to_station(self, track_id: str, station_id: str):
        """Connect track segment to station"""
        self.graph.add_edge(track_id, station_id, edge_type=EdgeType.TRACK_TO_STATION)
    
    def place_train_on_track(self, train_id: str, track_id: str):
        """Place train on a track segment"""
        # Remove existing train-track connections
        edges_to_remove = [(u, v, k) for u, v, k, d in self.graph.edges(train_id, keys=True, data=True) 
                          if d.get('edge_type') == EdgeType.TRAIN_ON_TRACK]
        for u, v, k in edges_to_remove:
            self.graph.remove_edge(u, v, k)
        
        # Add new connection
        self.graph.add_edge(train_id, track_id, edge_type=EdgeType.TRAIN_ON_TRACK)
        
        # Update track occupancy
        if track_id in self.track_segments:
            self.track_segments[track_id].occupy(train_id)
    
    def get_hetero_data(self) -> HeteroData:
        """
        Convert network to PyTorch Geometric HeteroData format for GNN processing
        """
        data = HeteroData()
        
        # Node features for each node type
        for node_type in NodeType:
            node_ids = [node_id for node_id, node_data in self.graph.nodes(data=True) 
                       if node_data['node_type'] == node_type]
            
            if node_ids:
                features = []
                for node_id in node_ids:
                    node_obj = self.graph.nodes[node_id]['data']
                    features.append(node_obj.get_features())
                
                data[node_type.value].x = torch.tensor(np.stack(features), dtype=torch.float32)
                data[node_type.value].num_nodes = len(node_ids)
        
        # Edge indices for each edge type  
        for edge_type in EdgeType:
            edge_indices = []
            for u, v, edge_data in self.graph.edges(data=True):
                if edge_data.get('edge_type') == edge_type:
                    # Map node IDs to indices within their node type
                    u_type = self.graph.nodes[u]['node_type'].value
                    v_type = self.graph.nodes[v]['node_type'].value
                    
                    u_nodes = [n for n, d in self.graph.nodes(data=True) if d['node_type'].value == u_type]
                    v_nodes = [n for n, d in self.graph.nodes(data=True) if d['node_type'].value == v_type]
                    
                    u_idx = u_nodes.index(u)
                    v_idx = v_nodes.index(v)
                    
                    edge_indices.append([u_idx, v_idx])
            
            if edge_indices:
                edge_tensor = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
                # Edge type format: (source_type, relation, target_type)
                edge_name = f"{u_type}__{edge_type.value}__{v_type}"
                data[u_type, edge_type.value, v_type].edge_index = edge_tensor
        
        return data
    
    def get_conflicts(self) -> List[Tuple[str, str, str]]:
        """
        Get list of current conflicts (train_id1, train_id2, resource_id)
        """
        conflicts = []
        
        # Check track segment conflicts
        for track_id, track in self.track_segments.items():
            if track.is_occupied:
                # Find other trains approaching this track
                for train_id, train in self.trains.items():
                    if train_id != track.occupying_train:
                        # Simple conflict detection - can be enhanced
                        if abs(train.current_position - track.start_position) < 5.0:  # 5km proximity
                            conflicts.append((track.occupying_train, train_id, track_id))
        
        return conflicts
    
    def get_network_state(self) -> Dict[str, Any]:
        """Get complete network state for simulation"""
        return {
            'trains': {tid: {
                'position': train.current_position,
                'speed': train.speed,
                'delay': train.delay,
                'priority': train.get_priority_score()
            } for tid, train in self.trains.items()},
            'tracks': {tid: {
                'occupied': track.is_occupied,
                'occupying_train': track.occupying_train,
                'signal': track.signal_aspect
            } for tid, track in self.track_segments.items()},
            'stations': {sid: {
                'available_platforms': len(station.get_available_platforms()),
                'total_platforms': station.num_platforms
            } for sid, station in self.stations.items()}
        }
    
    def save_to_json(self, filepath: str):
        """Save network configuration to JSON file"""
        network_data = {
            'trains': {tid: {
                'id': train.id,
                'name': train.name,
                'type': train.train_type.value,
                'route': train.route,
                'current_position': train.current_position,
                'speed': train.speed,
                'delay': train.delay
            } for tid, train in self.trains.items()},
            'stations': {sid: {
                'id': station.id,
                'name': station.name,
                'position': station.position,
                'num_platforms': station.num_platforms,
                'platform_lengths': station.platform_lengths
            } for sid, station in self.stations.items()},
            'track_segments': {tid: {
                'id': segment.id,
                'start_position': segment.start_position,
                'end_position': segment.end_position,
                'max_speed': segment.max_speed,
                'is_single_line': segment.is_single_line
            } for tid, segment in self.track_segments.items()}
        }
        
        with open(filepath, 'w') as f:
            json.dump(network_data, f, indent=2)
    
    @classmethod
    def load_from_json(cls, filepath: str) -> 'RailwayNetwork':
        """Load network configuration from JSON file"""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        network = cls()
        
        # Load stations
        for station_data in data.get('stations', {}).values():
            station = Station(
                id=station_data['id'],
                name=station_data['name'],
                position=station_data['position'],
                num_platforms=station_data['num_platforms'],
                platform_lengths=station_data['platform_lengths']
            )
            network.add_station(station)
        
        # Load track segments
        for segment_data in data.get('track_segments', {}).values():
            segment = TrackSegment(
                id=segment_data['id'],
                start_position=segment_data['start_position'],
                end_position=segment_data['end_position'],
                max_speed=segment_data['max_speed'],
                is_single_line=segment_data.get('is_single_line', False)
            )
            network.add_track_segment(segment)
        
        # Load trains
        for train_data in data.get('trains', {}).values():
            train = Train(
                id=train_data['id'],
                name=train_data['name'],
                train_type=TrainType(train_data['type']),
                current_position=train_data['current_position'],
                speed=train_data['speed'],
                target_speed=train_data['speed'],
                delay=train_data['delay'],
                route=train_data['route']
            )
            network.add_train(train)
        
        return network


def create_sample_network() -> RailwayNetwork:
    """
    Create a sample railway network for testing and development
    This represents a simplified section with 3 stations and mixed traffic
    """
    network = RailwayNetwork()
    
    # Create stations
    stations = [
        Station("STN001", "Mumbai Central", 0.0, 6, [400, 400, 400, 400, 350, 350]),
        Station("STN002", "Borivali", 30.0, 4, [400, 400, 350, 300]),
        Station("STN003", "Virar", 60.0, 3, [400, 350, 300])
    ]
    
    for station in stations:
        network.add_station(station)
    
    # Create track segments (simplified double line)
    track_segments = [
        TrackSegment("TRK001", 0.0, 15.0, 100.0),    # Mumbai Central to mid-point
        TrackSegment("TRK002", 15.0, 30.0, 120.0),   # Mid-point to Borivali
        TrackSegment("TRK003", 30.0, 45.0, 110.0),   # Borivali to mid-point
        TrackSegment("TRK004", 45.0, 60.0, 100.0),   # Mid-point to Virar
    ]
    
    for segment in track_segments:
        network.add_track_segment(segment)
    
    # Connect track segments
    network.connect_tracks("TRK001", "TRK002")
    network.connect_tracks("TRK002", "TRK003") 
    network.connect_tracks("TRK003", "TRK004")
    
    # Connect tracks to stations
    network.connect_track_to_station("TRK001", "STN001")
    network.connect_track_to_station("TRK002", "STN002")
    network.connect_track_to_station("TRK004", "STN003")
    
    # Create sample trains
    trains = [
        Train("T12001", "Rajdhani Express", TrainType.RAJDHANI, 5.0, 110.0, 110.0, -2.0, 
              ["STN001", "STN002", "STN003"]),
        Train("T12951", "Mumbai Rajdhani", TrainType.RAJDHANI, 45.0, 120.0, 120.0, 5.0,
              ["STN003", "STN002", "STN001"]),
        Train("T19019", "Dehradun Express", TrainType.MAIL_EXPRESS, 20.0, 90.0, 100.0, 8.0,
              ["STN001", "STN003"]),
        Train("F50001", "Goods Train", TrainType.FREIGHT, 10.0, 60.0, 80.0, 15.0,
              ["STN001", "STN002", "STN003"])
    ]
    
    for train in trains:
        network.add_train(train)
    
    return network


if __name__ == "__main__":
    # Test the data models
    print("Creating sample railway network...")
    
    network = create_sample_network()
    
    print(f"Network created with:")
    print(f"- {len(network.trains)} trains")
    print(f"- {len(network.stations)} stations") 
    print(f"- {len(network.track_segments)} track segments")
    
    # Test HeteroData conversion
    print("\nTesting HeteroData conversion...")
    hetero_data = network.get_hetero_data()
    print(f"HeteroData keys: {hetero_data.keys()}")
    
    # Test network state
    print("\nCurrent network state:")
    state = network.get_network_state()
    print(f"Trains: {list(state['trains'].keys())}")
    
    # Save sample network
    print("\nSaving sample network...")
    network.save_to_json("data/sample_network.json")
    print("Sample network saved to data/sample_network.json")