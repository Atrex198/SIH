"""
Graph Neural Network Models for Railway Traffic Control

This module implements heterogeneous graph neural networks specifically designed
for railway traffic control systems. It handles different node types (trains, 
stations, track segments) and their complex relationships.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GATConv, Linear, global_mean_pool
from torch_geometric.data import HeteroData
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from dataclasses import dataclass
from enum import Enum

# Import our railway models
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from .railway_network import RailwayNetwork, Train, Station, TrackSegment, TrainType


class NodeType(Enum):
    """Define different node types in the railway heterogeneous graph"""
    TRAIN = "train"
    STATION = "station" 
    TRACK = "track_segment"
    JUNCTION = "junction"


class EdgeType(Enum):
    """Define different edge types in the railway graph"""
    TRAIN_ON_TRACK = ("train", "on", "track_segment")
    TRAIN_AT_STATION = ("train", "at", "station")
    TRACK_CONNECTS = ("track_segment", "connects", "track_segment")
    TRACK_TO_STATION = ("track_segment", "leads_to", "station")
    STATION_TO_TRACK = ("station", "connects_to", "track_segment")
    TRAIN_FOLLOWING = ("train", "follows", "train")


@dataclass
class GraphConfig:
    """Configuration for GNN model architecture"""
    # Node embedding dimensions
    train_embed_dim: int = 64
    station_embed_dim: int = 48
    track_embed_dim: int = 32
    junction_embed_dim: int = 24
    
    # Hidden layer dimensions
    hidden_dim: int = 128
    gnn_layers: int = 3
    attention_heads: int = 4
    
    # Output dimensions
    output_dim: int = 64
    
    # Training parameters
    dropout: float = 0.1
    learning_rate: float = 0.001
    
    # Graph attention parameters
    use_attention: bool = True
    edge_dim: int = 16


class RailwayNodeEncoder(nn.Module):
    """
    Encodes different types of railway nodes into embeddings
    """
    
    def __init__(self, config: GraphConfig):
        super().__init__()
        self.config = config
        
        # Train node encoder
        # Features: [position, speed, delay, priority, capacity, type_id]
        self.train_encoder = nn.Sequential(
            nn.Linear(6, config.train_embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.train_embed_dim // 2, config.train_embed_dim)
        )
        
        # Station node encoder  
        # Features: [position, num_platforms, available_platforms, congestion, type_id]
        self.station_encoder = nn.Sequential(
            nn.Linear(5, config.station_embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.station_embed_dim // 2, config.station_embed_dim)
        )
        
        # Track segment encoder
        # Features: [length, capacity, occupancy, speed_limit, condition]
        self.track_encoder = nn.Sequential(
            nn.Linear(5, config.track_embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout), 
            nn.Linear(config.track_embed_dim // 2, config.track_embed_dim)
        )
        
        # Junction encoder
        # Features: [position, num_connections, current_config, congestion]
        self.junction_encoder = nn.Sequential(
            nn.Linear(4, config.junction_embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.junction_embed_dim // 2, config.junction_embed_dim)
        )
    
    def forward(self, node_features: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Encode node features into embeddings
        
        Args:
            node_features: Dict of node type -> feature tensor
            
        Returns:
            Dict of node type -> embedding tensor
        """
        embeddings = {}
        
        if 'train' in node_features:
            embeddings['train'] = self.train_encoder(node_features['train'])
            
        if 'station' in node_features:
            embeddings['station'] = self.station_encoder(node_features['station'])
            
        if 'track_segment' in node_features:
            embeddings['track_segment'] = self.track_encoder(node_features['track_segment'])
            
        if 'junction' in node_features:
            embeddings['junction'] = self.junction_encoder(node_features['junction'])
            
        return embeddings


class RailwayEdgeEncoder(nn.Module):
    """
    Encodes edge features for different relationship types
    """
    
    def __init__(self, config: GraphConfig):
        super().__init__()
        self.config = config
        
        # Different edge encoders for different relationship types
        self.edge_encoders = nn.ModuleDict({
            "on": nn.Linear(2, config.edge_dim),  # [distance, travel_time]
            "at": nn.Linear(3, config.edge_dim),  # [dwell_time, platform_id, boarding_status]
            "connects": nn.Linear(4, config.edge_dim),  # [distance, travel_time, capacity, condition]
            "leads_to": nn.Linear(3, config.edge_dim),  # [distance, arrival_time, platform_assignment]
            "connects_to": nn.Linear(3, config.edge_dim),  # [distance, departure_time, platform_assignment] 
            "follows": nn.Linear(2, config.edge_dim),  # [headway_distance, time_separation]
        })
    
    def forward(self, edge_features: Dict[Tuple[str, str, str], torch.Tensor]) -> Dict[Tuple[str, str, str], torch.Tensor]:
        """
        Encode edge features
        
        Args:
            edge_features: Dict of edge type -> feature tensor
            
        Returns:
            Dict of edge type -> embedding tensor
        """
        embeddings = {}
        
        for edge_type, features in edge_features.items():
            # Extract relationship type from edge_type tuple
            _, relation, _ = edge_type
            
            if relation in self.edge_encoders:
                embeddings[edge_type] = self.edge_encoders[relation](features)
            else:
                # Default encoding for unknown edge types
                embeddings[edge_type] = torch.zeros(features.size(0), self.config.edge_dim)
        
        return embeddings


class HeterogeneousRailwayGNN(nn.Module):
    """
    Heterogeneous Graph Neural Network for Railway Traffic Control
    
    This model processes different types of nodes (trains, stations, tracks)
    and their relationships to learn optimal traffic control policies.
    """
    
    def __init__(self, config: GraphConfig):
        super().__init__()
        self.config = config
        
        # Node and edge encoders
        self.node_encoder = RailwayNodeEncoder(config)
        self.edge_encoder = RailwayEdgeEncoder(config)
        
        # Heterogeneous graph convolution layers
        self.gnn_layers = nn.ModuleList()
        
        for i in range(config.gnn_layers):
            # Define convolution operations for each edge type
            conv_dict = {}
            
            # For first layer, use original embedding dimensions
            # For subsequent layers, use hidden_dim for all
            if i == 0:
                train_dim = config.train_embed_dim
                station_dim = config.station_embed_dim  
                track_dim = config.track_embed_dim
            else:
                train_dim = config.hidden_dim
                station_dim = config.hidden_dim
                track_dim = config.hidden_dim
            
            # Train-Track relationships
            conv_dict[('train', 'on', 'track_segment')] = GATConv(
                (train_dim, track_dim),
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            conv_dict[('track_segment', 'rev_on', 'train')] = GATConv(
                (track_dim, train_dim),
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            # Train-Station relationships
            conv_dict[('train', 'at', 'station')] = GATConv(
                (train_dim, station_dim),
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            conv_dict[('station', 'rev_at', 'train')] = GATConv(
                (station_dim, train_dim),
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            # Track-Track relationships (connections)
            conv_dict[('track_segment', 'connects', 'track_segment')] = GATConv(
                track_dim,
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            # Station-Track relationships
            conv_dict[('station', 'connects_to', 'track_segment')] = GATConv(
                (station_dim, track_dim),
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            conv_dict[('track_segment', 'leads_to', 'station')] = GATConv(
                (track_dim, station_dim),
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            # Train-Train relationships (following)
            conv_dict[('train', 'follows', 'train')] = GATConv(
                train_dim,
                config.hidden_dim // config.attention_heads,
                heads=config.attention_heads,
                edge_dim=config.edge_dim,
                dropout=config.dropout,
                add_self_loops=False
            )
            
            # Create heterogeneous convolution layer
            hetero_conv = HeteroConv(conv_dict, aggr='mean')
            self.gnn_layers.append(hetero_conv)
        
        # Output projection layers for each node type
        self.output_projectors = nn.ModuleDict({
            'train_nodes': nn.Sequential(
                nn.Linear(config.hidden_dim, config.output_dim),
                nn.ReLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.output_dim, config.output_dim)
            ),
            'station_nodes': nn.Sequential(
                nn.Linear(config.hidden_dim, config.output_dim // 2),
                nn.ReLU(),
                nn.Linear(config.output_dim // 2, config.output_dim // 2)
            ),
            'track_segment_nodes': nn.Sequential(
                nn.Linear(config.hidden_dim, config.output_dim // 2),
                nn.ReLU(),
                nn.Linear(config.output_dim // 2, config.output_dim // 2)
            )
        })
        
        # Global graph representation
        self.graph_pooling = nn.Sequential(
            nn.Linear(config.output_dim * 2, config.output_dim),
            nn.ReLU(),
            nn.Linear(config.output_dim, config.output_dim)
        )
    
    def forward(self, hetero_data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the heterogeneous GNN
        
        Args:
            hetero_data: HeteroData object containing node features, edge indices, and edge features
            
        Returns:
            Dict containing embeddings for each node type and global graph embedding
        """
        # Extract node and edge features
        node_features = {node_type: hetero_data[node_type].x for node_type in hetero_data.node_types}
        edge_features = {}
        
        for edge_type in hetero_data.edge_types:
            if hasattr(hetero_data[edge_type], 'edge_attr') and hetero_data[edge_type].edge_attr is not None:
                edge_features[edge_type] = hetero_data[edge_type].edge_attr
        
        # Encode initial node features
        x_dict = self.node_encoder(node_features)
        
        # Encode edge features
        edge_attr_dict = self.edge_encoder(edge_features) if edge_features else {}
        
        # Apply GNN layers
        for i, gnn_layer in enumerate(self.gnn_layers):
            x_dict = gnn_layer(x_dict, hetero_data.edge_index_dict, edge_attr_dict)
            
            # Apply activation and normalization
            for node_type in x_dict:
                x_dict[node_type] = F.relu(x_dict[node_type])
                x_dict[node_type] = F.dropout(x_dict[node_type], p=self.config.dropout, training=self.training)
        
        # Project to output dimensions
        output_dict = {}
        node_type_mapping = {
            'train': 'train_nodes',
            'station': 'station_nodes', 
            'track_segment': 'track_segment_nodes'
        }
        
        for node_type, embeddings in x_dict.items():
            projector_key = node_type_mapping.get(node_type)
            if projector_key and projector_key in self.output_projectors:
                output_dict[node_type] = self.output_projectors[projector_key](embeddings)
        
        # Create global graph representation (simplified)
        if 'train' in output_dict:
            train_global = torch.mean(output_dict['train'], dim=0, keepdim=True)
            output_dict['global'] = self.graph_pooling(
                torch.cat([train_global.squeeze(0), train_global.squeeze(0)])
            ).unsqueeze(0)
        
        return output_dict


class RailwayGraphBuilder:
    """
    Builds heterogeneous graphs from railway network data
    """
    
    def __init__(self, config: GraphConfig):
        self.config = config
    
    def build_hetero_data(self, railway_network: RailwayNetwork) -> HeteroData:
        """
        Convert a RailwayNetwork object into a HeteroData object for GNN processing
        
        Args:
            railway_network: Railway network object containing trains, stations, tracks
            
        Returns:
            HeteroData object ready for GNN processing
        """
        data = HeteroData()
        
        # Build node mappings and features
        self._build_train_nodes(data, railway_network)
        self._build_station_nodes(data, railway_network) 
        self._build_track_nodes(data, railway_network)
        
        # Build edges
        self._build_train_track_edges(data, railway_network)
        self._build_train_station_edges(data, railway_network)
        self._build_track_connections(data, railway_network)
        self._build_station_track_connections(data, railway_network)
        self._build_train_following_edges(data, railway_network)
        
        return data
    
    def _build_train_nodes(self, data: HeteroData, network: RailwayNetwork):
        """Build train node features"""
        train_features = []
        self.train_id_mapping = {}
        
        for idx, (train_id, train) in enumerate(network.trains.items()):
            self.train_id_mapping[train_id] = idx
            
            # Train features: [position, speed, delay, priority, length_ratio, type_id]
            features = [
                train.current_position / 1000.0,  # Normalize position (km)
                train.speed / 120.0,              # Normalize current speed (max 120 km/h)
                min(train.delay / 60.0, 5.0),     # Normalize delay (cap at 5 hours)
                train.get_priority_score() / 100.0, # Normalize priority (0-1)
                train.length / 1000.0,            # Normalize length (convert m to km)
                # Type encoding - handle missing types gracefully
                (list(TrainType).index(train.train_type) / len(TrainType) 
                 if train.train_type in TrainType else 0.0)
            ]
            train_features.append(features)
        
        data['train'].x = torch.tensor(train_features, dtype=torch.float)
        data['train'].num_nodes = len(train_features)
    
    def _build_station_nodes(self, data: HeteroData, network: RailwayNetwork):
        """Build station node features"""
        station_features = []
        self.station_id_mapping = {}
        
        for idx, (station_id, station) in enumerate(network.stations.items()):
            self.station_id_mapping[station_id] = idx
            
            # Station features: [position, num_platforms, available_platforms, congestion, type_id]
            available_platforms = len(station.get_available_platforms())
            congestion = 1.0 - (available_platforms / max(station.num_platforms, 1))
            
            features = [
                station.position / 1000.0,        # Normalize position
                station.num_platforms / 10.0,     # Normalize platform count
                available_platforms / 10.0,       # Available platforms
                congestion,                       # Congestion level
                0.5  # Station type (can be extended for different types)
            ]
            station_features.append(features)
        
        data['station'].x = torch.tensor(station_features, dtype=torch.float)
        data['station'].num_nodes = len(station_features)
    
    def _build_track_nodes(self, data: HeteroData, network: RailwayNetwork):
        """Build track segment node features"""
        track_features = []
        self.track_id_mapping = {}
        
        for idx, (track_id, track) in enumerate(network.track_segments.items()):
            self.track_id_mapping[track_id] = idx
            
            # Track features: [length, occupancy, speed_limit, gradient, single_line]
            occupancy = 1.0 if track.is_occupied else 0.0
            signal_encoding = {"GREEN": 0.0, "YELLOW": 0.5, "RED": 1.0}
            
            features = [
                track.length / 50.0,              # Normalize length (max 50km)
                occupancy,                        # Binary occupancy
                track.max_speed / 160.0,          # Normalize speed limit
                abs(track.gradient) / 5.0,        # Normalize gradient (max 5%)
                float(track.is_single_line)       # Single/double line indicator
            ]
            track_features.append(features)
        
        data['track_segment'].x = torch.tensor(track_features, dtype=torch.float)
        data['track_segment'].num_nodes = len(track_features)
    
    def _build_train_track_edges(self, data: HeteroData, network: RailwayNetwork):
        """Build edges between trains and tracks they are on"""
        edges = []
        edge_features = []
        
        # For now, we'll assign trains to tracks based on their position
        # This is a simplified approach - in reality, trains would have explicit track assignments
        for train_id, train in network.trains.items():
            # Find which track segment contains this train based on position
            for track_id, track in network.track_segments.items():
                if track.start_position <= train.current_position <= track.end_position:
                    train_idx = self.train_id_mapping[train_id]
                    track_idx = self.track_id_mapping[track_id]
                    
                    edges.append([train_idx, track_idx])
                    
                    # Edge features: [position_ratio, speed_ratio]
                    position_ratio = (train.current_position - track.start_position) / max(track.length, 1)
                    speed_ratio = train.speed / max(track.max_speed, 1)
                    
                    edge_features.append([
                        min(position_ratio, 1.0),  # Normalize position on track
                        min(speed_ratio, 1.0)      # Normalize speed ratio
                    ])
                    break  # Train can only be on one track
        
        if edges:
            data[('train', 'on', 'track_segment')].edge_index = torch.tensor(edges, dtype=torch.long).t()
            data[('train', 'on', 'track_segment')].edge_attr = torch.tensor(edge_features, dtype=torch.float)
            
            # Add reverse edges
            reverse_edges = [[edge[1], edge[0]] for edge in edges]
            data[('track_segment', 'rev_on', 'train')].edge_index = torch.tensor(reverse_edges, dtype=torch.long).t()
            data[('track_segment', 'rev_on', 'train')].edge_attr = torch.tensor(edge_features, dtype=torch.float)
    
    def _build_train_station_edges(self, data: HeteroData, network: RailwayNetwork):
        """Build edges between trains and stations they are at"""
        edges = []
        edge_features = []
        
        for train_id, train in network.trains.items():
            # Check if train is at any station (within 1km)
            for station_id, station in network.stations.items():
                distance = abs(train.current_position - station.position)
                if distance <= 1.0:  # Train is at station
                    train_idx = self.train_id_mapping[train_id]
                    station_idx = self.station_id_mapping[station_id]
                    
                    edges.append([train_idx, station_idx])
                    
                    # Edge features: [dwell_time, platform_id, boarding_status]
                    dwell_time = 0.5  # Assume 30 minutes max dwell
                    platform_id = 0.5  # Simplified platform assignment
                    boarding_status = 0.3  # Assume 30% boarding completion
                    
                    edge_features.append([dwell_time, platform_id, boarding_status])
        
        if edges:
            data[('train', 'at', 'station')].edge_index = torch.tensor(edges, dtype=torch.long).t()
            data[('train', 'at', 'station')].edge_attr = torch.tensor(edge_features, dtype=torch.float)
            
            # Add reverse edges
            reverse_edges = [[edge[1], edge[0]] for edge in edges]
            data[('station', 'rev_at', 'train')].edge_index = torch.tensor(reverse_edges, dtype=torch.long).t()
            data[('station', 'rev_at', 'train')].edge_attr = torch.tensor(edge_features, dtype=torch.float)
    
    def _build_track_connections(self, data: HeteroData, network: RailwayNetwork):
        """Build connections between track segments"""
        edges = []
        edge_features = []
        
        # Simple connection logic - connect adjacent tracks based on position
        track_ids = list(network.track_segments.keys())
        
        for i, track1_id in enumerate(track_ids):
            for j, track2_id in enumerate(track_ids):
                if i != j:  # Different tracks
                    track1 = network.track_segments[track1_id]
                    track2 = network.track_segments[track2_id]
                    
                    # Check if tracks are adjacent (end of one connects to start of another)
                    connection_distance = abs(track1.end_position - track2.start_position)
                    
                    if connection_distance < 1.0:  # Within 1km - consider connected
                        track1_idx = self.track_id_mapping[track1_id]
                        track2_idx = self.track_id_mapping[track2_id]
                        
                        edges.append([track1_idx, track2_idx])
                        
                        # Edge features: [connection_distance, speed_compatibility, gradient_diff, connection_quality]
                        speed_compatibility = min(track1.max_speed, track2.max_speed) / max(track1.max_speed, track2.max_speed)
                        gradient_diff = abs(track1.gradient - track2.gradient) / 5.0  # Normalize by max 5%
                        
                        edge_features.append([
                            connection_distance,          # Direct distance
                            speed_compatibility,          # Speed match (0-1)
                            min(gradient_diff, 1.0),     # Gradient difference
                            0.9                           # Connection quality (assume good)
                        ])
        
        if edges:
            data[('track_segment', 'connects', 'track_segment')].edge_index = torch.tensor(edges, dtype=torch.long).t()
            data[('track_segment', 'connects', 'track_segment')].edge_attr = torch.tensor(edge_features, dtype=torch.float)
    
    def _build_station_track_connections(self, data: HeteroData, network: RailwayNetwork):
        """Build connections between stations and tracks"""
        station_to_track_edges = []
        track_to_station_edges = []
        st_edge_features = []
        ts_edge_features = []
        
        for station_id, station in network.stations.items():
            for track_id, track in network.track_segments.items():
                # Check if track starts or ends near this station (within 1km)
                station_pos = station.position
                start_distance = abs(track.start_position - station_pos)
                end_distance = abs(track.end_position - station_pos)
                
                if start_distance <= 1.0 or end_distance <= 1.0:  # Track connects to station
                    station_idx = self.station_id_mapping[station_id]
                    track_idx = self.track_id_mapping[track_id]
                    
                    # Station to track
                    station_to_track_edges.append([station_idx, track_idx])
                    connection_distance = min(start_distance, end_distance)
                    platform_utilization = len(station.get_available_platforms()) / max(station.num_platforms, 1)
                    st_edge_features.append([
                        connection_distance,     # Distance to track
                        platform_utilization,   # Available platform ratio
                        station.dwell_time_avg / 30.0  # Normalized dwell time
                    ])
                    
                    # Track to station
                    track_to_station_edges.append([track_idx, station_idx])
                    ts_edge_features.append([
                        connection_distance,     # Distance from track
                        platform_utilization,   # Available platform ratio  
                        station.dwell_time_avg / 30.0  # Normalized dwell time
                    ])
        
        if station_to_track_edges:
            data[('station', 'connects_to', 'track_segment')].edge_index = torch.tensor(station_to_track_edges, dtype=torch.long).t()
            data[('station', 'connects_to', 'track_segment')].edge_attr = torch.tensor(st_edge_features, dtype=torch.float)
        
        if track_to_station_edges:
            data[('track_segment', 'leads_to', 'station')].edge_index = torch.tensor(track_to_station_edges, dtype=torch.long).t()
            data[('track_segment', 'leads_to', 'station')].edge_attr = torch.tensor(ts_edge_features, dtype=torch.float)
    
    def _build_train_following_edges(self, data: HeteroData, network: RailwayNetwork):
        """Build following relationships between trains based on position"""
        edges = []
        edge_features = []
        
        # Create list of trains sorted by position
        trains_list = [(train_id, train) for train_id, train in network.trains.items()]
        trains_list.sort(key=lambda x: x[1].current_position)
        
        # Create following relationships based on proximity
        for i in range(len(trains_list) - 1):
            following_train_id, following_train = trains_list[i]
            leading_train_id, leading_train = trains_list[i + 1]
            
            # Check if trains are close enough to be considered in following relationship
            headway_distance = leading_train.current_position - following_train.current_position
            
            if 0 < headway_distance <= 20.0:  # Within 20km following distance
                following_idx = self.train_id_mapping[following_train_id]
                leading_idx = self.train_id_mapping[leading_train_id]
                
                edges.append([following_idx, leading_idx])
                
                # Edge features: [headway_distance, speed_difference]
                speed_diff = abs(leading_train.speed - following_train.speed) / 120.0  # Normalize by max speed
                
                edge_features.append([
                    min(headway_distance / 20.0, 1.0),  # Normalize distance (0-1)
                    min(speed_diff, 1.0)                # Normalize speed difference
                ])
        
        if edges:
            data[('train', 'follows', 'train')].edge_index = torch.tensor(edges, dtype=torch.long).t()
            data[('train', 'follows', 'train')].edge_attr = torch.tensor(edge_features, dtype=torch.float)


if __name__ == "__main__":
    # Test the GNN implementation
    from models.data_loader import DataLoader
    
    print("Testing Railway GNN Implementation")
    print("=" * 35)
    
    # Load test network
    loader = DataLoader()
    network = loader.load_complete_network()
    
    # Create GNN configuration
    config = GraphConfig(
        train_embed_dim=64,
        station_embed_dim=48, 
        track_embed_dim=32,
        hidden_dim=128,
        gnn_layers=3,
        attention_heads=4,
        output_dim=64
    )
    
    # Build heterogeneous graph
    graph_builder = RailwayGraphBuilder(config)
    hetero_data = graph_builder.build_hetero_data(network)
    
    print(f"✓ Created heterogeneous graph:")
    print(f"  - Node types: {list(hetero_data.node_types)}")
    print(f"  - Edge types: {list(hetero_data.edge_types)}")
    print(f"  - Train nodes: {hetero_data['train'].num_nodes}")
    print(f"  - Station nodes: {hetero_data['station'].num_nodes}")
    print(f"  - Track nodes: {hetero_data['track_segment'].num_nodes}")
    
    # Create and test GNN model
    model = HeterogeneousRailwayGNN(config)
    print(f"✓ Created GNN model with {sum(p.numel() for p in model.parameters())} parameters")
    
    # Forward pass
    with torch.no_grad():
        output = model(hetero_data)
    
    print(f"✓ Forward pass successful:")
    for node_type, embedding in output.items():
        print(f"  - {node_type}: {embedding.shape}")
    
    print("✓ Railway GNN implementation test completed!")