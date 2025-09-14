#!/usr/bin/env python3
"""
Test script for railway network data models
"""

import sys
import os
from pathlib import Path

# Add src to Python path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def test_data_models():
    """Test the data models functionality"""
    print("Testing AI Train Traffic Control Data Models")
    print("=" * 50)
    
    try:
        # Test basic imports
        from models.railway_network import TrainType, NodeType, EdgeType
        print("✓ Enums imported successfully")
        
        # Test data loader
        from models.data_loader import DataLoader
        print("✓ DataLoader imported successfully")
        
        # Create sample datasets
        loader = DataLoader()
        files = loader.create_sample_dataset()
        print("✓ Sample datasets created")
        
        # Load complete network
        network = loader.load_complete_network()
        print(f"✓ Network loaded: {len(network.trains)} trains, {len(network.stations)} stations, {len(network.track_segments)} tracks")
        
        # Test HeteroData conversion
        hetero_data = network.get_hetero_data()
        print(f"✓ HeteroData created with keys: {list(hetero_data.keys())}")
        
        # Test network state
        state = network.get_network_state()
        print("✓ Network state extracted successfully")
        
        # Test conflicts detection
        conflicts = network.get_conflicts()
        print(f"✓ Conflict detection working, found {len(conflicts)} conflicts")
        
        # Save network
        network.save_to_json("data/processed/test_network.json")
        print("✓ Network saved to JSON")
        
        print("\n" + "=" * 50)
        print("SUCCESS: All data model tests passed!")
        print("\nNetwork Summary:")
        print(f"- Trains: {list(network.trains.keys())}")
        print(f"- Stations: {list(network.stations.keys())}")
        print(f"- Track segments: {list(network.track_segments.keys())}")
        
        return True
        
    except Exception as e:
        print(f"✗ ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_data_models()
    sys.exit(0 if success else 1)