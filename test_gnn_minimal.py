#!/usr/bin/env python3
"""
Minimal test to isolate the GNN instantiation issue
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

import torch
from models.railway_gnn import GraphConfig, HeterogeneousRailwayGNN


def minimal_gnn_test():
    """Test just the GNN instantiation"""
    print("Minimal GNN Instantiation Test")
    print("=" * 30)
    
    try:
        config = GraphConfig(
            train_embed_dim=64,
            station_embed_dim=48,
            track_embed_dim=32,
            hidden_dim=128,
            gnn_layers=1,
            attention_heads=4,
            output_dim=64
        )
        print("✓ Config created")
        
        model = HeterogeneousRailwayGNN(config)
        print("✓ Model instantiated")
        print(f"✓ Model parameters: {sum(p.numel() for p in model.parameters())}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = minimal_gnn_test()
    if success:
        print("\n🎉 GNN instantiation successful!")
    else:
        print("\n❌ GNN instantiation failed")
        sys.exit(1)