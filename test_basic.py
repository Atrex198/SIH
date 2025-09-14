#!/usr/bin/env python3
"""
Simple test script to verify data model structure without dependencies
"""

import sys
import json
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

def test_data_models():
    """Test basic data model functionality"""
    
    print("Testing AI Train Traffic Control Data Models")
    print("=" * 50)
    
    # Test basic imports without heavy dependencies
    try:
        from src.models.railway_network import TrainType, NodeType, EdgeType
        print("✓ Enums imported successfully")
        
        # Test enum values
        print(f"Train types available: {[t.value for t in TrainType]}")
        print(f"Node types: {[n.value for n in NodeType]}")
        print(f"Edge types: {[e.value for e in EdgeType]}")
        
    except ImportError as e:
        print(f"✗ Import error (expected without dependencies): {e}")
        return False
    
    # Test configuration loading
    try:
        from src.config import load_config
        config = load_config()
        print("✓ Configuration loaded successfully")
        print(f"Railway config: {config.get('railway', {})}")
        
    except Exception as e:
        print(f"✗ Config error: {e}")
        return False
    
    print("\n✓ Data model structure test passed!")
    print("\nNext steps:")
    print("1. Install dependencies: pip3 install -r requirements.txt")
    print("2. Run full data model tests")
    print("3. Generate sample datasets")
    
    return True

if __name__ == "__main__":
    success = test_data_models()
    sys.exit(0 if success else 1)