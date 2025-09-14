#!/usr/bin/env python3
"""
Main entry point for the AI-Powered Train Traffic Control System
"""

import logging
import sys
from pathlib import Path

# Add src to Python path
sys.path.append(str(Path(__file__).parent / "src"))

from src.config import load_config
from src.simulation.railway_env import RailwayEnvironment
from src.models.hybrid_controller import HybridController
from src.web_interface.app import create_app

def setup_logging():
    """Configure logging for the application"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/system.log'),
            logging.StreamHandler(sys.stdout)
        ]
    )

def main():
    """Main application entry point"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    logger.info("Starting AI-Powered Train Traffic Control System")
    
    # Load configuration
    config = load_config()
    
    # Initialize components
    railway_env = RailwayEnvironment(config)
    controller = HybridController(config)
    
    # Start web interface
    app = create_app(railway_env, controller)
    
    logger.info("System ready - starting web interface")
    app.run(host='0.0.0.0', port=5000, debug=True)

if __name__ == "__main__":
    main()