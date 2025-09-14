# AI-Powered Train Traffic Control System

An intelligent decision support system for maximizing railway section throughput using a hybrid AI-Operations Research approach.

## Project Structure

```
ai-train-traffic-control/
├── data/
│   ├── raw/                 # Original railway data (timetables, track layouts)
│   └── processed/           # Cleaned and preprocessed data
├── src/
│   ├── models/             # AI models (GNN, RL agents)
│   ├── simulation/         # Railway simulation environment
│   ├── optimization/       # OR constraint validation
│   └── web_interface/      # Control dashboard
├── tests/                  # Unit and integration tests
├── docs/                   # Documentation and step guides
├── configs/                # Configuration files
├── logs/                   # Training and system logs
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## Architecture Overview

The system implements a three-layer hybrid intelligence framework:

1. **Layer 1: State Representation (GNN)** - Graph Neural Network for processing railway network state
2. **Layer 2: Policy Generation (RL)** - Deep Reinforcement Learning for strategic decisions
3. **Layer 3: Validation & Execution (OR)** - Operations Research for constraint validation

## Quick Start

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Set up SUMO simulator (follow installation guide in docs/)

3. Run the system:
```bash
python src/main.py
```

## Development Progress

- [x] Project structure setup
- [ ] Railway network data models
- [ ] Simulation environment
- [ ] Graph Neural Network
- [ ] Reinforcement Learning agent
- [ ] OR validation module
- [ ] Web interface
- [ ] Integration and testing

## Dataset Requirements

The system requires:
- Railway network topology data
- Train timetables and schedules
- Historical delay and disruption data
- Traffic patterns and priorities

See `docs/data_requirements.md` for detailed specifications.

## Contributors

Smart India Hackathon 2025 Team