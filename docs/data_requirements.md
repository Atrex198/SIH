# Railway Dataset Requirements and Sources

## Essential Datasets

### 1. Railway Network Topology Data

**Required Fields:**
- Station information (ID, name, coordinates, platforms)
- Track segment data (start/end points, speed limits, gradients)
- Junction and signal locations
- Platform lengths and capacities
- Electrification status

**Sources:**
- **OpenRailwayMap**: https://www.openrailwaymap.org/
  - Free, crowd-sourced railway infrastructure data
  - Global coverage including Indian Railways
  - Available in OSM format

- **Indian Railways Data Portal**: https://data.gov.in/catalog/indian-railways
  - Official government data
  - Station master data
  - Network statistics

### 2. Train Schedule and Timetable Data

**Required Fields:**
- Train numbers and names
- Train types/categories (Rajdhani, Express, Freight, etc.)
- Scheduled arrival/departure times
- Route information (station sequence)
- Speed restrictions and priorities

**Sources:**
- **IRCTC Website**: Public timetables
- **Trainman API**: https://trainman.in/
- **Railway Time Table Books**: Official publications
- **Indian Rail Info**: https://indiarailinfo.com/

### 3. Historical Operations Data

**Required Fields:**
- Delay patterns by route and time
- Cancellation frequencies
- Traffic volume data
- Disruption causes and durations
- Seasonal variations

**Sources:**
- **Ministry of Railways Annual Reports**
- **NITI Aayog Transport Statistics**
- **Research Papers**: Academic datasets
- **Railway Board Bulletins**

## Recommended Sample Datasets

### For Development and Testing:

1. **SUMO Railway Examples**
   - Location: SUMO installation `/data/` directory
   - Pre-built railway scenarios
   - Includes traffic patterns

2. **Academic Benchmarks**
   - **Railway Optimization Research Group datasets**
   - **ROADEF Challenge instances**
   - **OR-Library railway problems**

3. **Synthetic Data Generation**
   - Create simplified networks for specific testing
   - Use data_loader.py sample generation functions
   - Scale complexity gradually

## Data Collection Strategy

### Phase 1: Development (Use synthetic data)
- Generate sample networks using our DataLoader class
- Focus on 50-100km sections with 3-5 stations
- Mixed train types (passenger, freight, express)

### Phase 2: Validation (Use real data subsets)
- Single route section (e.g., Mumbai-Pune corridor)
- Historical timetables and delay data
- Validate against known operational patterns

### Phase 3: Production (Full dataset integration)
- Complete network topology
- Real-time data feeds (when available)
- Integration with Railway Management Systems

## Dataset Preparation Checklist

- [ ] Station master data (coordinates, platforms, facilities)
- [ ] Track topology (connections, speed limits, signals)
- [ ] Train schedules (timetables by train type)
- [ ] Historical delay/disruption data
- [ ] Traffic patterns (peak hours, seasonal variations)
- [ ] Safety rules and operational constraints
- [ ] Priority hierarchies for different train types

## Data Quality Requirements

1. **Completeness**: All essential fields populated
2. **Accuracy**: Verified against official sources  
3. **Consistency**: Standardized formats and units
4. **Currency**: Recent data reflecting current operations
5. **Granularity**: Sufficient detail for optimization

## Legal and Ethical Considerations

- Ensure data usage complies with Indian Railways policies
- Respect intellectual property rights
- Use publicly available or properly licensed data
- Consider data privacy for operational information
- Cite all data sources appropriately

## Implementation Notes

The `DataLoader` class in `src/models/data_loader.py` provides:
- CSV loading functions for each data type
- Sample data generation for testing
- Data validation and preprocessing
- Network topology auto-connection

Start with generated sample data, then progressively integrate real datasets as they become available.