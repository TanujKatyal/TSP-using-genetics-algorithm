# 🌍 Multi-Objective Traveling Salesman Problem Solver

An advanced TSP solver that optimizes routes based on multiple real-world objectives: distance, traffic, safety, and cost.

## Features

- **Multi-Objective Optimization**: Balances four competing objectives with customizable weights
- **Three Algorithm Modes**: Serial, Parallel-Isolated, and Parallel-Migrating genetic algorithms
- **Interactive Visualization**: Real-time metrics, Pareto fronts, and route heatmaps
- **Scalable Performance**: Auto-adjusts parameters based on problem size
- **Data Flexibility**: Upload files or paste data directly

## Installation

```bash
pip install streamlit pandas matplotlib plotly numpy
```

## Data Format

Input files should follow this format:

```
# CityID X Y TrafficIndex SafetyScore CostFactor
1 245.3 678.9 5.2 7.8 4.1
2 891.2 123.4 3.7 8.9 5.6
```

**Column Descriptions:**
- `CityID`: Unique city identifier
- `X, Y`: 2D coordinates
- `TrafficIndex`: 0-10 (0=free flow, 10=heavy congestion)
- `SafetyScore`: 0-10 (0=dangerous, 10=very safe)
- `CostFactor`: 0-10 (0=cheap, 10=expensive)

## Usage

### Running the Application

```bash
streamlit run app.py
```

### Quick Start

1. **Generate Sample Data**: Click "Generate Sample Dataset" in the sidebar
2. **Adjust Parameters**: Configure population size, mutation rate, and objective weights
3. **Run Solver**: Click "🚀 Run Multi-Objective Solver"
4. **Analyze Results**: Explore visualizations and download detailed route data

### Parameter Guidelines

| Dataset Size | Population | Generations | Mutation Rate |
|-------------|-----------|-------------|---------------|
| < 100 cities | 1000 | 100 | 0.10 |
| 100-150 cities | 1500 | 200 | 0.12 |
| 150+ cities | 2000 | 300 | 0.15 |

## Objective Weights

Customize the importance of each objective:

- **Distance Weight**: Physical travel distance (default: 1.0)
- **Traffic Weight**: Congestion impact (default: 0.3)
- **Safety Weight**: Route safety (default: 0.2)
- **Cost Weight**: Travel expenses (default: 0.2)

Higher weights prioritize that objective in the final solution.

## Algorithm Comparison

### Serial
- Single-threaded execution
- Baseline for performance comparison
- Best for small datasets (< 50 cities)

### Parallel-Isolated
- Multiple independent populations
- No information sharing between workers
- Good balance of speed and exploration

### Parallel-Migrating
- Multiple populations with periodic migration
- Best solutions shared between workers
- Often produces highest quality results
- Ideal for large, complex problems

## Output Files

### Route Details CSV
Contains segment-by-segment information:
- From/To cities
- Distance per segment
- Average traffic, safety, and cost scores

## Performance Optimization

For large datasets (150+ cities):
- Increase population size to 2000+
- Extend generations to 300+
- Slightly increase mutation rate to 0.15
- Use Parallel-Migrating mode
- Adjust worker count based on CPU cores

## Visualization Types

1. **Multi-Objective Metrics**: Evolution of all objectives over generations
2. **Pareto Front**: Trade-offs between solutions
3. **Route Maps**: Visual tour with city connections
4. **Metrics Heatmap**: Color-coded display of city attributes

## Troubleshooting

**Issue**: "Need at least 2 cities"
- Ensure data file has valid city entries
- Check for parsing errors in console

**Issue**: Slow performance
- Reduce population size or generations
- Use smaller dataset for testing
- Check CPU utilization

**Issue**: Poor solution quality
- Increase generations
- Adjust objective weights
- Try Parallel-Migrating mode

## Technical Details

### Genetic Algorithm Components
- **Selection**: Tournament selection (default size: 5)
- **Crossover**: Order crossover (preserves city sequences)
- **Mutation**: Swap mutation
- **Elitism**: Top 1-5% preserved each generation

### Fitness Function
```
fitness = w_d × distance + 
          w_t × traffic × 100 + 
          w_s × (10 - safety) × 100 + 
          w_c × cost × 100
```

Where safety is inverted (10 - score) to convert maximization to minimization.

## Example Workflow

```python
# Generate sample data
# 50 cities with random attributes

# Configure parameters
Population: 1000
Generations: 100
Mutation: 0.1
Crossover: 0.85

# Set weights
Distance: 1.0
Traffic: 0.5
Safety: 0.3
Cost: 0.2

# Run and compare all three modes
# Analyze Pareto front for best solution
# Download route details for implementation
```

## Contributing

Suggestions for improvements:
- Additional objectives (time windows, fuel efficiency)
- More crossover/mutation operators
- Adaptive parameter tuning
- 3D visualization support

## License

Open source - use freely for research and commercial applications.

## Citation

If you use this solver in research, please cite:
```
Multi-Objective TSP Solver with Parallel Genetic Algorithms
Anthropic Claude, 2025
```

## Support

For issues or questions, refer to the inline documentation or experiment with different parameter combinations using the sample dataset.
