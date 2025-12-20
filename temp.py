import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
from multiprocessing import Pool, cpu_count, Manager
import random
import math
import time
import copy
import tempfile
import os
import numpy as np

# --- Enhanced Backend with Multi-Objective Optimization ---

def load_cities_from_content(content):
    """Load cities with multiple attributes: coordinates, traffic, safety, cost"""
    cities = []
    for line_num, line in enumerate(content.strip().splitlines(), 1):
        line = line.strip()
        if line and not line.startswith('#'):
            try:
                parts = line.split()
                if len(parts) < 6:
                    print(f"Warning: Line {line_num} has insufficient columns: {line}")
                    continue
                cities.append({
                    'id': parts[0],
                    'x': float(parts[1]),
                    'y': float(parts[2]),
                    'traffic_index': float(parts[3]),  # 0-10, lower is better
                    'safety_score': float(parts[4]),    # 0-10, higher is better
                    'cost_factor': float(parts[5])      # 0-10, lower is better
                })
            except (ValueError, IndexError) as e:
                print(f"Warning: Line {line_num} parse error ({e}): {line}")
                continue
    return cities

def calculate_multi_objective_fitness(tour, weights):
    """
    Calculate fitness based on multiple objectives:
    - Distance (minimize)
    - Traffic (minimize) 
    - Safety (maximize - converted to minimize)
    - Cost (minimize)
    """
    if len(tour) <= 1:
        return float('inf'), {}, []
    
    total_distance = 0
    total_traffic = 0
    total_safety = 0  # Will be inverted
    total_cost = 0
    segment_details = []
    
    n = len(tour)
    for i in range(n):
        cityA = tour[i]
        cityB = tour[(i + 1) % n]
        
        # Calculate Euclidean distance
        distance = math.hypot(cityB['x'] - cityA['x'], cityB['y'] - cityA['y'])
        
        # Average metrics for the segment
        avg_traffic = (cityA['traffic_index'] + cityB['traffic_index']) / 2
        avg_safety = (cityA['safety_score'] + cityB['safety_score']) / 2
        avg_cost = (cityA['cost_factor'] + cityB['cost_factor']) / 2
        
        total_distance += distance
        total_traffic += avg_traffic * distance  # Traffic weighted by distance
        total_safety += avg_safety * distance    # Safety weighted by distance
        total_cost += avg_cost * distance        # Cost weighted by distance
        
        segment_details.append({
            'from': cityA['id'],
            'to': cityB['id'],
            'distance': distance,
            'traffic': avg_traffic,
            'safety': avg_safety,
            'cost': avg_cost
        })
    
    # Normalize metrics
    total_traffic = total_traffic / total_distance if total_distance > 0 else 0
    total_safety = total_safety / total_distance if total_distance > 0 else 0
    total_cost = total_cost / total_distance if total_distance > 0 else 0
    
    # Multi-objective fitness (weighted sum)
    # Safety is inverted (10 - safety) to minimize
    fitness = (weights['distance'] * total_distance + 
               weights['traffic'] * total_traffic * 100 +  # Scale up
               weights['safety'] * (10 - total_safety) * 100 +  # Invert and scale
               weights['cost'] * total_cost * 100)  # Scale up
    
    metrics = {
        'distance': total_distance,
        'traffic': total_traffic,
        'safety': total_safety,
        'cost': total_cost,
        'fitness': fitness
    }
    
    return fitness, metrics, segment_details

def initialize_population(cities, size, weights):
    """Initialize population with multi-objective fitness"""
    population = []
    for _ in range(size):
        shuffled_cities = copy.deepcopy(cities)
        random.shuffle(shuffled_cities)
        fitness, metrics, _ = calculate_multi_objective_fitness(shuffled_cities, weights)
        population.append({
            'fitness': fitness,
            'tour': shuffled_cities,
            'metrics': metrics
        })
    return sorted(population, key=lambda x: x['fitness'])

def tournament_selection(population, tournament_size):
    """Tournament selection based on fitness"""
    return min(random.sample(population, tournament_size), key=lambda x: x['fitness'])

def order_crossover(parent1, parent2, point):
    """Order crossover for TSP"""
    len_tour = len(parent1)
    child = parent1[:point]
    remaining = [c for c in parent1 if c not in child]
    j = point
    for _ in range(len(remaining)):
        while parent2[j % len_tour] in child:
            j += 1
        child.append(parent2[j % len_tour])
        j += 1
    return child

def genetic_algorithm(population, tournament_size, mutation_rate, crossover_rate,
                      target, max_generations, weights, mode='isolated', 
                      shared_best=None, process_id=None):
    """Enhanced GA with multi-objective optimization"""
    if len(population[0]['tour']) < 2:
        raise ValueError(f"Need at least 2 cities")
    
    len_cities = len(population[0]['tour'])
    MIGRATION_INTERVAL = 3  # More frequent migration
    MIGRANT_SIZE = max(10, len(population)//10)  # More migrants
    ELITE_SIZE = max(5, len(population)//50)  # More elites for larger problems
    gen_number = 0
    
    history = {
        'fitness': [],
        'distance': [],
        'traffic': [],
        'safety': [],
        'cost': []
    }
    
    population.sort(key=lambda x: x['fitness'])
    
    while gen_number < max_generations:
        # Elitism: Keep top performers (scale with problem size)
        new_population = [copy.deepcopy(ind) for ind in population[:ELITE_SIZE]]
        
        num_offspring_pairs = (len(population) - len(new_population)) // 2
        
        for _ in range(num_offspring_pairs):
            parent1 = tournament_selection(population, tournament_size)
            parent2 = tournament_selection(population, tournament_size)
            point = random.randint(1, len_cities - 1)
            
            if random.random() < crossover_rate:
                child1_tour = order_crossover(parent1['tour'], parent2['tour'], point)
                child2_tour = order_crossover(parent2['tour'], parent1['tour'], point)
            else:
                child1_tour = copy.deepcopy(random.choice(population)['tour'])
                child2_tour = copy.deepcopy(random.choice(population)['tour'])
            
            # Mutation
            if random.random() < mutation_rate and len(child1_tour) >= 2:
                i, j = random.sample(range(len(child1_tour)), 2)
                child1_tour[i], child1_tour[j] = child1_tour[j], child1_tour[i]
            if random.random() < mutation_rate and len(child2_tour) >= 2:
                i, j = random.sample(range(len(child2_tour)), 2)
                child2_tour[i], child2_tour[j] = child2_tour[j], child2_tour[i]
            
            # Calculate fitness for children
            fitness1, metrics1, _ = calculate_multi_objective_fitness(child1_tour, weights)
            fitness2, metrics2, _ = calculate_multi_objective_fitness(child2_tour, weights)
            
            new_population.append({'fitness': fitness1, 'tour': child1_tour, 'metrics': metrics1})
            new_population.append({'fitness': fitness2, 'tour': child2_tour, 'metrics': metrics2})
        
        population = sorted(new_population, key=lambda x: x['fitness'])[:len(population)]
        
        # Record history
        best = population[0]
        history['fitness'].append(best['fitness'])
        history['distance'].append(best['metrics']['distance'])
        history['traffic'].append(best['metrics']['traffic'])
        history['safety'].append(best['metrics']['safety'])
        history['cost'].append(best['metrics']['cost'])
        
        # Migration
        if mode == 'migrating' and shared_best is not None and process_id is not None:
            shared_best[process_id] = copy.deepcopy(population[0])
            if gen_number % MIGRATION_INTERVAL == 0:
                migrants = []
                for pid, sol in list(shared_best.items()):
                    if pid != process_id:
                        migrants.append(copy.deepcopy(sol))
                if migrants:
                    random.shuffle(migrants)
                    num_to_migrate = min(MIGRANT_SIZE, len(migrants))
                    population[-num_to_migrate:] = migrants[:num_to_migrate]
                    population.sort(key=lambda x: x['fitness'])
        
        if best['fitness'] < target:
            break
        gen_number += 1
    
    return population[0], gen_number, history

def parallel_execution(cities, pop_size, tournament_size, mutation_rate, crossover_rate,
                       target_fitness, max_generations, weights, mode='isolated'):
    """Parallel execution with multi-objective optimization"""
    len_cities = len(cities)
    if len_cities < 2:
        raise ValueError(f"Need at least 2 cities")
    
    # Adjust worker count based on problem size
    if len_cities >= 150:
        num_workers = min(6, cpu_count())
    elif len_cities >= 100:
        num_workers = min(5, cpu_count())
    else:
        num_workers = min(4, cpu_count())
    
    base = pop_size // num_workers
    sizes = [base] * num_workers
    for i in range(pop_size % num_workers):
        sizes[i] += 1
    
    with Manager() as manager:
        shared_best = manager.dict() if mode == 'migrating' else None
        populations = [initialize_population(cities, size, weights) for size in sizes]
        
        with Pool(processes=num_workers) as pool:
            args = [(pop, tournament_size, mutation_rate, crossover_rate,
                     target_fitness, max_generations, weights, mode, shared_best, i)
                    for i, pop in enumerate(populations)]
            results = pool.starmap(genetic_algorithm, args)
        
        best_solution = min(results, key=lambda x: x[0]['fitness'])
    
    return best_solution, results

def run_multi_objective_tsp(file_content, pop_size=1000, tournament_size=4, 
                            mutation_rate=0.1, crossover_rate=0.8,
                            target_fitness=1000.0, max_generations=100, weights=None):
    """Main runner for multi-objective TSP"""
    if weights is None:
        weights = {'distance': 1.0, 'traffic': 0.3, 'safety': 0.2, 'cost': 0.2}
    
    try:
        cities = load_cities_from_content(file_content)
        if len(cities) < 2:
            raise ValueError(f"Loaded only {len(cities)} cities. Need at least 2.")
        
        # Serial
        start_time = time.time()
        population = initialize_population(cities, pop_size, weights)
        best_solution_serial, _, serial_history = genetic_algorithm(
            population, tournament_size, mutation_rate, crossover_rate,
            target_fitness, max_generations, weights, 'isolated'
        )
        serial_time = time.time() - start_time
        
        # Parallel Isolated
        start_time = time.time()
        best_solution_isolated, results_isolated = parallel_execution(
            cities, pop_size, tournament_size, mutation_rate, crossover_rate,
            target_fitness, max_generations, weights, mode='isolated'
        )
        isolated_time = time.time() - start_time
        
        # Parallel Migrating
        start_time = time.time()
        best_solution_migrating, results_migrating = parallel_execution(
            cities, pop_size, tournament_size, mutation_rate, crossover_rate,
            target_fitness, max_generations, weights, mode='migrating'
        )
        migrating_time = time.time() - start_time
        
        results = {
            'serial': {
                'best_solution': best_solution_serial,
                'time': serial_time,
                'history': serial_history
            },
            'isolated': {
                'best_solution': best_solution_isolated[0],
                'time': isolated_time,
                'results': results_isolated
            },
            'migrating': {
                'best_solution': best_solution_migrating[0],
                'time': migrating_time,
                'results': results_migrating
            },
            'cities': cities,
            'weights': weights
        }
        return results
    except Exception as e:
        raise RuntimeError(f"Multi-objective TSP run failed: {str(e)}")

# --- Enhanced Visualization Functions ---

def plot_multi_objective_metrics(history, title="Multi-Objective Metrics"):
    """Plot all objectives over generations"""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Distance', 'Traffic Index', 'Safety Score', 'Cost Factor')
    )
    
    generations = list(range(len(history['distance'])))
    
    fig.add_trace(go.Scatter(x=generations, y=history['distance'], 
                             name='Distance', mode='lines'), row=1, col=1)
    fig.add_trace(go.Scatter(x=generations, y=history['traffic'], 
                             name='Traffic', mode='lines'), row=1, col=2)
    fig.add_trace(go.Scatter(x=generations, y=history['safety'], 
                             name='Safety', mode='lines'), row=2, col=1)
    fig.add_trace(go.Scatter(x=generations, y=history['cost'], 
                             name='Cost', mode='lines'), row=2, col=2)
    
    fig.update_xaxes(title_text="Generation")
    fig.update_yaxes(title_text="Value")
    fig.update_layout(height=600, title_text=title, showlegend=False)
    
    return fig

def plot_pareto_front(results_list, labels):
    """Plot Pareto front showing trade-offs"""
    fig = go.Figure()
    
    for results, label in zip(results_list, labels):
        fig.add_trace(go.Scatter(
            x=[results['best_solution']['metrics']['distance']],
            y=[results['best_solution']['metrics']['fitness']],
            mode='markers',
            name=label,
            marker=dict(size=15),
            text=[f"Distance: {results['best_solution']['metrics']['distance']:.2f}<br>"
                  f"Traffic: {results['best_solution']['metrics']['traffic']:.2f}<br>"
                  f"Safety: {results['best_solution']['metrics']['safety']:.2f}<br>"
                  f"Cost: {results['best_solution']['metrics']['cost']:.2f}"],
            hovertemplate='%{text}<extra></extra>'
        ))
    
    fig.update_layout(
        title='Solution Quality Comparison',
        xaxis_title='Total Distance',
        yaxis_title='Overall Fitness (Lower is Better)',
        hovermode='closest'
    )
    
    return fig

def plot_tour_with_metrics(cities, tour, title="Multi-Objective Tour"):
    """Enhanced tour plot with color-coded segments"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Plot 1: Standard tour
    xs = [city['x'] for city in tour] + [tour[0]['x']]
    ys = [city['y'] for city in tour] + [tour[0]['y']]
    
    ax1.plot(xs, ys, 'b-', linewidth=1, alpha=0.6)
    ax1.scatter([c['x'] for c in cities], [c['y'] for c in cities], 
                c='red', s=50, zorder=5)
    
    for city in tour:
        ax1.annotate(city['id'], (city['x'], city['y']), 
                    fontsize=7, ha='right')
    
    ax1.set_title(f"{title} - Route", fontsize=12, fontweight='bold')
    ax1.set_xlabel("X Coordinate")
    ax1.set_ylabel("Y Coordinate")
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Heatmap of metrics
    metric_data = []
    for city in cities:
        metric_data.append([
            city['traffic_index'],
            city['safety_score'],
            city['cost_factor']
        ])
    
    metric_array = np.array(metric_data).T
    im = ax2.imshow(metric_array, aspect='auto', cmap='RdYlGn_r')
    ax2.set_yticks([0, 1, 2])
    ax2.set_yticklabels(['Traffic', 'Safety', 'Cost'])
    ax2.set_xlabel('City Index')
    ax2.set_title('City Metrics Heatmap', fontsize=12, fontweight='bold')
    plt.colorbar(im, ax=ax2, label='Score')
    
    plt.tight_layout()
    return fig

# --- Streamlit Frontend ---
st.title("🌍 Multi-Objective Traveling Salesman Problem Solver")
st.markdown("""
This advanced TSP solver optimizes for multiple real-world objectives:
- **Distance**: Total travel distance (minimize)
- **Traffic**: Average traffic congestion (minimize)
- **Safety**: Route safety score (maximize)
- **Cost**: Travel cost factor (minimize)
""")

# Sample data generator
if st.sidebar.button("Generate Sample Dataset"):
    sample_data = """# Multi-Objective TSP Dataset
# Format: CityID X Y TrafficIndex(0-10) SafetyScore(0-10) CostFactor(0-10)
# Traffic: 0=free flow, 10=heavy congestion
# Safety: 0=dangerous, 10=very safe
# Cost: 0=cheap, 10=expensive
"""
    np.random.seed(42)
    for i in range(1, 52):
        x = np.random.uniform(100, 950)
        y = np.random.uniform(100, 950)
        traffic = np.random.uniform(2, 8)
        safety = np.random.uniform(4, 9)
        cost = np.random.uniform(3, 7)
        sample_data += f"{i} {x:.1f} {y:.1f} {traffic:.1f} {safety:.1f} {cost:.1f}\n"
    
    st.sidebar.download_button(
        "Download Sample Dataset",
        sample_data,
        file_name="multi_objective_tsp_sample.txt",
        mime="text/plain"
    )

# File upload or text input
input_method = st.radio("Choose input method:", ["Upload File", "Paste Data"])

file_content = None

if input_method == "Upload File":
    uploaded_file = st.file_uploader("Upload Multi-Objective TSP data file", type=["txt"])
    if uploaded_file is not None:
        file_content = uploaded_file.read().decode("utf-8")
        st.success(f"✅ File uploaded: {uploaded_file.name}")
else:
    st.info("Paste your TSP data below (format: CityID X Y TrafficIndex SafetyScore CostFactor)")
    pasted_data = st.text_area("Paste data here:", height=200)
    if pasted_data.strip():
        file_content = pasted_data
        st.success("✅ Data loaded from text input")

if file_content is not None:
    # Preview data
    with st.expander("📊 Preview Dataset"):
        cities_preview = load_cities_from_content(file_content)
        df_preview = pd.DataFrame(cities_preview)
        st.dataframe(df_preview.head(10))
        st.write(f"Total cities: {len(cities_preview)}")
    
    st.sidebar.header("⚙️ Algorithm Parameters")
    
    # Auto-adjust defaults based on city count
    cities_preview = load_cities_from_content(file_content)
    num_cities = len(cities_preview)
    
    if num_cities >= 150:
        default_pop = 2000
        default_gens = 300
        default_mut = 0.15
    elif num_cities >= 100:
        default_pop = 1500
        default_gens = 200
        default_mut = 0.12
    else:
        default_pop = 1000
        default_gens = 100
        default_mut = 0.1
    
    st.sidebar.info(f"📊 Detected {num_cities} cities. Using optimized defaults.")
    
    pop_size = st.sidebar.number_input("Population Size", value=default_pop, min_value=100, max_value=10000)
    tournament_size = st.sidebar.number_input("Tournament Size", value=5, min_value=2, max_value=20)
    mutation_rate = st.sidebar.slider("Mutation Rate", 0.0, 1.0, default_mut)
    crossover_rate = st.sidebar.slider("Crossover Rate", 0.0, 1.0, 0.85)
    max_generations = st.sidebar.number_input("Max Generations", value=default_gens, min_value=10, max_value=1000)
    
    st.sidebar.header("🎯 Objective Weights")
    st.sidebar.markdown("*Adjust importance of each objective*")
    w_distance = st.sidebar.slider("Distance Weight", 0.0, 2.0, 1.0, 0.1)
    w_traffic = st.sidebar.slider("Traffic Weight", 0.0, 2.0, 0.3, 0.1)
    w_safety = st.sidebar.slider("Safety Weight", 0.0, 2.0, 0.2, 0.1)
    w_cost = st.sidebar.slider("Cost Weight", 0.0, 2.0, 0.2, 0.1)
    
    weights = {
        'distance': w_distance,
        'traffic': w_traffic,
        'safety': w_safety,
        'cost': w_cost
    }
    
    target_fitness = st.sidebar.number_input("Target Fitness", value=1000.0, min_value=0.0)
    
    if st.button("🚀 Run Multi-Objective Solver", type="primary"):
        try:
            with st.spinner("🔄 Running Multi-Objective Genetic Algorithm..."):
                results = run_multi_objective_tsp(
                    file_content, pop_size, tournament_size, 
                    mutation_rate, crossover_rate, target_fitness, 
                    max_generations, weights
                )
            
            st.success("✅ Optimization Complete!")
            
            # Summary
            st.header("📈 Results Summary")
            summary_data = {
                "Algorithm": ["Serial", "Parallel-Isolated", "Parallel-Migrating"],
                "Fitness": [
                    f"{results['serial']['best_solution']['fitness']:.2f}",
                    f"{results['isolated']['best_solution']['fitness']:.2f}",
                    f"{results['migrating']['best_solution']['fitness']:.2f}"
                ],
                "Distance": [
                    f"{results['serial']['best_solution']['metrics']['distance']:.2f}",
                    f"{results['isolated']['best_solution']['metrics']['distance']:.2f}",
                    f"{results['migrating']['best_solution']['metrics']['distance']:.2f}"
                ],
                "Traffic": [
                    f"{results['serial']['best_solution']['metrics']['traffic']:.2f}",
                    f"{results['isolated']['best_solution']['metrics']['traffic']:.2f}",
                    f"{results['migrating']['best_solution']['metrics']['traffic']:.2f}"
                ],
                "Safety": [
                    f"{results['serial']['best_solution']['metrics']['safety']:.2f}",
                    f"{results['isolated']['best_solution']['metrics']['safety']:.2f}",
                    f"{results['migrating']['best_solution']['metrics']['safety']:.2f}"
                ],
                "Cost": [
                    f"{results['serial']['best_solution']['metrics']['cost']:.2f}",
                    f"{results['isolated']['best_solution']['metrics']['cost']:.2f}",
                    f"{results['migrating']['best_solution']['metrics']['cost']:.2f}"
                ],
                "Time (s)": [
                    f"{results['serial']['time']:.2f}",
                    f"{results['isolated']['time']:.2f}",
                    f"{results['migrating']['time']:.2f}"
                ]
            }
            st.table(pd.DataFrame(summary_data))
            
            # Pareto Front
            st.header("🎯 Solution Quality Comparison")
            fig_pareto = plot_pareto_front(
                [results['serial'], results['isolated'], results['migrating']],
                ['Serial', 'Parallel-Isolated', 'Parallel-Migrating']
            )
            st.plotly_chart(fig_pareto, use_container_width=True)
            
            # Multi-objective metrics
            st.header("📊 Multi-Objective Evolution")
            col1, col2 = st.columns(2)
            
            with col1:
                fig_metrics_serial = plot_multi_objective_metrics(
                    results['serial']['history'], 
                    "Serial Algorithm Metrics"
                )
                st.plotly_chart(fig_metrics_serial, use_container_width=True)
            
            with col2:
                best_parallel = min(results['migrating']['results'], 
                                   key=lambda x: x[0]['fitness'])
                fig_metrics_parallel = plot_multi_objective_metrics(
                    best_parallel[2], 
                    "Parallel-Migrating Metrics"
                )
                st.plotly_chart(fig_metrics_parallel, use_container_width=True)
            
            # Best Tours
            st.header("🗺️ Optimized Routes")
            tab1, tab2, tab3 = st.tabs(["Serial", "Parallel-Isolated", "Parallel-Migrating"])
            
            with tab1:
                fig_serial = plot_tour_with_metrics(
                    results['cities'], 
                    results['serial']['best_solution']['tour'],
                    "Serial Best Tour"
                )
                st.pyplot(fig_serial)
            
            with tab2:
                fig_isolated = plot_tour_with_metrics(
                    results['cities'],
                    results['isolated']['best_solution']['tour'],
                    "Parallel-Isolated Best Tour"
                )
                st.pyplot(fig_isolated)
            
            with tab3:
                fig_migrating = plot_tour_with_metrics(
                    results['cities'],
                    results['migrating']['best_solution']['tour'],
                    "Parallel-Migrating Best Tour"
                )
                st.pyplot(fig_migrating)
            
            # Download results
            st.header("💾 Download Results")
            
            def create_detailed_csv(solution, mode):
                tour = solution['tour']
                _, _, segments = calculate_multi_objective_fitness(tour, weights)
                df = pd.DataFrame(segments)
                return df.to_csv(index=False)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                st.download_button(
                    "📥 Serial Route Details",
                    create_detailed_csv(results['serial']['best_solution'], 'serial'),
                    file_name="serial_route_details.csv"
                )
            with col2:
                st.download_button(
                    "📥 Isolated Route Details",
                    create_detailed_csv(results['isolated']['best_solution'], 'isolated'),
                    file_name="isolated_route_details.csv"
                )
            with col3:
                st.download_button(
                    "📥 Migrating Route Details",
                    create_detailed_csv(results['migrating']['best_solution'], 'migrating'),
                    file_name="migrating_route_details.csv"
                )
        
        except Exception as e:
            st.error(f"❌ Error running solver: {str(e)}")
            st.exception(e)

else:
    st.info("👆 Please upload a multi-objective TSP data file, paste data, or generate a sample dataset to begin.")
