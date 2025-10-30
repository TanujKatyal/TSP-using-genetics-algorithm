import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import plotly.express as px
import io
from multiprocessing import Pool, cpu_count, Manager
import random
import math
import time
import copy
import tempfile
import os

# --- Your Backend Code (Fixed from Previous) ---
def load_cities_from_content(content):
    cities = []
    for line_num, line in enumerate(content.splitlines(), 1):
        if line.strip():
            try:
                node_city_val = line.split()
                if len(node_city_val) < 3:
                    print(f"Warning: Line {line_num} has insufficient columns: {line}")
                    continue
                cities.append([node_city_val[0], float(node_city_val[1]), float(node_city_val[2])])
            except ValueError as e:
                print(f"Warning: Line {line_num} parse error ({e}): {line}")
                continue
    return cities

def calculate_distance(cities):
    total_distance = 0
    n = len(cities)
    if n <= 1:
        return 0.0
    for i in range(n - 1):
        cityA, cityB = cities[i], cities[i + 1]
        total_distance += math.hypot(cityB[1] - cityA[1], cityB[2] - cityA[2])
    cityA, cityB = cities[-1], cities[0]
    total_distance += math.hypot(cityB[1] - cityA[1], cityB[2] - cityA[2])
    return total_distance

def initialize_population(cities, size):
    population = []
    for _ in range(size):
        shuffled_cities = copy.deepcopy(cities)
        random.shuffle(shuffled_cities)
        distance = calculate_distance(shuffled_cities)
        population.append([distance, shuffled_cities])
    return sorted(population, key=lambda x: x[0])

def tournament_selection(population, tournament_size):
    return min(random.sample(population, tournament_size), key=lambda x: x[0])

def order_crossover(parent1, parent2, point):
    """Proper Order Crossover (OX): Prefix from parent1, suffix from parent2's relative order."""
    len_tour = len(parent1)
    # Prefix from parent1
    child = parent1[:point]
    # Remaining cities set
    remaining = [c for c in parent1 if c not in child]
    # Start from point in parent2, cycle to fill remaining in parent2's order
    j = point
    for _ in range(len(remaining)):
        while parent2[j % len_tour] in child:
            j += 1
        child.append(parent2[j % len_tour])
        j += 1
    return child

def genetic_algorithm(population, len_cities, tournament_size, mutation_rate, crossover_rate,
                      target, max_generations, mode='isolated', shared_best=None, process_id=None):
    if len_cities < 2:
        raise ValueError(f"Need at least 2 cities, got {len_cities}")
    
    MIGRATION_INTERVAL = 4
    MIGRANT_SIZE = max(5, len(population)//20)
    gen_number = 0
    best_distances = []
    best_distance = float('inf')
    population.sort(key=lambda x: x[0])
    
    while gen_number < max_generations:
        new_population = [copy.deepcopy(ind) for ind in population[:2]]
        num_offspring_pairs = (len(population) - len(new_population)) // 2
        for _ in range(num_offspring_pairs):
            parent1 = tournament_selection(population, tournament_size)
            parent2 = tournament_selection(population, tournament_size)
            point = random.randint(1, len_cities - 1)
            
            if random.random() < crossover_rate:
                child1 = order_crossover(parent1[1], parent2[1], point)
                child2 = order_crossover(parent2[1], parent1[1], point)
            else:
                child1 = copy.deepcopy(random.choice(population)[1])
                child2 = copy.deepcopy(random.choice(population)[1])
            
            # Mutation with guard
            if random.random() < mutation_rate and len(child1) >= 2:
                i, j = random.sample(range(len(child1)), 2)
                child1[i], child1[j] = child1[j], child1[i]
            if random.random() < mutation_rate and len(child2) >= 2:
                i, j = random.sample(range(len(child2)), 2)
                child2[i], child2[j] = child2[j], child2[i]
            
            new_population.append([calculate_distance(child1), child1])
            new_population.append([calculate_distance(child2), child2])
        
        population = sorted(new_population, key=lambda x: x[0])[:len(population)]
        best_distance = min(best_distance, population[0][0])
        best_distances.append(best_distance)
        
        # Migration step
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
                    population.sort(key=lambda x: x[0])
        
        if best_distance < target:
            break
        gen_number += 1
    return population[0], gen_number, best_distances

def parallel_execution(cities, pop_size, tournament_size, mutation_rate, crossover_rate,
                       target_distance, max_generations, mode='isolated'):
    len_cities = len(cities)
    if len_cities < 2:
        raise ValueError(f"Cannot run parallel: Need at least 2 cities, got {len_cities}")
    num_workers = min(4, cpu_count())
    base = pop_size // num_workers
    sizes = [base] * num_workers
    for i in range(pop_size % num_workers):
        sizes[i] += 1
    with Manager() as manager:
        shared_best = manager.dict() if mode == 'migrating' else None
        populations = [initialize_population(cities, size) for size in sizes]
        with Pool(processes=num_workers) as pool:
            args = [(pop, len_cities, tournament_size, mutation_rate, crossover_rate,
                     target_distance, max_generations, mode, shared_best, i)
                    for i, pop in enumerate(populations)]
            results = pool.starmap(genetic_algorithm, args)
        best_solution = min(results, key=lambda x: x[0][0])
    return best_solution, results

def run_tsp(file_content, pop_size=1000, tournament_size=4, mutation_rate=0.1, crossover_rate=0.8,
            target_distance=450.0, max_generations=100):
    try:
        cities = load_cities_from_content(file_content)
        if len(cities) < 2:
            raise ValueError(f"Loaded only {len(cities)} cities. Need at least 2. Check file format.")
        
        # Serial
        start_time = time.time()
        population = initialize_population(cities, pop_size)
        best_solution_serial, _, serial_best_distances = genetic_algorithm(
            population, len(cities), tournament_size, mutation_rate, crossover_rate,
            target_distance, max_generations, 'isolated'
        )
        serial_time = time.time() - start_time
        
        # Parallel Isolated
        start_time = time.time()
        best_solution_isolated, results_isolated = parallel_execution(
            cities, pop_size, tournament_size, mutation_rate, crossover_rate,
            target_distance, max_generations, mode='isolated'
        )
        isolated_time = time.time() - start_time
        
        # Parallel Migrating
        start_time = time.time()
        best_solution_migrating, results_migrating = parallel_execution(
            cities, pop_size, tournament_size, mutation_rate, crossover_rate,
            target_distance, max_generations, mode='migrating'
        )
        migrating_time = time.time() - start_time
        
        results = {
            'serial': {
                'best_distance': best_solution_serial[0],
                'time': serial_time,
                'best_tour': best_solution_serial[1],
                'best_distances': serial_best_distances
            },
            'isolated': {
                'best_distance': best_solution_isolated[0][0],
                'time': isolated_time,
                'best_tour': best_solution_isolated[0][1],
                'results': results_isolated
            },
            'migrating': {
                'best_distance': best_solution_migrating[0][0],
                'time': migrating_time,
                'best_tour': best_solution_migrating[0][1],
                'results': results_migrating
            },
            'cities': cities
        }
        return results
    except Exception as e:
        raise RuntimeError(f"TSP run failed: {str(e)}")

# --- Enhanced Visualization Functions ---
def plot_performance_interactive(serial_distances, parallel_results):
    """
    Fixed version of the performance plotting function
    """
    # Create the base data with generations
    max_generations = len(serial_distances)
    data = {'Generation': list(range(max_generations))}
    data['Serial'] = serial_distances
    
    # Extract best distances from parallel results
    # parallel_results is a list of tuples: (best_solution, generations, best_distances)
    try:
        # Find the parallel run that achieved the best final distance
        best_parallel_result = min(parallel_results, key=lambda x: x[0][0])
        best_parallel_distances = best_parallel_result[2]  # The best_distances list
        
        # Ensure the parallel distances list matches the serial length
        if len(best_parallel_distances) < max_generations:
            # Pad with the last value if shorter
            last_value = best_parallel_distances[-1] if best_parallel_distances else float('inf')
            best_parallel_distances.extend([last_value] * (max_generations - len(best_parallel_distances)))
        elif len(best_parallel_distances) > max_generations:
            # Truncate if longer
            best_parallel_distances = best_parallel_distances[:max_generations]
        
        data['Best Parallel'] = best_parallel_distances
        
    except (IndexError, TypeError, ValueError) as e:
        print(f"Error processing parallel results: {e}")
        # Fallback: create dummy data
        data['Best Parallel'] = [float('inf')] * max_generations
    
    # Create DataFrame and plot
    df = pd.DataFrame(data)
    
    # Melt the DataFrame for proper plotly formatting
    df_melted = df.melt(id_vars=['Generation'], 
                        value_vars=['Serial', 'Best Parallel'],
                        var_name='Mode', 
                        value_name='Best Distance')
    
    fig = px.line(df_melted, 
                  x='Generation', 
                  y='Best Distance',
                  color='Mode',
                  title='Serial vs Parallel Performance Over Generations',
                  labels={'Best Distance': 'Best Distance Found', 'Generation': 'Generation'},
                  hover_data=['Best Distance'])
    
    fig.update_layout(
        legend_title_text='Algorithm Mode',
        xaxis_title='Generation',
        yaxis_title='Best Distance',
        hovermode='x unified'
    )
    
    return fig

def plot_tour_enhanced(cities, tour, title="TSP Tour"):
    """Enhanced Matplotlib tour plot with clean background and labels."""
    fig, ax = plt.subplots(figsize=(10, 8))
    # Subtle gradient background
    ax.imshow([[1, 0.95]], extent=[min(c[1] for c in cities), max(c[1] for c in cities), 
                                  min(c[2] for c in cities), max(c[2] for c in cities)], 
              cmap='Blues', alpha=0.1, aspect='auto')
    # Plot tour
    xs = [city[1] for city in tour] + [tour[0][1]]
    ys = [city[2] for city in tour] + [tour[0][2]]
    ax.plot(xs, ys, marker="o", linestyle="-", color="b", linewidth=2, markersize=4)
    # Labels
    for city in tour:
        ax.text(city[1], city[2], city[0], fontsize=6, ha='right')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def animate_tour(cities, tour_evolution, title="Tour Evolution"):
    fig, ax = plt.subplots(figsize=(10, 8))
    # Subtle background
    ax.imshow([[1, 0.95]], extent=[min(c[1] for c in cities), max(c[1] for c in cities), 
                                  min(c[2] for c in cities), max(c[2] for c in cities)], 
              cmap='Blues', alpha=0.1, aspect='auto')
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.grid(True, alpha=0.3)

    def init():
        ax.set_xlim(min(c[1] for c in cities) - 10, max(c[1] for c in cities) + 10)
        ax.set_ylim(min(c[2] for c in cities) - 10, max(c[2] for c in cities) + 10)
        return []

    def update(frame):
        ax.clear()
        ax.imshow([[1, 0.95]], extent=[min(c[1] for c in cities), max(c[1] for c in cities), 
                                      min(c[2] for c in cities), max(c[2] for c in cities)], 
                  cmap='Blues', alpha=0.1, aspect='auto')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel("X Coordinate")
        ax.set_ylabel("Y Coordinate")
        ax.grid(True, alpha=0.3)
        tour = tour_evolution[frame]
        xs = [city[1] for city in tour] + [tour[0][1]]
        ys = [city[2] for city in tour] + [tour[0][2]]
        ax.plot(xs, ys, marker="o", linestyle="-", color="b", linewidth=2, markersize=4)
        for city in tour:
            ax.text(city[1], city[2], city[0], fontsize=6, ha='right')
        ax.set_xlim(min(c[1] for c in cities) - 10, max(c[1] for c in cities) + 10)
        ax.set_ylim(min(c[2] for c in cities) - 10, max(c[2] for c in cities) + 10)
        return []

    ani = FuncAnimation(fig, update, frames=range(len(tour_evolution)), init_func=init, blit=False, interval=500)
    return ani

# --- Streamlit Frontend ---
st.title("Traveling Salesman Problem Solver with Genetic Algorithm")

uploaded_file = st.file_uploader("Upload TSP data file (e.g., TSP200.txt)", type=["txt"])

if uploaded_file is not None:
    file_content = uploaded_file.read().decode("utf-8")
    st.write(f"File uploaded: {uploaded_file.name}")
    
    st.sidebar.header("GA Parameters")
    pop_size = st.sidebar.number_input("Population Size", value=1000, min_value=10, max_value=10000)
    tournament_size = st.sidebar.number_input("Tournament Size", value=4, min_value=2, max_value=20)
    mutation_rate = st.sidebar.slider("Mutation Rate", 0.0, 1.0, 0.1)
    crossover_rate = st.sidebar.slider("Crossover Rate", 0.0, 1.0, 0.8)
    target_distance = st.sidebar.number_input("Target Distance", value=450.0, min_value=0.0)
    max_generations = st.sidebar.number_input("Max Generations", value=100, min_value=1, max_value=1000)
    
    if st.button("Run Solver"):
        try:
            with st.spinner("Running Genetic Algorithm..."):
                results = run_tsp(file_content, pop_size, tournament_size, mutation_rate, crossover_rate, target_distance, max_generations)
            
            st.header("Comparison Summary")
            summary_data = {
                "Mode": ["Serial", "Parallel-Isolated", "Parallel-Migrating"],
                "Best Distance": [f"{results['serial']['best_distance']:.2f}", f"{results['isolated']['best_distance']:.2f}", f"{results['migrating']['best_distance']:.2f}"],
                "Computation Time (s)": [f"{results['serial']['time']:.2f}", f"{results['isolated']['time']:.2f}", f"{results['migrating']['time']:.2f}"]
            }
            st.table(pd.DataFrame(summary_data))
            
            st.header("Performance Plots")
            
            # Create two separate performance plots
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Serial vs Isolated Parallel")
                try:
                    fig_performance_isolated = plot_performance_interactive(
                        results['serial']['best_distances'], 
                        results['isolated']['results']
                    )
                    st.plotly_chart(fig_performance_isolated, use_container_width=True)
                except Exception as e:
                    st.error(f"Error creating isolated performance plot: {str(e)}")

            with col2:
                st.subheader("Serial vs Migrating Parallel")
                try:
                    fig_performance_migrating = plot_performance_interactive(
                        results['serial']['best_distances'], 
                        results['migrating']['results']
                    )
                    st.plotly_chart(fig_performance_migrating, use_container_width=True)
                except Exception as e:
                    st.error(f"Error creating migrating performance plot: {str(e)}")

            # Optional: Combined comparison showing all three
            st.subheader("Combined Performance Comparison")
            try:
                # Create a comprehensive comparison
                generations = list(range(len(results['serial']['best_distances'])))
                
                # Get best parallel results
                best_isolated = min(results['isolated']['results'], key=lambda x: x[0][0])[2]
                best_migrating = min(results['migrating']['results'], key=lambda x: x[0][0])[2]
                
                # Ensure all lists are the same length
                max_len = len(results['serial']['best_distances'])
                
                def pad_or_truncate(lst, target_len):
                    if len(lst) < target_len:
                        return lst + [lst[-1]] * (target_len - len(lst)) if lst else [float('inf')] * target_len
                    else:
                        return lst[:target_len]
                
                comparison_data = {
                    'Generation': generations,
                    'Serial': results['serial']['best_distances'],
                    'Parallel-Isolated': pad_or_truncate(best_isolated, max_len),
                    'Parallel-Migrating': pad_or_truncate(best_migrating, max_len)
                }
                
                df_comparison = pd.DataFrame(comparison_data)
                df_melted = df_comparison.melt(id_vars=['Generation'], 
                                               value_vars=['Serial', 'Parallel-Isolated', 'Parallel-Migrating'],
                                               var_name='Algorithm', 
                                               value_name='Best Distance')
                
                fig_combined = px.line(df_melted, 
                                      x='Generation', 
                                      y='Best Distance',
                                      color='Algorithm',
                                      title='Complete Algorithm Comparison',
                                      labels={'Best Distance': 'Best Distance Found'})
                
                st.plotly_chart(fig_combined, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error creating combined performance plot: {str(e)}")
                st.write("Debug info:")
                st.write(f"Serial distances length: {len(results['serial']['best_distances'])}")
                st.write(f"Isolated results length: {len(results['isolated']['results'])}")
                st.write(f"Migrating results length: {len(results['migrating']['results'])}")
            
            st.header("Best Tours")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.subheader("Serial Tour")
                fig_serial = plot_tour_enhanced(results['cities'], results['serial']['best_tour'], "Best Serial Tour")
                st.pyplot(fig_serial)
            
            with col2:
                st.subheader("Isolated Tour")
                fig_isolated = plot_tour_enhanced(results['cities'], results['isolated']['best_tour'], "Best Parallel-Isolated Tour")
                st.pyplot(fig_isolated)
            
            with col3:
                st.subheader("Migrating Tour")
                fig_migrating = plot_tour_enhanced(results['cities'], results['migrating']['best_tour'], "Best Parallel-Migrating Tour")
                st.pyplot(fig_migrating)
            
            st.header("Tour Evolution Animation")
            # For demo: Create a simple evolution (final tour + a shuffled version)
            tour_evolution = [results['serial']['best_tour']]
            shuffled = copy.deepcopy(results['serial']['best_tour'])
            random.shuffle(shuffled)
            tour_evolution.append(shuffled)
            tour_evolution.append(results['serial']['best_tour'])  # Back to optimal
            ani = animate_tour(results['cities'], tour_evolution, "Tour Evolution (Demo)")
            
            # Fixed save: Use PillowWriter and temp file
            with tempfile.NamedTemporaryFile(suffix='.gif', delete=False) as tmp_file:
                writer = PillowWriter(fps=2)
                ani.save(tmp_file.name, writer=writer)
                with open(tmp_file.name, 'rb') as f:
                    st.image(f.read(), caption="Tour Evolution Animation (Improvement over 'Generations')", use_column_width=True)
            os.unlink(tmp_file.name)  # Clean up
            
            st.header("Download Results")
            def tour_to_csv(tour):
                df = pd.DataFrame(tour, columns=["City", "X", "Y"])
                csv = df.to_csv(index=False)
                return csv
            
            st.download_button("Download Serial Tour CSV", tour_to_csv(results['serial']['best_tour']), file_name="serial_tour.csv")
            st.download_button("Download Isolated Tour CSV", tour_to_csv(results['isolated']['best_tour']), file_name="isolated_tour.csv")
            st.download_button("Download Migrating Tour CSV", tour_to_csv(results['migrating']['best_tour']), file_name="migrating_tour.csv")
        
        except Exception as e:
            st.error(f"Error running TSP: {str(e)}")
            st.info("Tip: Ensure your file has at least 2 valid lines like '1 0.0 0.0'.")

else:
    st.info("Please upload a TSP data file to begin.")