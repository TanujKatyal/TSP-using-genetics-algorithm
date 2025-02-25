import random
import math
import time
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count, Manager


# Load cities from file
def load_cities(file_path):
    cities = []
    with open(file_path, 'r') as f:
        for line in f:
            node_city_val = line.split()
            cities.append([node_city_val[0], float(node_city_val[1]), float(node_city_val[2])])
    return cities


# Calculate total distance of a tour
def calculate_distance(cities):
    total_distance = 0
    for i in range(len(cities) - 1):
        cityA, cityB = cities[i], cities[i + 1]
        d = math.sqrt((cityB[1] - cityA[1]) ** 2 + (cityB[2] - cityA[2]) ** 2)
        total_distance += d

    # Returning to the starting city
    cityA, cityB = cities[0], cities[-1]
    d = math.sqrt((cityB[1] - cityA[1]) ** 2 + (cityB[2] - cityA[2]) ** 2)
    total_distance += d

    return total_distance


# Create an initial random population
def initialize_population(cities, size):
    population = []
    for _ in range(size):
        shuffled_cities = cities.copy()
        random.shuffle(shuffled_cities)
        distance = calculate_distance(shuffled_cities)
        population.append([distance, shuffled_cities])
    return population


# Tournament selection
def tournament_selection(population, tournament_size):
    """Selects the best individual from a randomly chosen subset of the population."""
    return min(random.sample(population, tournament_size), key=lambda x: x[0])


# Genetic Algorithm
def genetic_algorithm(population, len_cities, tournament_size, mutation_rate, crossover_rate, target, max_generations, mode='isolated', shared_best=None, process_id=None):
    gen_number = 0
    best_distances = []
    best_distance = float('inf')

    while gen_number < max_generations:
        new_population = sorted(population)[:2]  # Preserve top 2 individuals (elitism)

        for _ in range((len(population) - 2) // 2):
            if random.random() < crossover_rate:
                parent1 = tournament_selection(population, tournament_size)
                parent2 = tournament_selection(population, tournament_size)

                point = random.randint(1, len_cities - 1)
                child1 = parent1[1][:point] + [c for c in parent2[1] if c not in parent1[1][:point]]
                child2 = parent2[1][:point] + [c for c in parent1[1] if c not in parent2[1][:point]]
            else:
                child1, child2 = random.choice(population)[1], random.choice(population)[1]

            # Swap mutation
            if random.random() < mutation_rate:
                i, j = random.sample(range(len_cities), 2)
                child1[i], child1[j] = child1[j], child1[i]

            if random.random() < mutation_rate:
                i, j = random.sample(range(len_cities), 2)
                child2[i], child2[j] = child2[j], child2[i]

            new_population.append([calculate_distance(child1), child1])
            new_population.append([calculate_distance(child2), child2])

        population = sorted(new_population)[:len(population)]
        best_distance = min(best_distance, population[0][0])
        best_distances.append(best_distance)

        # Logging every 10 generations
        if gen_number % 10 == 0:
            print(f"Process {process_id} | Generation {gen_number}: Best Distance = {best_distance}")

        # Migrate the best solution to shared memory every 10 generations
        if mode == 'migrating' and gen_number % 10 == 0 and shared_best is not None:
            shared_best[process_id] = population[0]

        if best_distance < target:
            print(f"Process {process_id} | Target distance reached!")
            break

        gen_number += 1

    return sorted(population)[0], gen_number, best_distances


# Parallel Execution with Optional Migration
def parallel_execution(cities, pop_size, tournament_size, mutation_rate, crossover_rate, target_distance, max_generations, mode='isolated'):
    num_workers = 4  # Using 4 CPUs
    print(f"Running on {num_workers} parallel processes with mode: {mode}")

    with Manager() as manager:
        shared_best = manager.dict() if mode == 'migrating' else None

        with Pool(processes=num_workers) as pool:
            populations = [initialize_population(cities, pop_size // num_workers) for _ in range(num_workers)]
            results = pool.starmap(genetic_algorithm, [
                (pop, len(cities), tournament_size, mutation_rate, crossover_rate, target_distance, max_generations, mode, shared_best, i)
                for i, pop in enumerate(populations)
            ])

        # Merge results to find the best solution
        best_solution = min(results, key=lambda x: x[0][0])
    return best_solution


# Plot performance results
def plot_results(serial_distances, parallel_distances):
    plt.figure(figsize=(10, 5))
    plt.plot(serial_distances, label="Serial Execution", marker="o", linestyle="--", color="b")
    plt.plot(parallel_distances, label="Parallel Execution", marker="s", linestyle="-", color="r")
    plt.xlabel("Generations (x10)")
    plt.ylabel("Best Distance Found")
    plt.title("Genetic Algorithm: Serial vs Parallel Performance")
    plt.legend()
    plt.grid(True)
    plt.show()


# Main Function
def main():
    POPULATION_SIZE = 1000
    TOURNAMENT_SIZE = 4
    MUTATION_RATE = 0.1
    CROSSOVER_RATE = 0.8
    TARGET_DISTANCE = 450.0
    MAX_GENERATIONS = 100
    PARALLEL_MODE = 'migrating'  #'migrating' mode involves dependent execution(better result) while 'isolated' mode involves independent execution(faster)

    cities = load_cities(r"C:\Users\tanuj\Downloads\TSP51.txt.txt")

    # Serial Execution
    start_time = time.time()
    population = initialize_population(cities, POPULATION_SIZE)
    best_solution_serial, generations_serial, serial_best_distances = genetic_algorithm(
        population, len(cities), TOURNAMENT_SIZE, MUTATION_RATE, CROSSOVER_RATE, TARGET_DISTANCE, MAX_GENERATIONS, 'isolated'
    )
    serial_time = time.time() - start_time
    print(f"Serial Execution Time: {serial_time:.2f} seconds")

    # Parallel Execution
    start_time = time.time()
    best_solution_parallel, generations_parallel, parallel_best_distances = parallel_execution(
        cities, POPULATION_SIZE, TOURNAMENT_SIZE, MUTATION_RATE, CROSSOVER_RATE, TARGET_DISTANCE, MAX_GENERATIONS, PARALLEL_MODE
    )
    parallel_time = time.time() - start_time
    print(f"Parallel Execution Time: {parallel_time:.2f} seconds")

    # Plot Results
    plot_results(serial_best_distances, parallel_best_distances)


if __name__ == "__main__":
    main()
