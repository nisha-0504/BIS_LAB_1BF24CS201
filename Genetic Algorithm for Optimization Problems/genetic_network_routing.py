
import random

# ==========================================
# 1. Define network
# ==========================================

network = {
    "A": {"B": 4, "C": 3},
    "B": {"A": 4, "C": 2, "D": 5, "E": 6},
    "C": {"A": 3, "B": 2, "D": 3, "E": 4},
    "D": {"B": 5, "C": 3, "E": 2, "F": 4, "G": 6},
    "E": {"B": 6, "C": 4, "D": 2, "G": 3},
    "F": {"D": 4, "G": 2},
    "G": {"D": 6, "E": 3, "F": 2}
}

SOURCE = "A"
DESTINATION = "G"

# ==========================================
# 2. GA parameters
# ==========================================

POPULATION_SIZE = 30
GENERATIONS = 100

MUTATION_RATE = 0.2
CROSSOVER_RATE = 0.8
ELITE_SIZE = 2


# ==========================================
# 3. Generate random valid route
# ==========================================

def generate_path(current=SOURCE, path=None):

    if path is None:
        path = [SOURCE]

    if current == DESTINATION:
        return path

    neighbors = list(network[current].keys())
    random.shuffle(neighbors)

    for neighbor in neighbors:

        if neighbor not in path:

            result = generate_path(
                neighbor,
                path + [neighbor]
            )

            if result is not None:
                return result

    return None


# ==========================================
# 4. Calculate route cost
# ==========================================

def route_cost(path):

    cost = 0

    for i in range(len(path) - 1):

        current = path[i]
        next_node = path[i + 1]

        cost += network[current][next_node]

    return cost


# ==========================================
# 5. Fitness evaluation
# ==========================================

def fitness(path):

    cost = route_cost(path)

    # Lower cost = higher fitness
    return 1 / (1 + cost)


# ==========================================
# 6. Selection
# Roulette-wheel selection
# ==========================================

def selection(population):

    fitness_values = [
        fitness(path) for path in population
    ]

    selected = random.choices(
        population,
        weights=fitness_values,
        k=1
    )

    return selected[0]


# ==========================================
# 7. Crossover
# ==========================================

def crossover(parent1, parent2):

    common_nodes = [
        node for node in parent1[1:-1]
        if node in parent2[1:-1]
    ]

    if not common_nodes:
        return generate_path()

    pivot = random.choice(common_nodes)

    index1 = parent1.index(pivot)
    index2 = parent2.index(pivot)

    child = (
        parent1[:index1 + 1]
        + parent2[index2 + 1:]
    )

    # Check repeated routers
    if len(child) != len(set(child)):
        return generate_path()

    # Check valid network links
    for i in range(len(child) - 1):

        if child[i + 1] not in network[child[i]]:
            return generate_path()

    return child


# ==========================================
# 8. Mutation
# ==========================================

def mutation(path):

    # Generate another valid route
    return generate_path()


# ==========================================
# 9. Genetic Algorithm
# ==========================================

def genetic_algorithm():

    population = [
        generate_path()
        for _ in range(POPULATION_SIZE)
    ]

    # Print initial population fitness
    print("\nINITIAL POPULATION FITNESS")
    print("-" * 60)

    for i, path in enumerate(population):

        print(
            f"Individual {i + 1}: "
            f"{' -> '.join(path)} | "
            f"Cost = {route_cost(path)} | "
            f"Fitness = {fitness(path):.4f}"
        )

    best_path = min(population, key=route_cost)

    for generation in range(GENERATIONS):

        population.sort(key=route_cost)

        new_population = [
            path.copy()
            for path in population[:ELITE_SIZE]
        ]

        while len(new_population) < POPULATION_SIZE:

            parent1 = selection(population)
            parent2 = selection(population)

            if random.random() < CROSSOVER_RATE:
                child = crossover(parent1, parent2)
            else:
                child = parent1.copy()

            if random.random() < MUTATION_RATE:
                child = mutation(child)

            new_population.append(child)

        population = new_population

        current_best = min(
            population,
            key=route_cost
        )

        if route_cost(current_best) < route_cost(best_path):
            best_path = current_best.copy()

        if generation % 10 == 0:

            print(
                f"Generation {generation}: "
                f"Cost = {route_cost(best_path)}, "
                f"Fitness = {fitness(best_path):.4f}"
            )

    return best_path


# ==========================================
# 10. Run program
# ==========================================

if __name__ == "__main__":

    best_route = genetic_algorithm()

    print("\nBEST ROUTE FOUND")
    print("-" * 40)

    print("Route:", " -> ".join(best_route))
    print("Route Cost:", route_cost(best_route))
    print("Fitness:", round(fitness(best_route), 4))
