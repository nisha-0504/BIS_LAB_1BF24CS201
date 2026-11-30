
import math
import random

# --------------------------------------------------
# 1. Define tourist attractions and coordinates
# --------------------------------------------------

attractions = {
    "Mysore Palace": (0, 0),
    "Brindavan Gardens": (5, 2),
    "Chamundi Hills": (2, 6),
    "St Philomena Church": (3, 1),
    "Zoo": (1, 3),
    "Karanji Lake": (2, 4)
}

names = list(attractions.keys())
n = len(names)

# Starting attraction
start = 0

# --------------------------------------------------
# 2. Calculate distance matrix
# --------------------------------------------------

distance = [[0.0 for _ in range(n)] for _ in range(n)]

for i in range(n):
    for j in range(n):
        x1, y1 = attractions[names[i]]
        x2, y2 = attractions[names[j]]

        distance[i][j] = math.sqrt(
            (x2 - x1) ** 2 + (y2 - y1) ** 2
        )

# --------------------------------------------------
# 3. Initialize ACO parameters
# --------------------------------------------------

num_ants = 10
num_iterations = 100

alpha = 1.0
beta = 2.0
rho = 0.5

Q = 100.0
initial_pheromone = 1.0

# --------------------------------------------------
# 4. Initialize pheromone trails
# --------------------------------------------------

pheromone = [
    [initial_pheromone for _ in range(n)]
    for _ in range(n)
]

# --------------------------------------------------
# 5. Calculate route distance
# --------------------------------------------------

def calculate_distance(route):
    total = 0.0

    for i in range(len(route) - 1):
        city1 = route[i]
        city2 = route[i + 1]

        total += distance[city1][city2]

    return total

# --------------------------------------------------
# 6. Select next attraction
# --------------------------------------------------

def select_next_attraction(current, unvisited):

    probabilities = []
    total = 0.0

    for attraction in unvisited:

        tau = pheromone[current][attraction]

        # Heuristic information: closer attractions
        # have higher desirability
        eta = 1.0 / distance[current][attraction]

        value = (tau ** alpha) * (eta ** beta)

        probabilities.append(value)
        total += value

    # Convert values into probabilities
    probabilities = [
        value / total for value in probabilities
    ]

    # Roulette-wheel selection
    r = random.random()
    cumulative = 0.0

    for i, attraction in enumerate(unvisited):
        cumulative += probabilities[i]

        if r <= cumulative:
            return attraction

    return unvisited[-1]

# --------------------------------------------------
# 7. Construct a complete tourist route
# --------------------------------------------------

def construct_route():

    route = [start]

    unvisited = list(range(n))
    unvisited.remove(start)

    current = start

    while unvisited:

        next_attraction = select_next_attraction(
            current, unvisited
        )

        route.append(next_attraction)
        unvisited.remove(next_attraction)

        current = next_attraction

    # Return to starting attraction
    route.append(start)

    return route

# --------------------------------------------------
# 8. Update pheromones
# --------------------------------------------------

def update_pheromones(ant_routes):

    # Evaporation
    for i in range(n):
        for j in range(n):
            pheromone[i][j] *= (1 - rho)

    # Deposit pheromones based on route quality
    for route, route_distance in ant_routes:

        deposit = Q / route_distance

        for i in range(len(route) - 1):

            a = route[i]
            b = route[i + 1]

            pheromone[a][b] += deposit
            pheromone[b][a] += deposit

# --------------------------------------------------
# 9. Main ACO algorithm
# --------------------------------------------------

best_route = None
best_distance = float("inf")

for iteration in range(num_iterations):

    ant_routes = []

    # Each ant constructs a route
    for ant in range(num_ants):

        route = construct_route()
        route_distance = calculate_distance(route)

        ant_routes.append((route, route_distance))

        # Update best route
        if route_distance < best_distance:

            best_distance = route_distance
            best_route = route.copy()

    # Update pheromone trails
    update_pheromones(ant_routes)

    if (iteration + 1) % 10 == 0:
        print(
            f"Iteration {iteration + 1}: "
            f"Best distance = {best_distance:.2f}"
        )

# --------------------------------------------------
# 10. Display best tourist route
# --------------------------------------------------

print("\nBest Tourist Route:")

for attraction in best_route:
    print(" ->", names[attraction])

print(
    f"\nTotal Travel Distance: "
    f"{best_distance:.2f} units"
)
