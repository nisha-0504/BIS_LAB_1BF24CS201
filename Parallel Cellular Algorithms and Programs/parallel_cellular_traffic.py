
import random
from concurrent.futures import ThreadPoolExecutor

# --------------------------------------------------
# 1. Traffic data
# --------------------------------------------------

# Vehicles waiting during one signal cycle
traffic = {
    "North-South": 35,
    "East-West": 25
}

cycle_time = 60  # Total signal cycle in seconds

# Green time must be between 10 and 50 seconds
MIN_GREEN = 10
MAX_GREEN = 50

# Approximate vehicles served per second of green
service_rate = 0.5

# --------------------------------------------------
# 2. Parallel Cellular Algorithm parameters
# --------------------------------------------------

grid_size = 5
num_cells = grid_size * grid_size

num_iterations = 100

# Each cell stores [NS green time, EW green time]
cells = []

# --------------------------------------------------
# 3. Initialize population
# --------------------------------------------------

for _ in range(num_cells):

    ns_green = random.randint(
        MIN_GREEN, MAX_GREEN
    )

    ew_green = cycle_time - ns_green

    cells.append([ns_green, ew_green])

# --------------------------------------------------
# 4. Fitness evaluation
# --------------------------------------------------

def calculate_fitness(timing):

    ns_green = timing[0]
    ew_green = timing[1]

    # Red time for each direction
    ns_red = cycle_time - ns_green
    ew_red = cycle_time - ew_green

    # Average waiting time caused by red signal
    ns_wait = traffic["North-South"] * ns_red / 2
    ew_wait = traffic["East-West"] * ew_red / 2

    # Vehicles that cannot pass during green
    ns_capacity = ns_green * service_rate
    ew_capacity = ew_green * service_rate

    ns_queue = max(
        0, traffic["North-South"] - ns_capacity
    )

    ew_queue = max(
        0, traffic["East-West"] - ew_capacity
    )

    # Additional delay due to remaining queue
    queue_delay = (
        ns_queue + ew_queue
    ) * cycle_time / 2

    total_delay = ns_wait + ew_wait + queue_delay

    # Fitness: higher value means better solution
    fitness = 1 / (1 + total_delay)

    return fitness, total_delay

# --------------------------------------------------
# 5. Find neighboring cells
# --------------------------------------------------

def get_neighbors(index):

    row = index // grid_size
    col = index % grid_size

    neighbors = []

    # Up, down, left, right
    positions = [
        (row - 1, col),
        (row + 1, col),
        (row, col - 1),
        (row, col + 1)
    ]

    for r, c in positions:

        # Wrap around grid boundaries
        r = r % grid_size
        c = c % grid_size

        neighbor_index = r * grid_size + c

        neighbors.append(neighbor_index)

    return neighbors

# --------------------------------------------------
# 6. Update one cell using its neighborhood
# --------------------------------------------------

def update_cell(index, old_cells):

    current = old_cells[index]

    neighbors = get_neighbors(index)

    # Find the best neighboring cell
    best_neighbor = max(
        neighbors,
        key=lambda i: calculate_fitness(
            old_cells[i]
        )[0]
    )

    best_timing = old_cells[best_neighbor]

    # Learn from the best neighbor
    new_ns = current[0] + (
        best_timing[0] - current[0]
    ) * 0.5

    # Add random exploration
    new_ns += random.randint(-5, 5)

    # Keep green time within valid limits
    new_ns = int(round(new_ns))
    new_ns = max(
        MIN_GREEN,
        min(MAX_GREEN, new_ns)
    )

    # Maintain fixed cycle length
    new_ew = cycle_time - new_ns

    return [new_ns, new_ew]

# --------------------------------------------------
# 7. Main Parallel Cellular Algorithm
# --------------------------------------------------

best_timing = None
best_fitness = -1
best_delay = float("inf")

for iteration in range(num_iterations):

    old_cells = [cell.copy() for cell in cells]

    # Update all cells in parallel
    with ThreadPoolExecutor() as executor:

        new_cells = list(
            executor.map(
                lambda i: update_cell(i, old_cells),
                range(num_cells)
            )
        )

    cells = new_cells

    # Evaluate fitness of each cell
    for cell in cells:

        fitness, delay = calculate_fitness(cell)

        if fitness > best_fitness:

            best_fitness = fitness
            best_delay = delay
            best_timing = cell.copy()

    if (iteration + 1) % 10 == 0:

        print(
            f"Iteration {iteration + 1}: "
            f"Best delay = {best_delay:.2f}"
        )

# --------------------------------------------------
# 8. Display optimized signal timings
# --------------------------------------------------

print("\nOptimized Traffic Signal Timings")

print(
    "North-South Green:",
    best_timing[0],
    "seconds"
)

print(
    "East-West Green:",
    best_timing[1],
    "seconds"
)

print(
    "Total Cycle Time:",
    sum(best_timing),
    "seconds"
)

print(
    "Estimated Traffic Delay:",
    round(best_delay, 2)
)

print(
    "Best Fitness:",
    round(best_fitness, 6)
)
