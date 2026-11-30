
import random

# --------------------------------------------------
# 1. Define cloud tasks and virtual machines
# --------------------------------------------------

# Task sizes in Million Instructions (MI)
tasks = [4000, 2000, 6000, 3000, 5000, 2500, 3500, 4500]

# VM processing speeds in Million Instructions per second (MIPS)
vms = [1000, 1500, 2000]

num_tasks = len(tasks)
num_vms = len(vms)

# --------------------------------------------------
# 2. Initialize PSO parameters
# --------------------------------------------------

num_particles = 30
num_iterations = 100

w = 0.7       # Inertia weight
c1 = 1.5      # Cognitive coefficient
c2 = 1.5      # Social coefficient

# --------------------------------------------------
# 3. Calculate task execution time
# --------------------------------------------------

def execution_time(task, vm):
    return tasks[task] / vms[vm]

# --------------------------------------------------
# 4. Evaluate a task-to-VM assignment
# --------------------------------------------------

def calculate_makespan(position):

    vm_loads = [0.0] * num_vms

    for task in range(num_tasks):

        # Convert continuous position to VM index
        vm = int(round(position[task]))

        # Keep VM index within valid range
        vm = max(0, min(num_vms - 1, vm))

        # Add task execution time to VM load
        vm_loads[vm] += execution_time(task, vm)

    # Makespan = maximum VM completion time
    makespan = max(vm_loads)

    return makespan

# Fitness: higher is better
def calculate_fitness(position):

    makespan = calculate_makespan(position)

    return 1 / (1 + makespan)

# --------------------------------------------------
# 5. Initialize particles
# --------------------------------------------------

particles = []
velocities = []

for _ in range(num_particles):

    # Random task-to-VM positions
    position = [
        random.uniform(0, num_vms - 1)
        for _ in range(num_tasks)
    ]

    # Random velocities
    velocity = [
        random.uniform(-1, 1)
        for _ in range(num_tasks)
    ]

    particles.append(position)
    velocities.append(velocity)

# --------------------------------------------------
# 6. Initialize personal best and global best
# --------------------------------------------------

personal_best = [
    particle.copy()
    for particle in particles
]

personal_best_cost = [
    calculate_makespan(particle)
    for particle in particles
]

best_particle_index = personal_best_cost.index(
    min(personal_best_cost)
)

global_best = personal_best[
    best_particle_index
].copy()

global_best_cost = personal_best_cost[
    best_particle_index
]

# --------------------------------------------------
# 7. Main PSO algorithm
# --------------------------------------------------

for iteration in range(num_iterations):

    for i in range(num_particles):

        for d in range(num_tasks):

            r1 = random.random()
            r2 = random.random()

            # Update velocity
            velocities[i][d] = (
                w * velocities[i][d]
                + c1 * r1 * (
                    personal_best[i][d]
                    - particles[i][d]
                )
                + c2 * r2 * (
                    global_best[d]
                    - particles[i][d]
                )
            )

            # Update position
            particles[i][d] += velocities[i][d]

            # Keep position within VM range
            particles[i][d] = max(
                0,
                min(
                    num_vms - 1,
                    particles[i][d]
                )
            )

        # Evaluate new particle
        current_cost = calculate_makespan(
            particles[i]
        )

        # Update personal best
        if current_cost < personal_best_cost[i]:

            personal_best[i] = particles[i].copy()
            personal_best_cost[i] = current_cost

        # Update global best
        if current_cost < global_best_cost:

            global_best = particles[i].copy()
            global_best_cost = current_cost

    if (iteration + 1) % 10 == 0:

        print(
            f"Iteration {iteration + 1}: "
            f"Best Makespan = "
            f"{global_best_cost:.2f} seconds"
        )

# --------------------------------------------------
# 8. Display best task scheduling solution
# --------------------------------------------------

print("\nOptimized Cloud Task Scheduling")

vm_loads = [0.0] * num_vms

for task in range(num_tasks):

    vm = int(round(global_best[task]))
    vm = max(0, min(num_vms - 1, vm))

    task_time = execution_time(task, vm)

    vm_loads[vm] += task_time

    print(
        f"Task T{task + 1} -> VM{vm + 1} "
        f"(Execution time: {task_time:.2f} seconds)"
    )

print("\nVM Completion Times:")

for vm in range(num_vms):

    print(
        f"VM{vm + 1}: "
        f"{vm_loads[vm]:.2f} seconds"
    )

print(
    "\nBest Makespan:",
    round(global_best_cost, 2),
    "seconds"
)

print(
    "Best Fitness:",
    round(
        1 / (1 + global_best_cost),
        6
    )
)
