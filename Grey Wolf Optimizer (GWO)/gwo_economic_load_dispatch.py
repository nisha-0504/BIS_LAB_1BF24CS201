
import numpy as np

# ==========================================
# 1. Define Economic Load Dispatch problem
# ==========================================

# Fuel cost coefficients:
# Cost = a * P^2 + b * P + c

a = np.array([0.003, 0.005, 0.004])
b = np.array([5.3, 5.5, 5.8])
c = np.array([500, 400, 200])

# Generator minimum and maximum limits (MW)

P_min = np.array([50, 50, 50])
P_max = np.array([200, 150, 100])

# Total power demand (MW)

P_demand = 300

NUM_GENERATORS = 3


# ==========================================
# 2. GWO parameters
# ==========================================

NUM_WOLVES = 30
MAX_ITERATIONS = 100


# ==========================================
# 3. Calculate generation cost
# ==========================================

def generation_cost(power):

    total_cost = 0

    for i in range(NUM_GENERATORS):

        cost = (
            a[i] * power[i] ** 2
            + b[i] * power[i]
            + c[i]
        )

        total_cost += cost

    return total_cost


# ==========================================
# 4. Fitness evaluation
# ==========================================

def fitness(power):

    # Lower cost means better fitness
    return generation_cost(power)


# ==========================================
# 5. Repair power constraints
# Ensure demand and generator limits
# ==========================================

def repair_solution(power):

    power = np.clip(
        power,
        P_min,
        P_max
    )

    difference = P_demand - np.sum(power)

    # Adjust generation until demand is satisfied
    while abs(difference) > 1e-8:

        if difference > 0:

            # Increase generators with available capacity
            available = P_max - power

        else:

            # Decrease generators above minimum limit
            available = power - P_min

        eligible = np.where(
            available > 1e-10
        )[0]

        if len(eligible) == 0:
            break

        adjustment = difference / len(eligible)

        for i in eligible:

            if difference > 0:

                change = min(
                    adjustment,
                    available[i]
                )

            else:

                change = max(
                    adjustment,
                    -available[i]
                )

            power[i] += change

        power = np.clip(
            power,
            P_min,
            P_max
        )

        difference = P_demand - np.sum(power)

    return power


# ==========================================
# 6. Initialize wolf population
# ==========================================

def initialize_wolves():

    wolves = []

    for _ in range(NUM_WOLVES):

        # Random generator outputs
        power = np.random.uniform(
            P_min,
            P_max
        )

        # Make total generation equal demand
        power = repair_solution(power)

        wolves.append(power)

    return np.array(wolves)


# ==========================================
# 7. Grey Wolf Optimizer
# ==========================================

def gwo():

    wolves = initialize_wolves()

    # Evaluate initial population
    print("\nINITIAL POPULATION FITNESS")
    print("-" * 60)

    for i, wolf in enumerate(wolves):

        print(
            f"Wolf {i + 1}: "
            f"Power = {np.round(wolf, 2)} MW | "
            f"Cost = {fitness(wolf):.2f}"
        )

    best_solution = None
    best_cost = float("inf")

    # Main GWO iterations
    for iteration in range(MAX_ITERATIONS):

        # Sort wolves based on cost
        wolves = sorted(
            wolves,
            key=fitness
        )

        # Identify alpha, beta and delta
        alpha = wolves[0]
        beta = wolves[1]
        delta = wolves[2]

        # Update best solution
        if fitness(alpha) < best_cost:

            best_solution = alpha.copy()
            best_cost = fitness(alpha)

        # Linearly decrease a from 2 to 0
        a_value = 2 - (
            2 * iteration / MAX_ITERATIONS
        )

        new_wolves = []

        for wolf in wolves:

            new_position = np.zeros(
                NUM_GENERATORS
            )

            for j in range(NUM_GENERATORS):

                # Alpha wolf influence
                r1 = np.random.random()
                r2 = np.random.random()

                A1 = 2 * a_value * r1 - a_value
                C1 = 2 * r2

                D_alpha = abs(
                    C1 * alpha[j] - wolf[j]
                )

                X1 = (
                    alpha[j]
                    - A1 * D_alpha
                )

                # Beta wolf influence
                r1 = np.random.random()
                r2 = np.random.random()

                A2 = 2 * a_value * r1 - a_value
                C2 = 2 * r2

                D_beta = abs(
                    C2 * beta[j] - wolf[j]
                )

                X2 = (
                    beta[j]
                    - A2 * D_beta
                )

                # Delta wolf influence
                r1 = np.random.random()
                r2 = np.random.random()

                A3 = 2 * a_value * r1 - a_value
                C3 = 2 * r2

                D_delta = abs(
                    C3 * delta[j] - wolf[j]
                )

                X3 = (
                    delta[j]
                    - A3 * D_delta
                )

                # Average three leader positions
                new_position[j] = (
                    X1 + X2 + X3
                ) / 3

            # Apply generator limits
            new_position = np.clip(
                new_position,
                P_min,
                P_max
            )

            # Satisfy power demand
            new_position = repair_solution(
                new_position
            )

            new_wolves.append(new_position)

        wolves = np.array(new_wolves)

        # Display best cost
        current_best = min(
            wolves,
            key=fitness
        )

        if fitness(current_best) < best_cost:

            best_solution = current_best.copy()
            best_cost = fitness(current_best)

        if iteration % 10 == 0:

            print(
                f"Iteration {iteration}: "
                f"Best Cost = {best_cost:.2f}"
            )

    return best_solution


# ==========================================
# 8. Run GWO
# ==========================================

if __name__ == "__main__":

    best_power = gwo()

    total_generation = np.sum(best_power)
    total_cost = generation_cost(best_power)

    print("\nOPTIMAL ECONOMIC LOAD DISPATCH")
    print("-" * 45)

    for i in range(NUM_GENERATORS):

        print(
            f"Generator {i + 1}: "
            f"{best_power[i]:.2f} MW"
        )

    print("-" * 45)

    print(
        f"Total Generation: "
        f"{total_generation:.2f} MW"
    )

    print(
        f"Power Demand: "
        f"{P_demand:.2f} MW"
    )

    print(
        f"Total Fuel Cost: "
        f"{total_cost:.2f}"
    )

    print(
        f"Final Fitness: "
        f"{fitness(best_power):.2f}"
    )
