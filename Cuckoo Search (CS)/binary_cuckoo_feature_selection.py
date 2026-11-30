
import numpy as np
import random

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score


# ==========================================
# 1. Load dataset
# ==========================================

data = load_breast_cancer()

X = data.data
y = data.target

feature_names = data.feature_names

num_features = X.shape[1]

print("Dataset loaded successfully")
print("Total samples:", X.shape[0])
print("Total features:", num_features)


# ==========================================
# 2. Preprocess dataset
# ==========================================

# Split into training and temporary data
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

# Split temporary data into validation and test
X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nTraining samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))


# ==========================================
# 3. Initialize BCS parameters
# ==========================================

NUM_NESTS = 10
DISCOVERY_PROBABILITY = 0.25
MAX_ITERATIONS = 20

# Feature penalty
LAMBDA = 0.01

# Lévy flight parameters
BETA = 1.5


# ==========================================
# 4. Create classifier
# ==========================================

def create_classifier():

    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            random_state=42
        )
    )


# ==========================================
# 5. Binary nest initialization
# ==========================================

def create_nest():

    # 1 = feature selected
    # 0 = feature not selected

    nest = np.random.randint(
        0, 2, num_features
    )

    # Ensure at least one feature is selected
    if np.sum(nest) == 0:
        nest[random.randint(0, num_features - 1)] = 1

    return nest


def initialize_population():

    return np.array([
        create_nest()
        for _ in range(NUM_NESTS)
    ])


# ==========================================
# 6. Fitness evaluation
# ==========================================

def evaluate_nest(nest):

    selected_indices = np.where(nest == 1)[0]

    # Ensure at least one feature
    if len(selected_indices) == 0:
        return 0.0, 0.0

    # Select corresponding features
    X_train_selected = X_train[:, selected_indices]
    X_val_selected = X_val[:, selected_indices]

    # Train classifier
    model = create_classifier()

    model.fit(
        X_train_selected,
        y_train
    )

    # Calculate validation accuracy
    predictions = model.predict(
        X_val_selected
    )

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    # Feature selection penalty
    feature_ratio = (
        len(selected_indices) / num_features
    )

    # Fitness: maximize accuracy and minimize features
    fitness = accuracy - LAMBDA * feature_ratio

    return fitness, accuracy


# ==========================================
# 7. Lévy flight
# ==========================================

def levy_flight():

    # Mantegna's algorithm

    sigma = (
        (
            np.math.gamma(1 + BETA)
            * np.sin(np.pi * BETA / 2)
        )
        /
        (
            np.math.gamma((1 + BETA) / 2)
            * BETA
            * 2 ** ((BETA - 1) / 2)
        )
    ) ** (1 / BETA)

    u = np.random.normal(
        0, sigma, num_features
    )

    v = np.random.normal(
        0, 1, num_features
    )

    step = u / (
        np.abs(v) ** (1 / BETA)
    )

    return step


# ==========================================
# 8. Convert continuous solution to binary
# ==========================================

def binary_conversion(solution):

    # Sigmoid converts values into probabilities
    probabilities = 1 / (
        1 + np.exp(-np.clip(solution, -20, 20))
    )

    binary_solution = (
        np.random.random(num_features)
        < probabilities
    ).astype(int)

    # At least one feature must be selected
    if np.sum(binary_solution) == 0:

        index = np.argmax(probabilities)

        binary_solution[index] = 1

    return binary_solution


# ==========================================
# 9. Binary Cuckoo Search
# ==========================================

def binary_cuckoo_search():

    # Initialize nests
    nests = initialize_population()

    # Evaluate initial fitness
    fitness_values = []
    accuracies = []

    print("\nINITIAL NEST FITNESS")
    print("-" * 50)

    for i, nest in enumerate(nests):

        fit, acc = evaluate_nest(nest)

        fitness_values.append(fit)
        accuracies.append(acc)

        print(
            f"Nest {i + 1}: "
            f"Features = {np.sum(nest)}, "
            f"Accuracy = {acc:.4f}, "
            f"Fitness = {fit:.4f}"
        )

    fitness_values = np.array(fitness_values)
    accuracies = np.array(accuracies)

    # Identify best nest
    best_index = np.argmax(fitness_values)

    best_nest = nests[best_index].copy()
    best_fitness = fitness_values[best_index]
    best_accuracy = accuracies[best_index]

    # ======================================
    # Main iterations
    # ======================================

    for iteration in range(MAX_ITERATIONS):

        for i in range(NUM_NESTS):

            # Select a random nest
            current_nest = nests[i].copy()

            # Generate Lévy flight
            step = levy_flight()

            # Move toward the best nest
            new_solution = (
                current_nest
                + step * (current_nest - best_nest)
            )

            # Convert to binary
            new_nest = binary_conversion(
                new_solution
            )

            # Evaluate new nest
            new_fitness, new_accuracy = evaluate_nest(
                new_nest
            )

            # Select a random nest for replacement
            j = random.randint(
                0, NUM_NESTS - 1
            )

            # Replace if new solution is better
            if new_fitness > fitness_values[j]:

                nests[j] = new_nest.copy()

                fitness_values[j] = new_fitness
                accuracies[j] = new_accuracy

        # ==================================
        # Abandon worst nests
        # ==================================

        number_abandoned = max(
            1,
            int(DISCOVERY_PROBABILITY * NUM_NESTS)
        )

        # Sort nests by fitness
        sorted_indices = np.argsort(
            fitness_values
        )

        worst_indices = sorted_indices[
            :number_abandoned
        ]

        for index in worst_indices:

            # Generate new random nest
            new_nest = create_nest()

            new_fitness, new_accuracy = evaluate_nest(
                new_nest
            )

            nests[index] = new_nest.copy()

            fitness_values[index] = new_fitness
            accuracies[index] = new_accuracy

        # ==================================
        # Update best nest
        # ==================================

        current_best_index = np.argmax(
            fitness_values
        )

        if fitness_values[current_best_index] > best_fitness:

            best_nest = nests[
                current_best_index
            ].copy()

            best_fitness = fitness_values[
                current_best_index
            ]

            best_accuracy = accuracies[
                current_best_index
            ]

        print(
            f"Iteration {iteration + 1}: "
            f"Best Fitness = {best_fitness:.4f}, "
            f"Accuracy = {best_accuracy:.4f}, "
            f"Features = {np.sum(best_nest)}"
        )

    return best_nest, best_fitness, best_accuracy


# ==========================================
# 10. Run algorithm
# ==========================================

if __name__ == "__main__":

    best_nest, best_fitness, best_accuracy = (
        binary_cuckoo_search()
    )

    # Get selected feature indices
    selected_indices = np.where(
        best_nest == 1
    )[0]

    selected_features = feature_names[
        selected_indices
    ]

    print("\nBEST FEATURE SUBSET")
    print("-" * 50)

    for feature in selected_features:
        print(feature)

    print("\nNumber of selected features:",
          len(selected_features))

    print("Best validation accuracy:",
          round(best_accuracy * 100, 2), "%")

    print("Best fitness:",
          round(best_fitness, 4))

    # ======================================
    # 11. Final test evaluation
    # ======================================

    X_train_final = X_train[:, selected_indices]
    X_test_final = X_test[:, selected_indices]

    final_model = create_classifier()

    final_model.fit(
        X_train_final,
        y_train
    )

    test_predictions = final_model.predict(
        X_test_final
    )

    test_accuracy = accuracy_score(
        y_test,
        test_predictions
    )

    print("\nFINAL TEST RESULTS")
    print("-" * 50)

    print(
        "Test Accuracy:",
        round(test_accuracy * 100, 2),
        "%"
    )

    print(
        "Selected Features:",
        len(selected_features),
        "/",
        num_features
    )
