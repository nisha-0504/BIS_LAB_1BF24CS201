
import random

# ==========================================
# 1. Define timetable problem
# ==========================================

days = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday"
]

PERIODS_PER_DAY = 4
TOTAL_SLOTS = len(days) * PERIODS_PER_DAY

classrooms = ["R1", "R2", "R3"]

# Subject, Teacher, Student Group

subjects = [
    ("Maths", "T1", "CSE-A"),
    ("Python", "T2", "CSE-A"),
    ("DBMS", "T3", "CSE-A"),
    ("Networks", "T1", "CSE-B"),
    ("Java", "T2", "CSE-B"),
    ("AI", "T4", "CSE-B"),
    ("OS", "T3", "CSE-A"),
    ("ML", "T4", "CSE-A")
]


# ==========================================
# 2. GEA parameters
# ==========================================

POPULATION_SIZE = 50
GENERATIONS = 300

MUTATION_RATE = 0.1
CROSSOVER_RATE = 0.8

ELITE_SIZE = 2


# ==========================================
# 3. Create chromosome
# ==========================================

def create_chromosome():

    chromosome = []

    for subject in subjects:

        # Gene 1: Time slot
        time_slot = random.randint(
            0, TOTAL_SLOTS - 1
        )

        # Gene 2: Classroom
        room = random.randint(
            0, len(classrooms) - 1
        )

        chromosome.extend([
            time_slot,
            room
        ])

    return chromosome


def create_population():

    return [
        create_chromosome()
        for _ in range(POPULATION_SIZE)
    ]


# ==========================================
# 4. Gene expression
# Convert chromosome into timetable
# ==========================================

def gene_expression(chromosome):

    timetable = []

    for i, subject in enumerate(subjects):

        time_gene = chromosome[2 * i]
        room_gene = chromosome[2 * i + 1]

        day_index = time_gene // PERIODS_PER_DAY
        period_index = time_gene % PERIODS_PER_DAY

        expressed_gene = {
            "subject": subject[0],
            "teacher": subject[1],
            "group": subject[2],
            "day": days[day_index],
            "period": period_index + 1,
            "slot": time_gene,
            "room": classrooms[room_gene]
        }

        timetable.append(expressed_gene)

    return timetable


# ==========================================
# 5. Calculate conflicts
# ==========================================

def calculate_conflicts(chromosome):

    timetable = gene_expression(chromosome)

    teacher_conflicts = 0
    group_conflicts = 0
    room_conflicts = 0

    for i in range(len(timetable)):

        for j in range(i + 1, len(timetable)):

            class1 = timetable[i]
            class2 = timetable[j]

            # Classes at same time
            if class1["slot"] == class2["slot"]:

                # Teacher conflict
                if class1["teacher"] == class2["teacher"]:
                    teacher_conflicts += 1

                # Student group conflict
                if class1["group"] == class2["group"]:
                    group_conflicts += 1

                # Classroom conflict
                if class1["room"] == class2["room"]:
                    room_conflicts += 1

    total_conflicts = (
        teacher_conflicts
        + group_conflicts
        + room_conflicts
    )

    return (
        total_conflicts,
        teacher_conflicts,
        group_conflicts,
        room_conflicts
    )


# ==========================================
# 6. Fitness evaluation
# ==========================================

def fitness(chromosome):

    conflicts = calculate_conflicts(chromosome)[0]

    # Lower conflicts = higher fitness
    return 1 / (1 + conflicts)


# ==========================================
# 7. Selection
# Tournament selection
# ==========================================

def selection(population):

    tournament = random.sample(
        population, 3
    )

    best = max(
        tournament,
        key=fitness
    )

    return best


# ==========================================
# 8. Crossover
# ==========================================

def crossover(parent1, parent2):

    if random.random() > CROSSOVER_RATE:
        return parent1.copy()

    point = random.randint(
        1, len(parent1) - 1
    )

    child = (
        parent1[:point]
        + parent2[point:]
    )

    return child


# ==========================================
# 9. Mutation
# ==========================================

def mutation(chromosome):

    chromosome = chromosome.copy()

    for i in range(len(chromosome)):

        if random.random() < MUTATION_RATE:

            # Time slot gene
            if i % 2 == 0:

                chromosome[i] = random.randint(
                    0, TOTAL_SLOTS - 1
                )

            # Classroom gene
            else:

                chromosome[i] = random.randint(
                    0, len(classrooms) - 1
                )

    return chromosome


# ==========================================
# 10. Gene Expression Algorithm
# ==========================================

def gene_expression_algorithm():

    population = create_population()

    # Print initial fitness evaluation
    print("\nINITIAL POPULATION FITNESS")
    print("-" * 70)

    for i, chromosome in enumerate(population):

        result = calculate_conflicts(chromosome)

        print(
            f"Individual {i + 1}: "
            f"Conflicts = {result[0]} | "
            f"Teacher = {result[1]} | "
            f"Group = {result[2]} | "
            f"Room = {result[3]} | "
            f"Fitness = {fitness(chromosome):.4f}"
        )

    best_solution = min(
        population,
        key=lambda chromosome: calculate_conflicts(chromosome)[0]
    )

    for generation in range(GENERATIONS):

        population.sort(
            key=lambda chromosome: calculate_conflicts(chromosome)[0]
        )

        # Elitism: preserve best chromosomes
        new_population = [
            chromosome.copy()
            for chromosome in population[:ELITE_SIZE]
        ]

        while len(new_population) < POPULATION_SIZE:

            parent1 = selection(population)
            parent2 = selection(population)

            child = crossover(parent1, parent2)

            child = mutation(child)

            new_population.append(child)

        population = new_population

        current_best = min(
            population,
            key=lambda chromosome: calculate_conflicts(chromosome)[0]
        )

        if calculate_conflicts(current_best)[0] < calculate_conflicts(best_solution)[0]:

            best_solution = current_best.copy()

        if generation % 20 == 0:

            result = calculate_conflicts(best_solution)

            print(
                f"Generation {generation}: "
                f"Conflicts = {result[0]}, "
                f"Fitness = {fitness(best_solution):.4f}"
            )

        # Stop if conflict-free
        if calculate_conflicts(best_solution)[0] == 0:
            break

    return best_solution


# ==========================================
# 11. Display final timetable
# ==========================================

def display_timetable(chromosome):

    timetable = gene_expression(chromosome)

    timetable.sort(
        key=lambda item: (
            item["slot"],
            item["room"]
        )
    )

    print("\nFINAL TIMETABLE")
    print("-" * 75)

    print(
        f"{'Day':<12}"
        f"{'Period':<10}"
        f"{'Subject':<12}"
        f"{'Teacher':<10}"
        f"{'Group':<12}"
        f"{'Room':<8}"
    )

    print("-" * 75)

    for item in timetable:

        print(
            f"{item['day']:<12}"
            f"{item['period']:<10}"
            f"{item['subject']:<12}"
            f"{item['teacher']:<10}"
            f"{item['group']:<12}"
            f"{item['room']:<8}"
        )

    result = calculate_conflicts(chromosome)

    print("-" * 75)

    print("Teacher Conflicts:", result[1])
    print("Student Group Conflicts:", result[2])
    print("Classroom Conflicts:", result[3])
    print("Total Conflicts:", result[0])
    print("Final Fitness:", round(fitness(chromosome), 4))


# ==========================================
# 12. Run program
# ==========================================

if __name__ == "__main__":

    best = gene_expression_algorithm()

    display_timetable(best)
