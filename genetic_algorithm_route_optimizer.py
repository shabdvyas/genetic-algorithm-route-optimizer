"""Genetic algorithm for the travelling salesman problem.

A population of candidate routes evolves over generations:
fitter (shorter) routes are selected by tournament, combined
with order crossover, and mutated by swapping two cities.
The best route ever seen is preserved through elitism.
"""

import math
import random

CITIES = {
    "Delhi": (28.61, 77.21), "Mumbai": (19.08, 72.88),
    "Jaipur": (26.91, 75.79), "Ahmedabad": (23.02, 72.57),
    "Indore": (22.72, 75.86), "Bhopal": (23.26, 77.41),
    "Surat": (21.17, 72.83), "Udaipur": (24.58, 73.68),
    "Kota": (25.21, 75.86), "Nagpur": (21.15, 79.09),
}


def distance(a, b):
    """Approximate kilometres between two lat/lon points."""
    lat1, lon1 = map(math.radians, a)
    lat2, lon2 = map(math.radians, b)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))


def route_length(route, cities):
    """Total round-trip length of a route (returns to the start)."""
    total = 0.0
    for i, name in enumerate(route):
        total += distance(cities[name], cities[route[(i + 1) % len(route)]])
    return total


def tournament(population, fitness, rng, size=3):
    """Pick the fittest of a random sample of candidates."""
    contenders = rng.sample(range(len(population)), size)
    winner = max(contenders, key=lambda i: fitness[i])
    return population[winner]


def order_crossover(parent_a, parent_b, rng):
    """OX crossover: copy a slice of A, fill the rest in B's order."""
    n = len(parent_a)
    start, end = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[start:end + 1] = parent_a[start:end + 1]
    fill = [city for city in parent_b if city not in child]
    pos = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[pos]
            pos += 1
    return child


def mutate(route, rng, rate=0.25):
    """With probability rate, swap two cities in the route."""
    route = list(route)
    if rng.random() < rate:
        i, j = rng.sample(range(len(route)), 2)
        route[i], route[j] = route[j], route[i]
    return route


def evolve(cities, generations=120, population_size=60, seed=7):
    """Run the genetic algorithm; return (best_route, history)."""
    rng = random.Random(seed)
    names = list(cities)
    population = [rng.sample(names, len(names)) for _ in range(population_size)]
    history = []
    best_route, best_length = None, float("inf")
    for _ in range(generations):
        lengths = [route_length(r, cities) for r in population]
        fitness = [1.0 / length for length in lengths]
        gen_best = min(range(len(population)), key=lambda i: lengths[i])
        if lengths[gen_best] < best_length:
            best_length = lengths[gen_best]
            best_route = list(population[gen_best])
        history.append(best_length)
        # Elitism: carry the two shortest routes into the next generation.
        ranked = sorted(range(len(population)), key=lambda i: lengths[i])
        next_population = [list(population[i]) for i in ranked[:2]]
        while len(next_population) < population_size:
            parent_a = tournament(population, fitness, rng)
            parent_b = tournament(population, fitness, rng)
            child = order_crossover(parent_a, parent_b, rng)
            next_population.append(mutate(child, rng))
        population = next_population
    return best_route, history


def main():
    route, history = evolve(CITIES)
    print("Genetic Algorithm Route Optimizer")
    print("=" * 40)
    for gen in (0, 29, 59, 89, 119):
        print(f"generation {gen + 1:3d}: best {history[gen]:,.0f} km")
    print("\nBest route found:")
    print(" -> ".join(route + [route[0]]))
    print(f"Total distance: {route_length(route, CITIES):,.0f} km "
          f"across {len(route)} cities")


if __name__ == "__main__":
    main()
