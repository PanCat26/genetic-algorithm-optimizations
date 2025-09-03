from abc import ABC, abstractmethod
import numpy as np
from typing import Callable, Tuple, List, Dict, Any

class BaseGA(ABC):
    def __init__(
        self,
        fitness_func: Callable[[float, float], float],
        domain: Dict[str, Tuple[float, float]],
        population_size: int = 100,
        n_generations: int = 100,
        mutation_rate: float = 0.1,
        crossover_rate: float = 0.8
    ):
        self.fitness_func = fitness_func
        self.domain = domain
        self.population_size = population_size
        self.n_generations = n_generations
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.best_fitness_history = []
        self.mean_fitness_history = []
        
    @abstractmethod
    def initialize_population(self) -> np.ndarray:
        """Initialize the population based on the encoding type"""
        pass
    
    @abstractmethod
    def decode(self, individual: np.ndarray) -> Tuple[float, float]:
        """Decode the individual to get x, y coordinates"""
        pass
    
    @abstractmethod
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform crossover between two parents"""
        pass
    
    @abstractmethod
    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """Mutate an individual"""
        pass
    
    def evaluate_fitness(self, individual: np.ndarray) -> float:
        """Evaluate the fitness of an individual"""
        x, y = self.decode(individual)
        return self.fitness_func(x, y)
    
    def select_parents(self, fitness_values: np.ndarray) -> np.ndarray:
        """Select parents using tournament selection"""
        tournament_size = 3
        selected_indices = []
        
        for _ in range(self.population_size):
            # Randomly select tournament_size individuals
            tournament_indices = np.random.choice(
                len(fitness_values),
                size=tournament_size,
                replace=False
            )
            # Select the best individual from the tournament
            winner_idx = tournament_indices[np.argmin(fitness_values[tournament_indices])]
            selected_indices.append(winner_idx)
            
        return np.array(selected_indices)
    
    def run(self) -> Dict[str, Any]:
        """Run the genetic algorithm"""
        # Initialize population
        population = self.initialize_population()
        
        for generation in range(self.n_generations):
            # Evaluate fitness
            fitness_values = np.array([self.evaluate_fitness(ind) for ind in population])
            
            # Store statistics
            self.best_fitness_history.append(np.min(fitness_values))
            self.mean_fitness_history.append(np.mean(fitness_values))
            
            # Select parents
            parent_indices = self.select_parents(fitness_values)
            
            # Create new population
            new_population = []
            for i in range(0, self.population_size, 2):
                if i + 1 < self.population_size:
                    parent1 = population[parent_indices[i]]
                    parent2 = population[parent_indices[i + 1]]
                    
                    # Crossover
                    if np.random.random() < self.crossover_rate:
                        child1, child2 = self.crossover(parent1, parent2)
                    else:
                        child1, child2 = parent1.copy(), parent2.copy()
                    
                    # Mutation
                    if np.random.random() < self.mutation_rate:
                        child1 = self.mutate(child1)
                    if np.random.random() < self.mutation_rate:
                        child2 = self.mutate(child2)
                    
                    new_population.extend([child1, child2])
                else:
                    new_population.append(population[parent_indices[i]])
            
            population = np.array(new_population)
        
        # Get best solution
        final_fitness = np.array([self.evaluate_fitness(ind) for ind in population])
        best_idx = np.argmin(final_fitness)
        best_individual = population[best_idx]
        best_x, best_y = self.decode(best_individual)
        
        return {
            'best_fitness': final_fitness[best_idx],
            'best_solution': (best_x, best_y),
            'best_fitness_history': self.best_fitness_history,
            'mean_fitness_history': self.mean_fitness_history
        } 