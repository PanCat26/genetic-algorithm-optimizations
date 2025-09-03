import numpy as np
from typing import Tuple
from .base_ga import BaseGA

class RealValuedGA(BaseGA):
    def __init__(
        self,
        fitness_func,
        domain,
        **kwargs
    ):
        super().__init__(fitness_func, domain, **kwargs)
    
    def initialize_population(self) -> np.ndarray:
        """Initialize population with random real values within the domain"""
        x_range = self.domain['x_range']
        y_range = self.domain['y_range']
        
        x = np.random.uniform(x_range[0], x_range[1], self.population_size)
        y = np.random.uniform(y_range[0], y_range[1], self.population_size)
        
        return np.column_stack((x, y))
    
    def decode(self, individual: np.ndarray) -> Tuple[float, float]:
        """Return x, y coordinates directly"""
        return individual[0], individual[1]
    
    def arithmetic_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform arithmetic crossover"""
        alpha = np.random.random()
        child1 = alpha * parent1 + (1 - alpha) * parent2
        child2 = (1 - alpha) * parent1 + alpha * parent2
        return child1, child2
    
    def blx_alpha_crossover(self, parent1: np.ndarray, parent2: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """Perform BLX-α crossover"""
        # Calculate the range for each dimension
        min_vals = np.minimum(parent1, parent2)
        max_vals = np.maximum(parent1, parent2)
        range_vals = max_vals - min_vals
        
        # Expand the range by alpha
        min_vals = min_vals - alpha * range_vals
        max_vals = max_vals + alpha * range_vals
        
        # Generate children within the expanded range
        child1 = np.random.uniform(min_vals, max_vals)
        child2 = np.random.uniform(min_vals, max_vals)
        
        return child1, child2
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Randomly choose between arithmetic and BLX-α crossover"""
        if np.random.random() < 0.5:
            return self.arithmetic_crossover(parent1, parent2)
        else:
            return self.blx_alpha_crossover(parent1, parent2)
    
    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """Apply Gaussian mutation"""
        x_range = self.domain['x_range']
        y_range = self.domain['y_range']
        
        # Calculate mutation step size based on domain range
        x_step = (x_range[1] - x_range[0]) * 0.1
        y_step = (y_range[1] - y_range[0]) * 0.1
        
        # Apply mutation with probability mutation_rate
        if np.random.random() < self.mutation_rate:
            individual[0] += np.random.normal(0, x_step)
            individual[1] += np.random.normal(0, y_step)
            
            # Ensure values stay within domain
            individual[0] = np.clip(individual[0], x_range[0], x_range[1])
            individual[1] = np.clip(individual[1], y_range[0], y_range[1])
        
        return individual 