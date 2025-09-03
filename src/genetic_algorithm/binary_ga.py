import numpy as np
from typing import Tuple
from .base_ga import BaseGA

class BinaryGA(BaseGA):
    def __init__(
        self,
        fitness_func,
        domain,
        bits_per_variable: int = 16,
        **kwargs
    ):
        super().__init__(fitness_func, domain, **kwargs)
        self.bits_per_variable = bits_per_variable
        self.total_bits = 2 * bits_per_variable  # 2 variables (x, y)
        
    def initialize_population(self) -> np.ndarray:
        """Initialize population with random binary strings"""
        return np.random.randint(2, size=(self.population_size, self.total_bits))
    
    def decode(self, individual: np.ndarray) -> Tuple[float, float]:
        """Convert binary string to x, y coordinates"""
        # Split individual into x and y parts
        x_bits = individual[:self.bits_per_variable]
        y_bits = individual[self.bits_per_variable:]
        
        # Convert binary to decimal
        x_decimal = int(''.join(map(str, x_bits)), 2)
        y_decimal = int(''.join(map(str, y_bits)), 2)
        
        # Map to domain
        x_range = self.domain['x_range']
        y_range = self.domain['y_range']
        
        x = x_range[0] + (x_range[1] - x_range[0]) * x_decimal / (2**self.bits_per_variable - 1)
        y = y_range[0] + (y_range[1] - y_range[0]) * y_decimal / (2**self.bits_per_variable - 1)
        
        return x, y
    
    def one_point_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform one-point crossover"""
        point = np.random.randint(1, self.total_bits)
        child1 = np.concatenate([parent1[:point], parent2[point:]])
        child2 = np.concatenate([parent2[:point], parent1[point:]])
        return child1, child2
    
    def two_point_crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Perform two-point crossover"""
        points = sorted(np.random.choice(self.total_bits, 2, replace=False))
        child1 = np.concatenate([parent1[:points[0]], parent2[points[0]:points[1]], parent1[points[1]:]])
        child2 = np.concatenate([parent2[:points[0]], parent1[points[0]:points[1]], parent2[points[1]:]])
        return child1, child2
    
    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Randomly choose between one-point and two-point crossover"""
        if np.random.random() < 0.5:
            return self.one_point_crossover(parent1, parent2)
        else:
            return self.two_point_crossover(parent1, parent2)
    
    def mutate(self, individual: np.ndarray) -> np.ndarray:
        """Flip bits with probability mutation_rate"""
        mutation_mask = np.random.random(self.total_bits) < self.mutation_rate
        individual[mutation_mask] = 1 - individual[mutation_mask]  # Flip bits
        return individual 