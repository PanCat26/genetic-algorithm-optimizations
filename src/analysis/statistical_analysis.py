import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Dict, Any

class StatisticalAnalysis:
    def __init__(self):
        self.results = []
    
    def add_result(self, config: Dict[str, Any], best_fitness: float):
        """Add a result from a single run"""
        self.results.append({
            'encoding': config['encoding'],
            'crossover': config['crossover'],
            'mutation_rate': config['mutation_rate'],
            'crossover_rate': config['crossover_rate'],
            'population_size': config['population_size'],
            'best_fitness': best_fitness
        })
    
    def get_summary_statistics(self) -> pd.DataFrame:
        """Calculate summary statistics for each configuration"""
        df = pd.DataFrame(self.results)
        summary = df.groupby(['encoding', 'crossover']).agg({
            'best_fitness': ['mean', 'std', 'min', 'max']
        }).round(6)
        return summary
    
    def perform_statistical_tests(self) -> Dict[str, float]:
        """Perform statistical tests to compare configurations"""
        df = pd.DataFrame(self.results)
        
        # Perform ANOVA test
        groups = [group['best_fitness'].values for name, group in df.groupby(['encoding', 'crossover'])]
        f_stat, p_value = stats.f_oneway(*groups)
        
        # Perform pairwise t-tests
        pairwise_tests = {}
        configs = df[['encoding', 'crossover']].drop_duplicates().values
        
        for i, (enc1, cross1) in enumerate(configs):
            for enc2, cross2 in configs[i+1:]:
                group1 = df[(df['encoding'] == enc1) & (df['crossover'] == cross1)]['best_fitness']
                group2 = df[(df['encoding'] == enc2) & (df['crossover'] == cross2)]['best_fitness']
                
                t_stat, p_val = stats.ttest_ind(group1, group2)
                key = f"{enc1}_{cross1}_vs_{enc2}_{cross2}"
                pairwise_tests[key] = p_val
        
        return {
            'anova_p_value': p_value,
            'pairwise_tests': pairwise_tests
        }
    
    def plot_results(self, save_path: str = 'ga_comparison.png'):
        """Create box plots to visualize the results"""
        plt.figure(figsize=(12, 6))
        df = pd.DataFrame(self.results)
        
        # Create box plot
        sns.boxplot(data=df, x='encoding', y='best_fitness', hue='crossover')
        plt.title('Comparison of GA Configurations')
        plt.xlabel('Encoding Type')
        plt.ylabel('Best Fitness')
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(save_path)
        plt.close()
    
    def plot_convergence(self, convergence_data: Dict[str, List[float]], save_path: str = 'convergence.png'):
        """Plot convergence curves for different configurations"""
        plt.figure(figsize=(12, 6))
        
        for config, history in convergence_data.items():
            plt.plot(history, label=config)
        
        plt.title('Convergence of Different GA Configurations')
        plt.xlabel('Generation')
        plt.ylabel('Best Fitness')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        
        # Save the plot
        plt.savefig(save_path)
        plt.close() 