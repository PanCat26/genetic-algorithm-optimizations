import numpy as np
import os
import pandas as pd
from src.functions.benchmark_functions import rastrigin, schaffer_n2, get_function_domains
from src.genetic_algorithm.binary_ga import BinaryGA
from src.genetic_algorithm.real_valued_ga import RealValuedGA
from src.analysis.statistical_analysis import StatisticalAnalysis
from src.visualization.plot_functions import plot_all_functions

def create_output_dirs():
    """Create output directories if they don't exist"""
    os.makedirs('out', exist_ok=True)
    os.makedirs('out/plots', exist_ok=True)
    os.makedirs('out/results', exist_ok=True)

def append_results_to_csv(analysis, filename):
    df = pd.DataFrame(analysis.results)
    file_exists = os.path.isfile(filename)
    df.to_csv(filename, mode='a', header=not file_exists, index=False)

def run_experiment(
    fitness_func,
    domain,
    n_runs: int = 30,
    population_size: int = 100,
    n_generations: int = 100,
    mutation_rate: float = 0.1,
    crossover_rate: float = 0.8
):
    """Run experiments for all GA configurations"""
    analysis = StatisticalAnalysis()
    convergence_data = {}
    
    # Define configurations with all parameters
    configs = [
        {
            'encoding': 'binary',
            'crossover': 'one_point',
            'mutation_rate': mutation_rate,
            'crossover_rate': crossover_rate,
            'population_size': population_size
        },
        {
            'encoding': 'binary',
            'crossover': 'two_point',
            'mutation_rate': mutation_rate,
            'crossover_rate': crossover_rate,
            'population_size': population_size
        },
        {
            'encoding': 'real',
            'crossover': 'arithmetic',
            'mutation_rate': mutation_rate,
            'crossover_rate': crossover_rate,
            'population_size': population_size
        },
        {
            'encoding': 'real',
            'crossover': 'blx_alpha',
            'mutation_rate': mutation_rate,
            'crossover_rate': crossover_rate,
            'population_size': population_size
        }
    ]
    
    # Run experiments for each configuration
    for config in configs:
        config_name = f"{config['encoding']}_{config['crossover']}"
        best_fitnesses = []
        convergence_history = []
        
        for run in range(n_runs):
            # Create GA instance
            if config['encoding'] == 'binary':
                ga = BinaryGA(
                    fitness_func=fitness_func,
                    domain=domain,
                    population_size=population_size,
                    n_generations=n_generations,
                    mutation_rate=mutation_rate,
                    crossover_rate=crossover_rate
                )
            else:  # real-valued
                ga = RealValuedGA(
                    fitness_func=fitness_func,
                    domain=domain,
                    population_size=population_size,
                    n_generations=n_generations,
                    mutation_rate=mutation_rate,
                    crossover_rate=crossover_rate
                )
            
            # Run GA
            result = ga.run()
            best_fitnesses.append(result['best_fitness'])
            
            # Store convergence history for the first run
            if run == 0:
                convergence_history = result['best_fitness_history']
        
        # Add results to analysis
        for fitness in best_fitnesses:
            analysis.add_result(config, fitness)
        
        # Store convergence data
        convergence_data[config_name] = convergence_history
    
    return analysis, convergence_data

def main():
    # Create output directories
    create_output_dirs()
    
    # Plot the benchmark functions
    plot_all_functions()
    
    # Get function domains
    domains = get_function_domains()
    
    # Run experiments for Rastrigin function
    print("\nRunning experiments for Rastrigin function...")
    rastrigin_analysis, rastrigin_convergence = run_experiment(
        fitness_func=rastrigin,
        domain=domains['rastrigin']
    )
    
    # Print results for Rastrigin
    print("\nRastrigin Function Results:")
    print("\nSummary Statistics:")
    print(rastrigin_analysis.get_summary_statistics())
    
    print("\nStatistical Tests:")
    stats = rastrigin_analysis.perform_statistical_tests()
    print(f"ANOVA p-value: {stats['anova_p_value']:.6f}")
    print("\nPairwise t-tests:")
    for test, p_value in stats['pairwise_tests'].items():
        print(f"{test}: p-value = {p_value:.6f}")
    
    # Plot results for Rastrigin
    rastrigin_analysis.plot_results('out/plots/rastrigin_comparison.png')
    rastrigin_analysis.plot_convergence(rastrigin_convergence, 'out/plots/rastrigin_convergence.png')
    append_results_to_csv(rastrigin_analysis, 'out/results/rastrigin_results.csv')
    
    # Run experiments for Schaffer N.2 function
    print("\nRunning experiments for Schaffer N.2 function...")
    schaffer_analysis, schaffer_convergence = run_experiment(
        fitness_func=schaffer_n2,
        domain=domains['schaffer_n2']
    )
    
    # Print results for Schaffer
    print("\nSchaffer N.2 Function Results:")
    print("\nSummary Statistics:")
    print(schaffer_analysis.get_summary_statistics())
    
    print("\nStatistical Tests:")
    stats = schaffer_analysis.perform_statistical_tests()
    print(f"ANOVA p-value: {stats['anova_p_value']:.6f}")
    print("\nPairwise t-tests:")
    for test, p_value in stats['pairwise_tests'].items():
        print(f"{test}: p-value = {p_value:.6f}")
    
    # Plot results for Schaffer
    schaffer_analysis.plot_results('out/plots/schaffer_comparison.png')
    schaffer_analysis.plot_convergence(schaffer_convergence, 'out/plots/schaffer_convergence.png')
    append_results_to_csv(schaffer_analysis, 'out/results/schaffer_results.csv')

if __name__ == "__main__":
    main() 