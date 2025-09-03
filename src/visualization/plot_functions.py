import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from src.functions.benchmark_functions import rastrigin, schaffer_n2, get_function_domains

def create_meshgrid(func_name: str, n_points: int = 100):
    """
    Create a meshgrid for the given function's domain
    """
    domains = get_function_domains()
    domain = domains[func_name]
    
    x = np.linspace(domain['x_range'][0], domain['x_range'][1], n_points)
    y = np.linspace(domain['y_range'][0], domain['y_range'][1], n_points)
    return np.meshgrid(x, y)

def plot_contour(func_name: str, ax=None):
    """
    Create a 2D contour plot of the function
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 8))
    
    X, Y = create_meshgrid(func_name)
    
    if func_name == 'rastrigin':
        Z = rastrigin(X, Y)
    else:  # schaffer_n2
        Z = schaffer_n2(X, Y)
    
    contour = ax.contourf(X, Y, Z, levels=50, cmap='viridis')
    plt.colorbar(contour, ax=ax)
    ax.set_title(f'{func_name.capitalize()} Function Contour Plot')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    return ax

def plot_surface(func_name: str, ax=None):
    """
    Create a 3D surface plot of the function
    """
    if ax is None:
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
    
    X, Y = create_meshgrid(func_name)
    
    if func_name == 'rastrigin':
        Z = rastrigin(X, Y)
    else:  # schaffer_n2
        Z = schaffer_n2(X, Y)
    
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', edgecolor='none')
    plt.colorbar(surf, ax=ax)
    ax.set_title(f'{func_name.capitalize()} Function Surface Plot')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('f(x,y)')
    return ax

def plot_all_functions():
    """
    Create both contour and surface plots for all functions
    """
    functions = ['rastrigin', 'schaffer_n2']
    
    # Create contour plots
    fig_contour, axes_contour = plt.subplots(1, 2, figsize=(20, 8))
    for ax, func in zip(axes_contour, functions):
        plot_contour(func, ax)
    plt.tight_layout()
    plt.savefig('out/plots/contour_plots.png')
    plt.close()
    
    # Create surface plots
    fig_surface = plt.figure(figsize=(20, 8))
    for i, func in enumerate(functions, 1):
        ax = fig_surface.add_subplot(1, 2, i, projection='3d')
        plot_surface(func, ax)
    plt.tight_layout()
    plt.savefig('out/plots/surface_plots.png')
    plt.close() 