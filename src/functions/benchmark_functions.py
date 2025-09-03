import numpy as np

def himmelblau(x: float, y: float) -> float:
    """
    Himmelblau's function: f(x,y) = (x^2 + y - 11)^2 + (x + y^2 - 7)^2
    Domain: [-5, 5] × [-5, 5]
    Global minima: f(3,2) = f(-2.81,3.13) = f(-3.78,-3.28) = f(3.58,-1.85) = 0
    """
    return (x**2 + y - 11)**2 + (x + y**2 - 7)**2

def rosenbrock(x: float, y: float) -> float:
    """
    Rosenbrock function: f(x,y) = 100(y - x^2)^2 + (1 - x)^2
    Domain: [-2.048, 2.048] × [-2.048, 2.048]
    Global minimum: f(1,1) = 0
    """
    return 100 * (y - x**2)**2 + (1 - x)**2

def rastrigin(x: float, y: float) -> float:
    """
    2D Rastrigin function: f(x,y) = 20 + x^2 + y^2 - 10(cos(2πx) + cos(2πy))
    Domain: [-5.12, 5.12] × [-5.12, 5.12]
    Global minimum: f(0,0) = 0
    """
    return 20 + x**2 + y**2 - 10 * (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y))

def schaffer_n2(x: float, y: float) -> float:
    """
    Schaffer function N.2: f(x,y) = 0.5 + (sin^2(x^2 - y^2) - 0.5) / (1 + 0.001(x^2 + y^2))^2
    Domain: [-100, 100] × [-100, 100]
    Global minimum: f(0,0) = 0
    """
    return 0.5 + (np.sin(x**2 - y**2)**2 - 0.5) / (1 + 0.001 * (x**2 + y**2))**2

def get_function_domains():
    """
    Returns the domains for each function
    """
    return {
        'himmelblau': {
            'x_range': (-5, 5),
            'y_range': (-5, 5)
        },
        'rosenbrock': {
            'x_range': (-2.048, 2.048),
            'y_range': (-2.048, 2.048)
        },
        'rastrigin': {
            'x_range': (-5.12, 5.12),
            'y_range': (-5.12, 5.12)
        },
        'schaffer_n2': {
            'x_range': (-100, 100),
            'y_range': (-100, 100)
        }
    } 