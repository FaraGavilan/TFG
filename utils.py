import numpy as np
from numba import njit

class GeometryUtils:
    """
    Clase estática que actúa como puente a las funciones compiladas con Numba.
    CORRECCIÓN: Gestionamos el reshape aquí (en Python puro) para que Numba
    siempre reciba matrices 2D y no falle al inferir tipos.
    """
    
    @staticmethod
    def calculate_perimeter(theta, r_matrix):
        # Pre-procesamiento en Python (Seguro)
        if r_matrix.ndim == 1:
            # Convertimos 1D [N] -> 2D [1, N]
            r_matrix = r_matrix.reshape((1, r_matrix.shape[0]))
        return _jit_calculate_perimeter(theta, r_matrix)

    @staticmethod
    def calculate_port_area(theta, r_matrix):
        # Pre-procesamiento en Python (Seguro)
        if r_matrix.ndim == 1:
            r_matrix = r_matrix.reshape((1, r_matrix.shape[0]))
        return _jit_calculate_port_area(theta, r_matrix)

# --- KERNELS COMPILADOS (Numba JIT) ---
# Ahora estas funciones son "tontas": asumen que SIEMPRE reciben 2D.

@njit(cache=True)
def _jit_calculate_perimeter(theta, r_matrix):
    # r_matrix YA ES 2D garantizado por el wrapper de arriba
    
    # Coordenadas polares -> cartesianas
    x = r_matrix * np.cos(theta)
    y = r_matrix * np.sin(theta)
    
    n_z, n_theta = r_matrix.shape
    perimeters = np.zeros(n_z)
    
    for i in range(n_z):
        dist_sum = 0.0
        for j in range(n_theta - 1):
            dx = x[i, j+1] - x[i, j]
            dy = y[i, j+1] - y[i, j]
            dist_sum += np.sqrt(dx*dx + dy*dy)
            
        # Cierre (último con primero)
        dx_close = x[i, 0] - x[i, -1]
        dy_close = y[i, 0] - y[i, -1]
        dist_sum += np.sqrt(dx_close*dx_close + dy_close*dy_close)
        
        perimeters[i] = dist_sum
        
    return perimeters

@njit(cache=True)
def _jit_calculate_port_area(theta, r_matrix):
    # r_matrix YA ES 2D garantizado
    
    d_theta = theta[1] - theta[0]
    n_z, n_theta = r_matrix.shape
    areas = np.zeros(n_z)
    
    for i in range(n_z):
        sq_sum = 0.0
        for j in range(n_theta):
            sq_sum += r_matrix[i, j]**2
        areas[i] = 0.5 * sq_sum * d_theta
        
    return areas