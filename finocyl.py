import numpy as np
from numba import njit
from .base import GrainSegment
from ..utils import GeometryUtils

# --- KERNELS JIT (Los mismos de antes) ---
@njit(cache=True)
def _jit_finocyl_profile_1d(n_theta, r_inner, n_fins, fins_depth, fins_width):
    theta = np.linspace(0, 2*np.pi, n_theta)
    theta = theta[:-1]
    r_profile = np.full(n_theta-1, r_inner)
    for k in range(n_fins):
        center = 2*np.pi * k / n_fins
        for i in range(len(theta)):
            val = theta[i] - center + np.pi
            delta = (val % (2*np.pi)) - np.pi
            if np.abs(delta) <= fins_width/2:
                r_profile[i] += fins_depth
    return theta, r_profile

@njit(cache=True)
def _jit_finocyl_matrix_3d(n_z, n_theta, L, r_inner, n_fins, fins_depth, fins_width):
    theta = np.linspace(0, 2*np.pi, n_theta + 1)[:-1]
    z = np.linspace(0, L, n_z)
    r_matrix = np.empty((n_z, n_theta))
    for i in range(n_z):
        depth_factor = z[i] / L
        current_depth = depth_factor * fins_depth
        for j in range(n_theta):
            r_matrix[i, j] = r_inner
            is_fin = False
            for k in range(n_fins):
                center = 2*np.pi * k / n_fins
                val = theta[j] - center + np.pi
                delta = (val % (2*np.pi)) - np.pi
                if np.abs(delta) <= fins_width/2:
                    is_fin = True
                    break
            if is_fin:
                r_matrix[i, j] += current_depth
    return theta, r_matrix

# --- CLASES OOP ---

class FinocylSegment(GrainSegment):
    def __init__(self, L, r_inner, r_outer, n_fins, fins_depth, fins_width):
        self.L, self.r_inner, self.r_outer = L, r_inner, r_outer
        self.n_fins, self.fins_depth, self.fins_width = n_fins, fins_depth, fins_width

    def get_initial_port_volume(self, n_theta=360):
        theta, r_profile = _jit_finocyl_profile_1d(n_theta+1, self.r_inner, self.n_fins, self.fins_depth, self.fins_width)
        r_profile = np.minimum(r_profile, self.r_outer)
        return GeometryUtils.calculate_port_area(theta, r_profile)[0] * self.L

    def get_burning_area(self, web_burned, n_theta=360):
        theta, r_profile = _jit_finocyl_profile_1d(n_theta+1, self.r_inner, self.n_fins, self.fins_depth, self.fins_width)
        r_profile += web_burned
        if r_profile.min() >= self.r_outer: return 0.0
        np.minimum(r_profile, self.r_outer, out=r_profile)
        return GeometryUtils.calculate_perimeter(theta, r_profile)[0] * self.L

    def get_port_area(self, web_burned, n_theta=360):
        """Calcula el área transversal hueca (para flujo másico)."""
        theta, r_profile = _jit_finocyl_profile_1d(n_theta+1, self.r_inner, self.n_fins, self.fins_depth, self.fins_width)
        r_profile += web_burned
        # Clamping
        np.minimum(r_profile, self.r_outer, out=r_profile)
        # Usamos la utilidad JIT de área
        return GeometryUtils.calculate_port_area(theta, r_profile)[0]


class FinocylTransitionSegment(GrainSegment):
    def __init__(self, L, r_inner, r_outer, n_fins, fins_depth, fins_width):
        self.L, self.r_inner, self.r_outer = L, r_inner, r_outer
        self.n_fins, self.fins_depth, self.fins_width = n_fins, fins_depth, fins_width

    @classmethod
    def from_segments(cls, bates_seg, finocyl_seg, L_transicion):
        return cls(L_transicion, bates_seg.r_inner, bates_seg.r_outer,
                   finocyl_seg.n_fins, finocyl_seg.fins_depth, finocyl_seg.fins_width)

    def get_initial_port_volume(self, n_z=50, n_theta=360):
        theta, r_matrix = _jit_finocyl_matrix_3d(n_z, n_theta, self.L, self.r_inner, self.n_fins, self.fins_depth, self.fins_width)
        np.minimum(r_matrix, self.r_outer, out=r_matrix)
        avg_area = np.mean(GeometryUtils.calculate_port_area(theta, r_matrix))
        return avg_area * self.L

    def get_burning_area(self, web_burned, n_z=20, n_theta=360):
        theta, r_matrix = _jit_finocyl_matrix_3d(n_z, n_theta, self.L, self.r_inner, self.n_fins, self.fins_depth, self.fins_width)
        r_matrix += web_burned
        if r_matrix.min() >= self.r_outer: return 0.0
        np.minimum(r_matrix, self.r_outer, out=r_matrix)
        perimetros = GeometryUtils.calculate_perimeter(theta, r_matrix)
        is_wall = (r_matrix >= self.r_outer - 1e-9).all(axis=1)
        perimetros[is_wall] = 0.0
        return np.mean(perimetros) * self.L
        
    def get_port_area(self, web_burned, n_z=20, n_theta=360):
        # Promedio del área de paso a lo largo de la transición
        theta, r_matrix = _jit_finocyl_matrix_3d(n_z, n_theta, self.L, self.r_inner, self.n_fins, self.fins_depth, self.fins_width)
        r_matrix += web_burned
        np.minimum(r_matrix, self.r_outer, out=r_matrix)
        areas = GeometryUtils.calculate_port_area(theta, r_matrix)
        return np.mean(areas)