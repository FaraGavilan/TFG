import numpy as np
from .base import GrainSegment

class BatesSegment(GrainSegment):
    def __init__(self, L, r_inner, r_outer):
        self.L = L
        self.r_inner = r_inner
        self.r_outer = r_outer

    def get_initial_port_volume(self):
        return (np.pi * self.r_inner**2) * self.L

    def get_burning_area(self, web_burned):
        r_now = self.r_inner + web_burned
        if r_now >= self.r_outer: return 0.0
        return (2 * np.pi * r_now) * self.L

    def get_port_area(self, web_burned):
        # El área de paso es el círculo interior actual
        r_now = self.r_inner + web_burned
        if r_now >= self.r_outer:
            return np.pi * (self.r_outer**2) # Ya es todo hueco
        return np.pi * (r_now**2)