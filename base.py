class GrainSegment:
    """Clase base abstracta para segmentos de grano."""
    def get_initial_port_volume(self): 
        raise NotImplementedError
    
    def get_burning_area(self, web_burned): 
        raise NotImplementedError

    def get_port_area(self, web_burned):
        """Devuelve el área transversal de paso de flujo (Port Area) en m^2."""
        raise NotImplementedError