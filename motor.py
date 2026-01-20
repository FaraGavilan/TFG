import numpy as np

class RocketMotor:
    def __init__(self, grains, config):
        self.grains = grains # Lista de segmentos [Finocyl, Trans, Bates]
        self.config = config
        
        # Propelente
        self.a = config.get('a', 3.0e-5)
        self.n = config.get('n', 0.35)
        self.rho = config.get('rho', 1650.0)
        
        # Eficiencias
        self.eta_comb = config.get('eta_comb', 0.95)
        self.eta_nozzle = config.get('eta_nozzle', 0.92)
        
        # Erosión (Parámetros Físicos)
        self.Mc = config.get('Mc', 0.25) 
        self.n_exp = config.get('n_exp', 1.0)
        self.m_exp = config.get('m_exp', 0.0)
        
        # Tobera
        self.d_throat = config.get('d_throat', 0.026)
        self.A_throat = np.pi * (self.d_throat/2)**2
        
        # Termodinámica
        self.T_comb = config.get('T_comb', 2800.0)
        self.gamma = config.get('gamma', 1.22)
        self.M_mol = config.get('M_mol', 26.0)
        self.Ru = 8314.3
        self.R_gas = self.Ru / self.M_mol
        
        self.c_sound = np.sqrt(self.gamma * self.R_gas * self.T_comb)
        f_gamma = np.sqrt(self.gamma) * (2/(self.gamma+1))**((self.gamma+1)/(2*(self.gamma-1)))
        c_star_ideal = np.sqrt(self.R_gas * self.T_comb) / f_gamma
        self.C_star = c_star_ideal * self.eta_comb

    def get_initial_free_volume(self):
        return sum(seg.get_initial_port_volume() for seg in self.grains)

    def _get_derivatives(self, t, state, vol_libre_inicial):
        """
        Calcula las derivadas del sistema completo.
        state = [Presión, Web_Grano_1, Web_Grano_2, ..., Web_Grano_N]
        """
        p_curr = state[0]
        webs_curr = state[1:] # Array con las webs de cada grano
        
        # 1. Si la presión es muy baja (fin de simulación o error), cortamos
        if p_curr < 100: 
            return np.zeros_like(state), 0.0, 0.0, np.zeros(len(self.grains))

        # 2. Propiedades Base
        r_base = self.a * (p_curr**self.n)
        rho_gas = p_curr / (self.R_gas * self.T_comb)
        
        # 3. Bucle Longitudinal (Acumulación de Flujo)
        m_dot_accum = 0.0 # Flujo másico acumulado (kg/s)
        
        dwebs_dt = []
        areas_burn = []
        machs_local = []
        
        total_Aburn = 0.0
        
        for i, grain in enumerate(self.grains):
            w = webs_curr[i]
            
            # Geometría actual de este segmento
            Ab = grain.get_burning_area(w)
            Ap = grain.get_port_area(w) # Área de paso LOCAL
            
            # Generación de masa en este segmento
            # Nota: Si se ha consumido (Ab=0), no genera masa pero sí deja pasar flujo
            m_gen_local = Ab * r_base * self.rho
            
            # Flujo total que atraviesa este segmento (lo que viene de atrás + lo generado aquí)
            m_dot_local_total = m_dot_accum + m_gen_local
            
            # Cálculo de Mach Local
            # u = m_dot / (rho * Ap)
            # M = u / c
            mach_loc = 0.0
            if Ap > 1e-9 and rho_gas > 1e-9:
                u_gas = m_dot_local_total / (rho_gas * Ap)
                mach_loc = u_gas / self.c_sound
            
            # Clamping físico
            if mach_loc > 1.0: mach_loc = 1.0
            
            # --- EROSIÓN LOCAL ---
            r_local = r_base
            if mach_loc > self.Mc:
                term_mach = (mach_loc / self.Mc) ** self.n_exp
                term_geo = 1.0
                if self.m_exp != 0 and Ap > 0:
                    term_geo = (Ab / Ap) ** self.m_exp
                
                erosion_factor = term_mach * term_geo
                if erosion_factor > 1.0:
                    r_local = r_base * erosion_factor
            
            # Guardamos datos
            dwebs_dt.append(r_local)
            areas_burn.append(Ab)
            machs_local.append(mach_loc)
            total_Aburn += Ab
            
            # Actualizamos acumulador para el siguiente grano
            m_dot_accum += m_gen_local

        # 4. Balance Global de Cámara (Presión)
        # m_in total es lo que sale del último grano (m_dot_accum)
        m_in_total = m_dot_accum
        m_out = (p_curr * self.A_throat) / self.C_star
        
        # Volumen Libre Actual = Vol_Inicial + Volumen quemado por cada grano
        # Para simplificar en derivadas, usamos una aprox o pasamos el vol acumulado.
        # Aquí recalculamos el volumen quemado exacto:
        vol_quemado_total = 0.0
        for i, g in enumerate(self.grains):
            # Aprox simple: Area_media * web (o usar la función exacta si la tuviéramos)
            # Para RK4 esto es costoso recalcular exacto geometría.
            # Usamos la aproximación: V_libre_t = V_ini + Sum(Area_i * web_i) (Aprox cilíndrica)
            # MEJOR: Pasamos el volumen como variable externa o lo integramos. 
            # POR AHORA: Usamos el volumen pasado como argumento (estimado fuera)
            pass
            
        # dp/dt
        # Necesitamos el volumen libre actual.
        # Lo estimaremos en el loop principal, aquí recibimos 'curr_vol'
        # Pero espera, _get_derivatives es llamado por RK4.
        # Vamos a simplificar: El volumen cambia lento. Usaremos vol_libre_inicial + sum(Ab*w)
        # Una mejor aprox es integrarlo como variable de estado, pero aumentaría dimensión.
        # Calculamos volumen actual basándonos en webs actuales:
        vol_current = vol_libre_inicial
        for i, g in enumerate(self.grains):
             # Esta es una aproximación, lo ideal sería g.get_burned_volume(w)
             # Asumiremos que el volumen aumenta proporcional a lo quemado
             vol_current += g.get_burning_area(w/2) * w 
        
        dp_dt = (self.R_gas * self.T_comb / vol_current) * (m_in_total - m_out)
        
        # Retorno: [dp_dt, dr1, dr2...], variables aux
        derivs = np.array([dp_dt] + dwebs_dt)
        return derivs, total_Aburn, np.array(machs_local)

    def solve(self, progress_callback=None):
        t_max = self.config.get('t_max', 15.0)
        p_ign_bar = self.config.get('p_ignition', 1.01325)
        p_init = p_ign_bar * 100000.0
        
        # ESTADO INICIAL: [Presión, Web_0, Web_1, ... Web_N]
        n_grains = len(self.grains)
        state = np.zeros(1 + n_grains)
        state[0] = p_init
        # Webs iniciales son 0.0
        
        t, dt = 0.0, 0.0002
        vol_init = self.get_initial_free_volume()
        
        # Resultados (Diccionarios de listas)
        # 'web' ahora será una lista de listas [[w0_t0, w1_t0], [w0_t1, w1_t1]...]
        results = {
            't': [], 'p': [], 
            'web': [], 'mach': [], # Guardaremos vector completo por paso
            'thrust': [], 'Kn': [], 'm_dot': []
        }
        
        step_count = 0
        
        while t < t_max:
            if progress_callback and step_count % 500 == 0:
                percent = int((t / 6.0) * 100); progress_callback(min(percent, 99))
            step_count += 1
            
            # --- RK4 Vectorial ---
            # k1
            k1_derivs, Ab_total, machs = self._get_derivatives(t, state, vol_init)
            
            # k2
            state_k2 = state + k1_derivs * (dt/2)
            k2_derivs, _, _ = self._get_derivatives(t + dt/2, state_k2, vol_init)
            
            # k3
            state_k3 = state + k2_derivs * (dt/2)
            k3_derivs, _, _ = self._get_derivatives(t + dt/2, state_k3, vol_init)
            
            # k4
            state_k4 = state + k3_derivs * dt
            k4_derivs, _, _ = self._get_derivatives(t + dt, state_k4, vol_init)
            
            # Update
            state_next = state + (dt/6.0) * (k1_derivs + 2*k2_derivs + 2*k3_derivs + k4_derivs)
            
            # --- Outputs ---
            p_curr = state[0]
            webs_curr = state[1:]
            
            thrust_ideal = (p_curr - 101325) * self.A_throat * 1.55
            thrust_real = thrust_ideal * self.eta_nozzle
            if thrust_real < 0: thrust_real = 0
            
            kn_val = Ab_total / self.A_throat if self.A_throat > 0 else 0
            
            results['t'].append(t)
            results['p'].append(p_curr)
            results['web'].append(webs_curr.copy()) # Guardamos copia del vector webs
            results['mach'].append(machs.copy())    # Guardamos copia del vector machs
            results['thrust'].append(thrust_real)
            results['Kn'].append(kn_val)
            
            # Condición de salida (Empuje bajo tras arranque)
            if t > 0.2 and thrust_real < 10.0:
                break
                
            state = state_next
            t += dt
            
        if progress_callback: progress_callback(100)
        
        # Convertir a numpy arrays para facilitar graficado
        final_res = {}
        for k, v in results.items():
            final_res[k] = np.array(v)
            
        return final_res