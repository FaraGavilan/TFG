import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QFormLayout, QLineEdit, QPushButton, 
                             QGroupBox, QMessageBox, QTabWidget, QProgressBar, QLabel)
from PyQt5.QtCore import Qt
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar

from motorsim.grains import FinocylSegment, BatesSegment, FinocylTransitionSegment
from motorsim.motor import RocketMotor
from .widgets import MplCanvas

class RocketApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Simulador Avanzado - Regresión No-Uniforme")
        self.setGeometry(50, 50, 1400, 950)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)

        # ==========================================
        # COLUMNA IZQUIERDA
        # ==========================================
        scroll_container = QWidget()
        input_layout = QVBoxLayout(scroll_container)
        scroll_container.setFixedWidth(450)
        
        # --- BLOQUE 1: QUÍMICA ---
        gb_chem = QGroupBox("1. QUÍMICA Y EFICIENCIAS")
        gb_chem.setStyleSheet("QGroupBox { font-weight: bold; color: #1565C0; border: 1px solid #1565C0; border-radius: 5px; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }")
        form_chem = QFormLayout()
        
        self.in_a = QLineEdit("3.0e-5");   form_chem.addRow("Coef. Vieille 'a':", self.in_a)
        self.in_n = QLineEdit("0.35");     form_chem.addRow("Exponente 'n':", self.in_n)
        self.in_rho = QLineEdit("1650.0"); form_chem.addRow("Densidad [kg/m3]:", self.in_rho)
        self.in_eta_comb = QLineEdit("0.95"); form_chem.addRow("Eficiencia Combustión (η_c):", self.in_eta_comb)
        self.in_eta_noz = QLineEdit("0.92");  form_chem.addRow("Eficiencia Tobera (η_n):", self.in_eta_noz)
        
        lbl_ero = QLabel("--- Parámetros de Erosión ---"); lbl_ero.setAlignment(Qt.AlignCenter)
        lbl_ero.setStyleSheet("color: #555; font-size: 10px; margin-top: 5px;")
        form_chem.addRow(lbl_ero)
        self.in_mc = QLineEdit("0.25");    form_chem.addRow("Mach Crítico (Mc):", self.in_mc)
        self.in_n_exp = QLineEdit("1.0");  form_chem.addRow("Exp. Mach (n):", self.in_n_exp)
        self.in_m_exp = QLineEdit("0.0");  form_chem.addRow("Exp. Geométrico (m):", self.in_m_exp)
        gb_chem.setLayout(form_chem)
        input_layout.addWidget(gb_chem)

        # --- BLOQUE 2: MOTOR ---
        gb_motor = QGroupBox("2. MOTOR (Hardware)")
        gb_motor.setStyleSheet("QGroupBox { font-weight: bold; color: #2E7D32; border: 1px solid #2E7D32; border-radius: 5px; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }")
        form_motor = QFormLayout()
        self.in_router = QLineEdit("41.5"); form_motor.addRow("Radio Exterior (Casing) [mm]:", self.in_router)
        self.in_throat = QLineEdit("26.0"); form_motor.addRow("Diám. Garganta Tobera [mm]:", self.in_throat)
        self.in_p_ign = QLineEdit("30.0");  form_motor.addRow("Presión Ignición [bar]:", self.in_p_ign)
        gb_motor.setLayout(form_motor)
        input_layout.addWidget(gb_motor)

        # --- BLOQUE 3: GRANO ---
        gb_grain = QGroupBox("3. GRANO (Segmentos)")
        gb_grain.setStyleSheet("QGroupBox { font-weight: bold; color: #C62828; border: 1px solid #C62828; border-radius: 5px; margin-top: 10px; } QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 3px; }")
        form_grain = QFormLayout()
        
        self.in_rcore = QLineEdit("16.0")
        self.in_rcore.setStyleSheet("background-color: #FFEBEE; font-weight: bold;") 
        form_grain.addRow("Radio Interior (CORE) [mm]:", self.in_rcore)
        
        form_grain.addRow(QLabel("--- 1. Finocyl (Cabecera) ---"))
        self.in_lfino = QLineEdit("200"); form_grain.addRow("   Longitud [mm]:", self.in_lfino)
        self.in_nfins = QLineEdit("8");   form_grain.addRow("   Nº Aletas:", self.in_nfins)
        self.in_depth = QLineEdit("16.0");form_grain.addRow("   Profundidad Aleta [mm]:", self.in_depth)
        self.in_width = QLineEdit("12.0");form_grain.addRow("   Ancho/Grosor [grados]:", self.in_width)
        
        form_grain.addRow(QLabel("--- 2. Transición ---"))
        self.in_ltrans = QLineEdit("50"); form_grain.addRow("   Longitud [mm]:", self.in_ltrans)
        
        form_grain.addRow(QLabel("--- 3. Bates (Tobera) ---"))
        self.in_lbates = QLineEdit("330"); form_grain.addRow("   Longitud [mm]:", self.in_lbates)
        
        gb_grain.setLayout(form_grain)
        input_layout.addWidget(gb_grain)

        # Botones
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0); self.progress_bar.setTextVisible(False)
        self.progress_bar.setStyleSheet("QProgressBar { border: 0px; background-color: #E0E0E0; height: 5px; } QProgressBar::chunk { background-color: #1976D2; }")
        input_layout.addWidget(self.progress_bar)

        self.btn_calc = QPushButton("CALCULAR BALÍSTICA")
        self.btn_calc.setStyleSheet("background-color: #37474F; color: white; font-weight: bold; font-size: 14px; padding: 15px; border-radius: 4px;")
        self.btn_calc.clicked.connect(self.run_logic)
        input_layout.addWidget(self.btn_calc)
        
        input_layout.addStretch() 
        layout.addWidget(scroll_container)

        # ==========================================
        # COLUMNA DERECHA
        # ==========================================
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        
        self.canvas1 = MplCanvas(width=5, height=4, dpi=100)
        self.toolbar1 = NavigationToolbar(self.canvas1, self)
        t1 = QWidget(); l1 = QVBoxLayout(t1); l1.addWidget(self.toolbar1); l1.addWidget(self.canvas1)
        self.tabs.addTab(t1, "Rendimiento")
        
        self.canvas_kn = MplCanvas(width=5, height=4, dpi=100)
        self.toolbar_kn = NavigationToolbar(self.canvas_kn, self)
        t_kn = QWidget(); l_kn = QVBoxLayout(t_kn); l_kn.addWidget(self.toolbar_kn); l_kn.addWidget(self.canvas_kn)
        self.tabs.addTab(t_kn, "Ingeniería (Kn)")
        
        self.canvas2 = MplCanvas(width=5, height=4, dpi=100)
        self.toolbar2 = NavigationToolbar(self.canvas2, self)
        t2 = QWidget(); l2 = QVBoxLayout(t2); l2.addWidget(self.toolbar2); l2.addWidget(self.canvas2)
        self.tabs.addTab(t2, "Física Longitudinal")

    def run_logic(self):
        try:
            self.btn_calc.setEnabled(False); self.btn_calc.setText("Calculando..."); self.progress_bar.setValue(0)
            QApplication.processEvents()

            # --- LECTURAS (Igual que antes) ---
            a = float(self.in_a.text()); n = float(self.in_n.text()); rho = float(self.in_rho.text())
            eta_comb = float(self.in_eta_comb.text()); eta_noz = float(self.in_eta_noz.text())
            mc = float(self.in_mc.text()); n_exp = float(self.in_n_exp.text()); m_exp = float(self.in_m_exp.text())
            d_throat = float(self.in_throat.text()) / 1000.0; r_outer = float(self.in_router.text()) / 1000.0
            p_ign_bar = float(self.in_p_ign.text()); r_core = float(self.in_rcore.text()) / 1000.0
            
            # Geometría Base
            l_fino_total = float(self.in_lfino.text()) / 1000.0
            l_bates_total = float(self.in_lbates.text()) / 1000.0
            l_trans = float(self.in_ltrans.text()) / 1000.0
            
            n_fins = int(self.in_nfins.text())
            depth = float(self.in_depth.text()) / 1000.0
            width_deg = float(self.in_width.text())

            # --- DISCRETIZACIÓN AXIAL (NUEVO) ---
            # Definimos el tamaño de la "rebanada" (slice) para la simulación
            # Cuanto más pequeño, más precisión en la erosión, pero más lento.
            # 20 mm (0.02 m) es un buen compromiso.
            SLICE_SIZE = 0.020 

            motor_grains = []

            # 1. Trocear FINOCYL
            # Calculamos cuántos trozos salen
            n_slices_fino = max(1, int(round(l_fino_total / SLICE_SIZE)))
            len_slice_fino = l_fino_total / n_slices_fino
            
            for _ in range(n_slices_fino):
                # Creamos un segmento Finocyl pequeñito
                g = FinocylSegment(len_slice_fino, r_core, r_outer, n_fins, depth, np.deg2rad(width_deg))
                motor_grains.append(g)

            # 2. TRANSICIÓN (Esta es compleja de trocear, la dejamos como bloque único por ahora)
            # Para trocearla bien habría que interpolar geometrías intermedias.
            # Dado que es corta (50mm), un solo elemento suele bastar, o podemos dividirla en 2.
            seg_dummy_bates = BatesSegment(0.01, r_core, r_outer) 
            # Usamos el primer slice del finocyl como referencia de forma
            ref_fino = motor_grains[0] 
            seg_trans = FinocylTransitionSegment.from_segments(seg_dummy_bates, ref_fino, l_trans)
            motor_grains.append(seg_trans)

            # 3. Trocear BATES
            n_slices_bates = max(1, int(round(l_bates_total / SLICE_SIZE)))
            len_slice_bates = l_bates_total / n_slices_bates
            
            for _ in range(n_slices_bates):
                g = BatesSegment(len_slice_bates, r_core, r_outer)
                motor_grains.append(g)

            print(f"Discretización completada: {len(motor_grains)} nodos de simulación.")

            # --- CONFIG Y SOLVER ---
            sim_config = {
                'a': a, 'n': n, 'rho': rho, 'd_throat': d_throat, 't_max': 15.0,
                'Mc': mc, 'n_exp': n_exp, 'm_exp': m_exp, 'p_ignition': p_ign_bar,
                'eta_comb': eta_comb, 'eta_nozzle': eta_noz
            }

            my_motor = RocketMotor(motor_grains, sim_config)
            
            def update_progress(percent):
                self.progress_bar.setValue(percent); QApplication.processEvents()

            results = my_motor.solve(progress_callback=update_progress)
            self.plot_results(results)
            
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))
        finally:
            self.btn_calc.setEnabled(True); self.btn_calc.setText("CALCULAR BALÍSTICA")

    def plot_results(self, res):
        # --- GRÁFICA 1: Rendimiento (Igual que antes) ---
        self.canvas1.figure.clear()
        ax1 = self.canvas1.figure.add_subplot(111)
        l1, = ax1.plot(res['t'], res['p']/1e5, 'r-', linewidth=2, label='Presión')
        ax1.set_ylabel('Presión [bar]', color='r', fontweight='bold'); ax1.grid(True, alpha=0.3)
        ax1.set_xlabel('Tiempo [s]')
        
        ax2 = ax1.twinx()
        l2, = ax2.plot(res['t'], res['thrust'], 'k-', linewidth=1.5, label='Empuje')
        ax2.set_ylabel('Empuje [N]', color='k', fontweight='bold')
        
        ax1.legend([l1, l2], ['Presión', 'Empuje'], loc='upper right')
        max_thrust = np.max(res['thrust']); total_imp = np.trapz(res['thrust'], res['t'])
        ax1.set_title(f"Rendimiento: {max_thrust:.0f} N | {total_imp:.0f} Ns")
        self.canvas1.draw()
        
        # --- GRÁFICA 2: Ingeniería (Igual que antes) ---
        self.canvas_kn.figure.clear()
        ax_kn = self.canvas_kn.figure.add_subplot(111)
        l_kn, = ax_kn.plot(res['t'], res['Kn'], 'm-', linewidth=2, label='Kn')
        ax_kn.set_ylabel('Kn [-]', color='m', fontweight='bold'); ax_kn.grid(True, alpha=0.3)
        ax_kn.set_xlabel('Tiempo [s]')
        ax_kn.set_title(f"Carga del Motor: Kn Máx = {np.max(res['Kn']):.0f}")
        self.canvas_kn.draw()

        # --- GRÁFICA 3: Física Longitudinal (CORREGIDA) ---
        self.canvas2.figure.clear()
        ax3 = self.canvas2.figure.add_subplot(111)
        
        # Datos: [Pasos_Tiempo, Numero_Rodajas]
        machs = res['mach'] 
        n_slices = machs.shape[1]
        
        # Importamos colormap para hacer un gradiente bonito
        import matplotlib.cm as cm
        
        # Pintamos todas las rodajas
        for i in range(n_slices):
            # Calculamos el color: 0.0 (Inicio) -> 1.0 (Final)
            fraction = i / max(1, n_slices - 1)
            color = cm.jet(fraction) # Azul -> Verde -> Rojo
            
            # Solo ponemos etiqueta a la primera y a la última para no llenar la leyenda
            lbl = None
            linewidth = 0.5
            alpha = 0.4
            
            if i == 0: 
                lbl = 'Cabecera (Finocyl)'; linewidth=2.0; alpha=1.0
            elif i == n_slices - 1:
                lbl = 'Salida (Bates)'; linewidth=2.0; alpha=1.0
            elif i == int(n_slices/2):
                lbl = 'Medio (Transición)'
            
            ax3.plot(res['t'], machs[:, i], color=color, linewidth=linewidth, alpha=alpha, label=lbl)
        
        # Línea Mc
        try: ax3.axhline(float(self.in_mc.text()), color='black', linestyle=':', label='Mc (Umbral)')
        except: pass
        
        ax3.set_ylabel('Mach Number [-]'); ax3.set_xlabel('Tiempo [s]')
        ax3.grid(True, alpha=0.3); ax3.legend(loc='upper right')
        ax3.set_title(f"Gradiente de Mach ({n_slices} Secciones)")
        self.canvas2.draw()