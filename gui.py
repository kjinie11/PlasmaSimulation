# gui.py
import sys
import numpy as np
import time
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, QGroupBox, QGridLayout, QMessageBox, QFileDialog)
from PyQt5.QtCore import QThread, pyqtSignal, QTimer
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas

from reactor import Reactor
from chemistry import ChemistryModel
from global_model import GlobalModel
from MD_Engine.md_simulator import calculate_o2_excitation_rate

class MDSimulationWorker(QThread):
    md_finished = pyqtSignal(list, list) # Te_array, k_array
    md_progress = pyqtSignal(str)
    
    def __init__(self, te_range, num_particles):
        super().__init__()
        self.te_range = te_range
        self.num_particles = num_particles
        
    def run(self):
        try:
            self.md_progress.emit("Running MD Simulation... (Evaluating Collisions)")
            te_arr, k_arr = calculate_o2_excitation_rate(self.te_range, self.num_particles)
            self.md_progress.emit("MD Finished.")
            self.md_finished.emit(te_arr.tolist(), k_arr.tolist())
        except Exception as e:
            self.md_progress.emit(f"Error: {e}")

class SimulationWorker(QThread):
    data_ready = pyqtSignal(float, list)
    simulation_finished = pyqtSignal(bool, str)
    progress_update = pyqtSignal(str)

    def __init__(self, params, custom_chemistry=None):
        super().__init__()
        self.params = params
        self.custom_chemistry = custom_chemistry
        self.is_running = True
        
    def run(self):
        try:
            chamber = Reactor(
                radius=self.params['radius'], 
                length=self.params['length'], 
                pressure=self.params['pressure'], 
                flow_rate_sccm=self.params['flow_rate'], 
                power=self.params['power']
            )
            
            # Use custom chemistry if provided from GUI, else default
            chem = self.custom_chemistry if self.custom_chemistry else ChemistryModel()
            
            species_list = ["e", "Ar", "Ar*", "Ar+", "O2", "O", "O-", "O2+", "O2*"]
            
            n_total = chamber.n_g
            n_Ar = 0.5 * n_total
            n_O2 = 0.5 * n_total
            
            n_e_0 = 1e14
            n_Ar_star_0 = 0.0 
            n_Ar_plus_0 = 0.5 * n_e_0
            n_O2_plus_0 = 0.5 * n_e_0
            n_O_0 = 0.0
            n_O_minus_0 = 0.0
            n_O2_star_0 = 0.0
            Te_0 = 3.0
            
            y0 = [n_e_0, n_Ar, n_Ar_star_0, n_Ar_plus_0, n_O2, n_O_0, n_O_minus_0, n_O2_plus_0, n_O2_star_0, Te_0]
            
            model = GlobalModel(chamber, chem, species_list)
            
            t_end = self.params['t_end']
            num_updates = 100
            report_times = np.linspace(0, t_end, num_updates)
            report_idx = 0
            
            for t, y in model.solve_step_by_step((0, t_end), y0):
                if not self.is_running:
                    self.simulation_finished.emit(False, "Simulation Stopped by User.")
                    return
                
                if report_idx < len(report_times) and t >= report_times[report_idx]:
                    self.data_ready.emit(t, y.tolist())
                    progress = (t / t_end) * 100
                    self.progress_update.emit(f"Progress: {progress:.1f}%")
                    report_idx += 1
                    time.sleep(0.01) 

            self.data_ready.emit(t_end, y.tolist())
            self.progress_update.emit("Progress: 100.0%")
            self.simulation_finished.emit(True, "Simulation Completed.")
            
        except Exception as e:
            self.simulation_finished.emit(False, f"Error: {str(e)}")

    def stop(self):
        self.is_running = False

from PyQt5.QtWidgets import QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView
from PyQt5.QtCore import Qt

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("0D Plasma Simulation (Ar/O2)")
        self.setGeometry(100, 100, 1200, 800)
        
        # Base internal components
        self.chem_model = ChemistryModel()
        
        # Tabs layout
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)
        
        # Create Tabs
        self.tab_sim = QWidget()
        self.tab_db = QWidget()
        self.tab_md = QWidget()
        
        self.tabs.addTab(self.tab_sim, "Simulation")
        self.tabs.addTab(self.tab_db, "Reaction Database")
        self.tabs.addTab(self.tab_md, "MD Engine")
        
        self.setup_sim_tab()
        self.setup_db_tab()
        self.setup_md_tab()
        self.worker = None

    def setup_sim_tab(self):
        main_layout = QHBoxLayout(self.tab_sim)
        
        # --- Left Panel: Controls ---
        control_panel = QWidget()
        control_panel.setFixedWidth(300)
        control_layout = QVBoxLayout(control_panel)
        
        param_group = QGroupBox("Reactor Parameters")
        param_layout = QGridLayout()
        
        self.inputs = {}
        defaults = {
            "Radius (m)": 0.15,
            "Length (m)": 0.15,
            "Pressure (mTorr)": 10.0,
            "Flow Rate (sccm)": 50.0,
            "Power (W)": 500.0,
            "End Time (s)": 1.0e-3
        }
        
        row = 0
        for label, default_val in defaults.items():
            param_layout.addWidget(QLabel(label), row, 0)
            line_edit = QLineEdit(str(default_val))
            self.inputs[label] = line_edit
            param_layout.addWidget(line_edit, row, 1)
            row += 1
            
        param_group.setLayout(param_layout)
        control_layout.addWidget(param_group)
        
        self.btn_run = QPushButton("Run Simulation")
        self.btn_run.setStyleSheet("background-color: #4CAF50; color: white; font-weight: bold; padding: 10px;")
        self.btn_run.clicked.connect(self.start_simulation)
        
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setStyleSheet("background-color: #f44336; color: white; font-weight: bold; padding: 10px;")
        self.btn_stop.clicked.connect(self.stop_simulation)
        self.btn_stop.setEnabled(False)
        
        control_layout.addWidget(self.btn_run)
        control_layout.addWidget(self.btn_stop)
        
        self.lbl_status = QLabel("Ready.")
        self.lbl_status.setStyleSheet("font-weight: bold;")
        control_layout.addWidget(self.lbl_status)
        control_layout.addStretch()
        
        # --- Right Panel: Plots ---
        plot_panel = QWidget()
        plot_layout = QVBoxLayout(plot_panel)
        self.fig, self.axes = plt.subplots(3, 1, figsize=(8, 10))
        self.canvas = FigureCanvas(self.fig)
        plot_layout.addWidget(self.canvas)
        
        main_layout.addWidget(control_panel)
        main_layout.addWidget(plot_panel)
        self.init_plots()

    def setup_db_tab(self):
        db_layout = QVBoxLayout(self.tab_db)
        
        info_label = QLabel("Double-click on cells in columns A, b, or Ea to edit reaction parameters.")
        info_label.setStyleSheet("font-weight: bold; padding-bottom: 5px;")
        db_layout.addWidget(info_label)
        
        self.table = QTableWidget()
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(["Name", "Reactants", "Products", "Eth (eV)", "Type", "A", "b", "Ea"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        db_layout.addWidget(self.table)
        
        # New Import Button for MD Parameters
        self.btn_import_md = QPushButton("Import MD Parameters (CSV)")
        self.btn_import_md.setStyleSheet("background-color: #2196F3; color: white; font-weight: bold; padding: 10px;")
        self.btn_import_md.clicked.connect(self.import_md_csv)
        db_layout.addWidget(self.btn_import_md)
        
        self.populate_db_table()
        
    def populate_db_table(self):
        self.table.setRowCount(len(self.chem_model.reactions))
        for row, rxn in enumerate(self.chem_model.reactions):
            # Name, Reactants, Products, Eth, Type
            item_name = QTableWidgetItem(rxn.name)
            item_name.setFlags(item_name.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 0, item_name)
            
            item_re = QTableWidgetItem(", ".join(rxn.reactants))
            item_re.setFlags(item_re.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 1, item_re)
            
            item_pr = QTableWidgetItem(", ".join(rxn.products))
            item_pr.setFlags(item_pr.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 2, item_pr)
            
            item_eth = QTableWidgetItem(str(rxn.eth))
            item_eth.setFlags(item_eth.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 3, item_eth)
            
            item_type = QTableWidgetItem(rxn.rate_type)
            item_type.setFlags(item_type.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 4, item_type)
            
            # Parameters (A, b, Ea) - Editable only if not custom
            is_editable = rxn.rate_type != 'custom'
            
            val_a = str(rxn.params.get('A', ''))
            item_a = QTableWidgetItem(val_a)
            if not is_editable: item_a.setFlags(item_a.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 5, item_a)
            
            val_b = str(rxn.params.get('b', ''))
            item_b = QTableWidgetItem(val_b)
            if not is_editable: item_b.setFlags(item_b.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 6, item_b)
            
            val_ea = str(rxn.params.get('Ea', ''))
            item_ea = QTableWidgetItem(val_ea)
            if not is_editable: item_ea.setFlags(item_ea.flags() ^ Qt.ItemIsEditable)
            self.table.setItem(row, 7, item_ea)

    def import_md_csv(self):
        """Imports MD parameters from a CSV file and updates the table."""
        try:
            options = QFileDialog.Options()
            file_name, _ = QFileDialog.getOpenFileName(self, "Load MD Parameters (CSV)", "", "CSV Files (*.csv);;All Files (*)", options=options)
            if not file_name:
                return
                
            import pandas as pd
            df = pd.read_csv(file_name)
            
            # Required columns validation
            required_cols = {"Name", "A", "b", "Ea"}
            if not required_cols.issubset(df.columns):
                QMessageBox.warning(self, "Import Error", f"CSV must contain at least the following columns:\n{', '.join(required_cols)}")
                return
                
            updates_made = 0
            for index, row_data in df.iterrows():
                rxn_name = str(row_data['Name']).strip()
                # Find the reaction in the table
                for row_idx in range(self.table.rowCount()):
                    tbl_name = self.table.item(row_idx, 0).text().strip()
                    if tbl_name == rxn_name:
                        # Only update if the reaction type is not custom
                        if self.table.item(row_idx, 4).text() != 'custom':
                            if pd.notna(row_data['A']): self.table.item(row_idx, 5).setText(str(row_data['A']))
                            if pd.notna(row_data['b']): self.table.item(row_idx, 6).setText(str(row_data['b']))
                            if pd.notna(row_data['Ea']): self.table.item(row_idx, 7).setText(str(row_data['Ea']))
                            
                            # Highlight the modified cells to show they came from MD data
                            self.table.item(row_idx, 5).setBackground(Qt.cyan)
                            self.table.item(row_idx, 6).setBackground(Qt.cyan)
                            self.table.item(row_idx, 7).setBackground(Qt.cyan)
                            updates_made += 1
                        break
                        
            QMessageBox.information(self, "Import Successful", f"Successfully updated {updates_made} reaction parameters from MD data.")
            
        except Exception as e:
            QMessageBox.critical(self, "Import Error", f"Failed to import CSV:\n{str(e)}")

    def setup_md_tab(self):
        md_layout = QHBoxLayout(self.tab_md)
        
        # --- Left Panel: MD Controls ---
        control_panel = QWidget()
        control_panel.setFixedWidth(300)
        control_layout = QVBoxLayout(control_panel)
        
        param_group = QGroupBox("MD Parameters (Electron-O2 Collision)")
        param_layout = QGridLayout()
        
        self.md_inputs = {}
        defaults = {
            "Num Particles": 50000,
            "Max Te (eV)": 10.0,
            "Te Points": 20
        }
        
        row = 0
        for label, default_val in defaults.items():
            param_layout.addWidget(QLabel(label), row, 0)
            line_edit = QLineEdit(str(default_val))
            self.md_inputs[label] = line_edit
            param_layout.addWidget(line_edit, row, 1)
            row += 1
            
        param_group.setLayout(param_layout)
        control_layout.addWidget(param_group)
        
        self.btn_run_md = QPushButton("Run MD Simulation")
        self.btn_run_md.setStyleSheet("background-color: #9C27B0; color: white; font-weight: bold; padding: 10px;")
        self.btn_run_md.clicked.connect(self.run_md_simulation)
        
        self.btn_apply_md = QPushButton("Apply to 0D Chemistry")
        self.btn_apply_md.setStyleSheet("background-color: #FF9800; color: white; font-weight: bold; padding: 10px;")
        self.btn_apply_md.clicked.connect(self.apply_md_to_chemistry)
        self.btn_apply_md.setEnabled(False)
        
        control_layout.addWidget(self.btn_run_md)
        control_layout.addWidget(self.btn_apply_md)
        
        self.lbl_md_status = QLabel("Ready.")
        self.lbl_md_status.setStyleSheet("font-weight: bold;")
        control_layout.addWidget(self.lbl_md_status)
        control_layout.addStretch()
        
        # --- Right Panel: MD Plots ---
        plot_panel = QWidget()
        plot_layout = QVBoxLayout(plot_panel)
        self.fig_md, self.ax_md = plt.subplots(figsize=(6, 5))
        self.canvas_md = FigureCanvas(self.fig_md)
        plot_layout.addWidget(self.canvas_md)
        
        self.ax_md.set_title("O2 Excitation Rate vs Te (from MD)")
        self.ax_md.set_xlabel("Electron Temperature (eV)")
        self.ax_md.set_ylabel("Rate Coefficient k (m^3/s)")
        self.ax_md.set_yscale('log')
        self.ax_md.grid(True)
        self.line_md, = self.ax_md.plot([], [], 'o-', linewidth=2, color='purple')
        
        md_layout.addWidget(control_panel)
        md_layout.addWidget(plot_panel)
        
        # Data storage
        self.last_md_te = None
        self.last_md_k = None

    def run_md_simulation(self):
        try:
            num_particles = int(self.md_inputs["Num Particles"].text())
            max_te = float(self.md_inputs["Max Te (eV)"].text())
            te_points = int(self.md_inputs["Te Points"].text())
        except ValueError:
            QMessageBox.critical(self, "Input Error", "Please enter valid numbers.")
            return
            
        te_range = np.linspace(0.1, max_te, te_points)
        
        self.btn_run_md.setEnabled(False)
        self.lbl_md_status.setText("Starting MD Thread...")
        
        self.md_worker = MDSimulationWorker(te_range, num_particles)
        self.md_worker.md_progress.connect(self.lbl_md_status.setText)
        self.md_worker.md_finished.connect(self.on_md_finished)
        self.md_worker.start()
        
    def on_md_finished(self, te_arr, k_arr):
        self.btn_run_md.setEnabled(True)
        self.btn_apply_md.setEnabled(True)
        
        self.last_md_te = te_arr
        self.last_md_k = k_arr
        
        self.line_md.set_data(te_arr, k_arr)
        self.ax_md.relim()
        self.ax_md.autoscale_view()
        self.canvas_md.draw()
        
    def apply_md_to_chemistry(self):
        if self.last_md_te is None: return
        
        # We find the O2_Excitation reaction in the table and change its type to md_lookup
        updates = 0
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text()
            if name == "O2_Excitation":
                self.table.item(row, 4).setText("md_lookup")
                self.table.item(row, 5).setText("Attached Arrays") # A
                self.table.item(row, 6).setText("") # b
                self.table.item(row, 7).setText("") # Ea
                
                self.table.item(row, 4).setBackground(Qt.yellow)
                self.table.item(row, 5).setBackground(Qt.yellow)
                updates += 1
                
        if updates > 0:
            QMessageBox.information(self, "Integration Success", "MD data dynamically linked to O2_Excitation!\nSwitch to the Simulation tab to test it.")
        

    def get_updated_chemistry(self):
        """Reads the QTableWidget and updates the chemistry model parameters"""
        updated_chem = ChemistryModel(load_defaults=False)
        
        for row, rxn in enumerate(self.chem_model.reactions):
            # We copy the original reaction configuration
            new_params = rxn.params.copy()
            if rxn.rate_type != 'custom':
                try:
                    # Update from table
                    a_text = self.table.item(row, 5).text()
                    if a_text: new_params['A'] = float(a_text)
                    
                    b_text = self.table.item(row, 6).text()
                    if b_text: new_params['b'] = float(b_text)
                    
                    ea_text = self.table.item(row, 7).text()
                    if ea_text: new_params['Ea'] = float(ea_text)
                except ValueError:
                    # On conversion error, fallback to old param
                    pass
            elif rxn.rate_type == 'md_lookup' and self.last_md_te is not None:
                # Override parameters with real MD arrays if active
                new_params['Te_array'] = self.last_md_te
                new_params['k_array'] = self.last_md_k
            
            updated_chem.add_reaction(rxn.name, rxn.reactants, rxn.products, 
                                      rxn.rate_type, new_params, rxn.is_elastic, rxn.eth)
                                      
        return updated_chem

    def init_plots(self):
        for ax in self.axes:
            ax.clear()
            
        self.axes[0].set_title("Charged Species Densities")
        self.axes[0].set_ylabel("Density (m$^{-3}$)")
        self.axes[0].set_yscale("log")
        self.axes[0].grid(True)
        
        self.axes[1].set_title("Neutral Species Densities")
        self.axes[1].set_ylabel("Density (m$^{-3}$)")
        self.axes[1].set_yscale("log")
        self.axes[1].grid(True)
        
        self.axes[2].set_title("Electron Temperature")
        self.axes[2].set_ylabel("Temperature (eV)")
        self.axes[2].set_xlabel("Time (s)")
        self.axes[2].grid(True)
        
        self.fig.tight_layout()
        self.canvas.draw()
        
        self.t_data = []
        self.y_data = [[] for _ in range(10)]
        self.lines = {}
        colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        
        self.lines['e'] = self.axes[0].plot([], [], label="Electron", color=colors[0])[0]
        self.lines['Ar+'] = self.axes[0].plot([], [], label="Ar$^+$", color=colors[1])[0]
        self.lines['O2+'] = self.axes[0].plot([], [], label="O$_2^+$", color=colors[2])[0]
        self.lines['O-'] = self.axes[0].plot([], [], label="O$^-$", color=colors[3])[0]
        self.axes[0].legend(loc='upper right')
        
        self.lines['Ar'] = self.axes[1].plot([], [], label="Ar", color=colors[0])[0]
        self.lines['O2'] = self.axes[1].plot([], [], label="O$_2$", color=colors[1])[0]
        self.lines['O'] = self.axes[1].plot([], [], label="O", color=colors[2])[0]
        self.lines['Ar*'] = self.axes[1].plot([], [], label="Ar$^*$", color=colors[3])[0]
        self.lines['O2*'] = self.axes[1].plot([], [], label="O$_2^*$", color=colors[4])[0]
        self.axes[1].legend(loc='upper right')
        
        self.lines['Te'] = self.axes[2].plot([], [], label="T$_e$", color='red')[0]
        self.axes[2].legend(loc='upper right')

    def get_parameters(self):
        try:
            return {
                "radius": float(self.inputs["Radius (m)"].text()),
                "length": float(self.inputs["Length (m)"].text()),
                "pressure": float(self.inputs["Pressure (mTorr)"].text()),
                "flow_rate": float(self.inputs["Flow Rate (sccm)"].text()),
                "power": float(self.inputs["Power (W)"].text()),
                "t_end": float(self.inputs["End Time (s)"].text())
            }
        except ValueError:
            QMessageBox.critical(self, "Input Error", "Please enter valid numeric values.")
            return None

    def start_simulation(self):
        params = self.get_parameters()
        if params is None:
            return
            
        # Parse chemistry from table
        custom_chem = self.get_updated_chemistry()
            
        self.btn_run.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.lbl_status.setText("Simulation Running...")
        
        self.t_data = []
        self.y_data = [[] for _ in range(10)]
        for line in self.lines.values():
            line.set_data([], [])
            
        self.worker = SimulationWorker(params, custom_chemistry=custom_chem)
        self.worker.data_ready.connect(self.update_plots)
        self.worker.progress_update.connect(self.update_status)
        self.worker.simulation_finished.connect(self.on_simulation_finished)
        self.worker.start()

    def stop_simulation(self):
        if self.worker is not None:
            self.worker.stop()
            self.lbl_status.setText("Stopping...")

    def update_plots(self, t, y):
        self.t_data.append(t)
        for i in range(len(y)):
            self.y_data[i].append(y[i])
            
        self.lines['e'].set_data(self.t_data, self.y_data[0])
        self.lines['Ar'].set_data(self.t_data, self.y_data[1])
        self.lines['Ar*'].set_data(self.t_data, self.y_data[2])
        self.lines['Ar+'].set_data(self.t_data, self.y_data[3])
        self.lines['O2'].set_data(self.t_data, self.y_data[4])
        self.lines['O'].set_data(self.t_data, self.y_data[5])
        self.lines['O-'].set_data(self.t_data, self.y_data[6])
        self.lines['O2+'].set_data(self.t_data, self.y_data[7])
        self.lines['O2*'].set_data(self.t_data, self.y_data[8])
        self.lines['Te'].set_data(self.t_data, self.y_data[9])
        
        if len(self.t_data) > 1:
            for ax in self.axes:
                ax.relim()
                ax.autoscale_view()
                
        self.canvas.draw()
        
    def update_status(self, text):
        self.lbl_status.setText(text)
        
    def on_simulation_finished(self, success, message):
        self.btn_run.setEnabled(True)
        self.btn_stop.setEnabled(False)
        if success:
            self.lbl_status.setText(f"Done: {message}")
        else:
            self.lbl_status.setText(f"Failed/Stopped: {message}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
