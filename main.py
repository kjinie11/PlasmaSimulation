# main.py
# Main script to run Ar/O2 Plasma 0D Simulation
import numpy as np
import matplotlib.pyplot as plt

from reactor import Reactor
from chemistry import ChemistryModel
from global_model import GlobalModel

def main():
    import sys
    from PyQt5.QtWidgets import QApplication
    from gui import MainWindow
    
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
