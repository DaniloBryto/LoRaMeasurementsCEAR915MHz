# paper_config.py
import os

DATA_DIR = os.path.join("Measurements915MHz14dBm")
OUT      = os.path.join("Results", "Paper")
FIG      = os.path.join(OUT, "Figs")

MAX_ROWS = 500
SEED_FIT = 100
PRESET   = "restricted"
BUDGET   = dict(n_runs=3, n_particles=50, max_iter=150)

MODELS = ["FD", "PC", "PC-Q", "H-GB2", "C-Gamma", "C-Weibull"]

MEASUREMENTS = {
    3: {1: "F3D1mSF12CR4_5.txt",   5: "F3D5mSF12CR4_5.txt",
        10: "F3D10mSF12CR4_5.txt", 20: "F3D20mSF12CR4_5.txt",
        30: "F3D30mSF12CR4_5.txt", 40: "F3D40mSF12CR4_5.txt",
        50: "F3D50mSF12CR4_5.txt", 60: "F3D60mSF12CR4_5.txt"},
    2: {1: "F2D1mSF12CR4_5.txt",   5: "F2D5mSF12CR4_5.txt",
        10: "F2D10mSF12CR4_5.txt", 20: "F2D20mSF12CR4_5.txt",
        30: "F2D30mSF12CR4_5.txt", 40: "F2D40mSF12CR4_5.txt",
        50: "F2D50mSF12CR4_5.txt", 60: "F2D60mSF12CR4_5.txt"},
    1: {1: "F1D1mSF12CR4_5.txt",   5: "F1D5mSF12CR4_5.txt",
        10: "F1D10mSF12CR4_5.txt", 20: "F1D20mSF12CR4_5.txt",
        30: "F1D30mSF12CR4_5.txt", 40: "F1D40mSF12CR4_5.txt",
        50: "F1D50mSF12CR4_5.txt", 60: "F1D60mSF12CR4_5.txt"},
    0: {1: "F0D1mSF12CR4_5.txt",
        20: "F0D20mSF12CR4_5.txt", 30: "F0D30mSF12CR4_5.txt",
        40: "F0D40mSF12CR4_5.txt", 50: "F0D50mSF12CR4_5.txt",
        60: "F0D60mSF12CR4_5.txt"},
}
