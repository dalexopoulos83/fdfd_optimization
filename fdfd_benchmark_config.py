import json
import os

# --- Constants ---
C0 = 3e8

# --- Load Configuration from file ---
def load_config(file_path='fdfd_benchmark_config.json'):
    """Loads the main configuration file, assuming it's in the same directory as this script."""
    # Get the directory where this config.py script is located.
    script_dir = os.path.dirname(os.path.abspath(__file__))
    # Build the full, absolute path to the config file.
    config_path = os.path.join(script_dir, file_path)
    with open(config_path, 'r') as f:
        return json.load(f)

# --- Initialize global configuration variables ---
# This part will be executed once when the module is first imported.
FULL_CFG = load_config()
SIM_CFG = FULL_CFG['simulation']
OPT_CFG = FULL_CFG['optimization']

STRUCT_TYPE = 'rectangular'
BOUNDS_KEY = 'bounds_rectangular'

PARAM_NAMES = list(OPT_CFG[BOUNDS_KEY].keys())
RAW_BOUNDS = [OPT_CFG[BOUNDS_KEY][name] for name in PARAM_NAMES]
NORM_BOUNDS = [(0.0, 1.0)] * len(PARAM_NAMES)