"""Time series data: one site's CHO bioreactor batches (folder dataset_cho/site_X), split as in Maidam's loader.

load_data(folder) returns (train, val): batches to fine-tune on, batches to score on.
load_test(folder) returns the rest: the batches kept for the final test.
"""
import glob
import io

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

STATE = ['VCD', 'Glc', 'Gln', 'Amm', 'Lac', 'DCD', 'Lysed', 'Titer']  # measured each day, to forecast
CONTROLS = ['temp', 'pH', 'BolusFeed_Glc', 'BolusFeed_Gln']           # planned, known ahead


def cho_batches(folder, mode):
    """All 15 days of every batch in a site's *_{mode}_MLFormat.csv: [n_batches, 15, 8 state + 4 controls]."""
    file = glob.glob(f"{folder}/*_{mode}_MLFormat.csv")[0]
    frames = pd.read_csv(file)["Data"].apply(lambda s: pd.read_json(io.StringIO(s), orient="columns"))
    return np.stack([f.sort_values("Time")[STATE + CONTROLS].to_numpy(dtype=np.float32) for f in frames])


def load_data(folder):
    """CHO bioreactor batches (folder dataset_cho/site_X): 20 to fine-tune on, 50 to score on."""
    test_file = cho_batches(folder, "test")
    idx_val, _ = train_test_split(np.arange(len(test_file)), test_size=0.5, random_state=42, shuffle=True)
    return cho_batches(folder, "train"), test_file[idx_val]


def load_test(folder):
    """The 50 batches of a site kept for the final test: never used to fine-tune or to choose a setting."""
    test_file = cho_batches(folder, "test")
    _, idx_test = train_test_split(np.arange(len(test_file)), test_size=0.5, random_state=42, shuffle=True)
    return test_file[idx_test]
