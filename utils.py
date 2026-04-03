from pathlib import Path
import glob

import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder

import torch
from torch.utils.data import Dataset


SENSOR_COLS = ["ax", "ay", "az", "gx", "gy", "gz"]
REQUIRED_COLS = ["t"] + SENSOR_COLS


def read_csv_file(path: str) -> pd.DataFrame:
    """     Read a CSV file and ensure it has the required columns. Returns a cleaned DataFrame with only the required columns.
    Raises ValueError if required columns are missing.
    Args:
        path (str): Path to the CSV file.
        Returns:
        pd.DataFrame: Cleaned DataFrame containing only the required columns.
    """
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    for col in REQUIRED_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=REQUIRED_COLS).reset_index(drop=True)
    return df


def resample_signal(x: np.ndarray, target_len: int) -> np.ndarray:
    """
    Linear interpolation to fixed length.
    Input: shape (T, C)
    Output: shape (target_len, C)
    """
    if len(x) == 0:
        return np.zeros((target_len, x.shape[1]), dtype=np.float32)

    if len(x) == 1:
        return np.repeat(x.astype(np.float32), target_len, axis=0)

    old_idx = np.linspace(0, 1, num=len(x))
    new_idx = np.linspace(0, 1, num=target_len)

    out = np.zeros((target_len, x.shape[1]), dtype=np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(new_idx, old_idx, x[:, c])

    return out


def zscore_per_channel(x: np.ndarray) -> np.ndarray:
    """  Z-score normalization per channel. Returns normalized array of same shape.
     If std is very small, it is set to 1 to avoid division by zero.
     Input: shape (T, C)
     Output: shape (T, C) - normalized signal
     """
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    std[std < 1e-6] = 1.0
    return (x - mean) / std


def load_recording(path: str, target_len: int = 1024, normalize: bool = True) -> np.ndarray:
    """Load a single recording, resample to target_len, and normalize if specified.
    Returns:    
    x (np.ndarray): shape (target_len, C) - resampled and normalized signal
    """
    df = read_csv_file(path)
    x = df[SENSOR_COLS].to_numpy(dtype=np.float32)
    x = resample_signal(x, target_len=target_len)

    if normalize:
        x = zscore_per_channel(x)

    return x.astype(np.float32)


def discover_files(data_dir: str):
    """
    Expected layout:
      data_dir/
        p1/
          ollie/*.csv
          kickflip/*.csv

    Returns:
      list of tuples: (filepath, label, subject)
    """
    data_dir = Path(data_dir)
    triples = []

    for subject_dir in sorted(data_dir.iterdir()):
        if not subject_dir.is_dir():
            continue

        subject = subject_dir.name

        for class_dir in sorted(subject_dir.iterdir()):
            if not class_dir.is_dir():
                continue

            label = class_dir.name
            csvs = sorted(glob.glob(str(class_dir / "*.csv")))

            for f in csvs:
                triples.append((f, label, subject))

    if not triples:
        raise RuntimeError(f"No CSVs found under {data_dir}")

    return triples


def build_dataset(data_dir: str, target_len: int = 1024, normalize: bool = True):
    """
    Loads all recordings from the data directory, resamples to target_len, and normalizes if specified.
    Returns:    X (np.ndarray): shape (N, T, C) - resampled and normalized signals
                y (np.ndarray): shape (N,) - integer labels corresponding to class names
                subjects (np.ndarray): shape (N,) - subject IDs for each recording  
                paths (list of str): file paths for each recording
    """
    triples = discover_files(data_dir)

    X = []
    y = []
    subjects = []
    paths = []

    for path, label, subject in triples:
        try:
            arr = load_recording(path, target_len=target_len, normalize=normalize)
            X.append(arr)
            y.append(label)
            subjects.append(subject)
            paths.append(path)
        except Exception as e:
            print(f"Skipping {path}: {e}")

    if not X:
        raise RuntimeError("No valid recordings were loaded.")

    X = np.stack(X).astype(np.float32) #(N, T, C)
    y = np.array(y)
    subjects = np.array(subjects)
    return X, y, subjects, paths


def encode_labels(y_str: np.ndarray):
    """Encode string labels to integers.
    Returns:
        y (np.ndarray): Array of integer labels.
        le (LabelEncoder): Fitted label encoder.
    """
    le = LabelEncoder()
    y = le.fit_transform(y_str)
    return y, le


def compute_class_weights(y_train: np.ndarray) -> np.ndarray:
    """ 
    Compute class weights for imbalanced datasets.
    Returns a numpy array of shape (num_classes,) with weights for each class.
    """
    class_counts = np.bincount(y_train)
    weights = len(y_train) / (len(class_counts) * class_counts)
    return weights.astype(np.float32)


def print_dataset_summary(X, y_str, subjects=None):
    print("\nDataset summary")
    print("------------------------------")
    print("X shape: ", X.shape)
    print("\nClass counts: ")
    print(pd.Series(y_str).value_counts().sort_index())

    if subjects is not None:
        print("\nSubject counts: ")
        print(pd.Series(subjects).value_counts().sort_index())


class IMUDataset(Dataset):
    def __init__(self, X, y, channels_first: bool = True):
        """
        X shape expected: (N, T, C)

        channels_first=True -> output (N, C, T) for Conv1D
        channels_first=False -> output (N, T, C) for LSTM/Transformer
        """
        if channels_first:
            X = np.transpose(X, (0, 2, 1))

        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]