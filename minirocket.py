import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeClassifierCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


def resample_array(arr, target_len):
    """
    Linearly resample a 2D array of shape (timesteps, channels)
    to shape (target_len, channels).
    """
    n, c = arr.shape
    if n == target_len:
        return arr.astype(np.float32)

    old_idx = np.linspace(0, 1, n)
    new_idx = np.linspace(0, 1, target_len)

    out = np.zeros((target_len, c), dtype=np.float32)
    for i in range(c):
        out[:, i] = np.interp(new_idx, old_idx, arr[:, i])
    return out


def zscore_per_sample(arr):
    """
    Per-sample, per-channel z-score normalisation.
    arr shape: (timesteps, channels)
    """
    mean = arr.mean(axis=0, keepdims=True)
    std = arr.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (arr - mean) / std


def load_csv_file(csv_path, channels, target_len, normalize=True):
    """ 
    Load a CSV file, extract specified channels, resample to target_len, and optionally normalize.
     Input: CSV file path, list of channel names, target length for resampling, and
        whether to apply z-score normalization.
        Output: 2D numpy array of shape (target_len, num_channels) ready for model input.
        Raises ValueError if required channels are missing or if the file has too few rows.
        
    """
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]

    channels = [c.lower() for c in channels]

    missing = [col for col in channels if col not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {missing}")

    arr = df[channels].to_numpy(dtype=np.float32)

    if len(arr) < 2:
        raise ValueError(f"{csv_path} has too few rows.")

    arr = resample_array(arr, target_len)

    if normalize:
        arr = zscore_per_sample(arr)

    return arr


def build_dataset(data_dir, target_len=512, normalize=True):
    """
    Expects:
      data_dir/
        p1/
          ollie/*.csv
          kickflip/*.csv
        p2/
          ...

    Returns:
      X: (n_samples, target_len, n_channels)
      y_str: array of trick labels
      subjects: array of participant IDs
    """
    data_dir = Path(data_dir)
    channels = ["Ax", "Ay", "Az", "Gx", "Gy", "Gz"]

    X = []
    y_str = []
    subjects = []
    file_paths = []

    participant_dirs = sorted([p for p in data_dir.iterdir() if p.is_dir()])

    for participant_dir in participant_dirs:
        subject = participant_dir.name  # e.g. p1, p2

        trick_dirs = sorted([t for t in participant_dir.iterdir() if t.is_dir()])
        for trick_dir in trick_dirs:
            trick_label = trick_dir.name

            csv_files = sorted(trick_dir.glob("*.csv"))
            for csv_file in csv_files:
                try:
                    arr = load_csv_file(
                        csv_file,
                        channels=channels,
                        target_len=target_len,
                        normalize=normalize,
                    )
                    X.append(arr)
                    y_str.append(trick_label)
                    subjects.append(subject)
                    file_paths.append(str(csv_file))
                except Exception as e:
                    print(f"[WARN] Skipping {csv_file}: {e}")

    if not X:
        raise RuntimeError("No valid CSV files found.")

    X = np.stack(X).astype(np.float32)
    y_str = np.array(y_str)
    subjects = np.array(subjects)

    return X, y_str, subjects, file_paths


def print_dataset_summary(X, y_str, subjects):
    print("\nDataset summary")
    print("---------------")
    print(f"Samples:   {len(X)}")
    print(f"Length:    {X.shape[1]}")
    print(f"Channels:  {X.shape[2]}")
    print(f"Classes:   {len(np.unique(y_str))}")
    print(f"Subjects:  {len(np.unique(subjects))}")

    print("\nClass counts:")
    for label in sorted(np.unique(y_str)):
        print(f"  {label}: {(y_str == label).sum()}")

    print("\nSubject counts:")
    for subj in sorted(np.unique(subjects)):
        print(f"  {subj}: {(subjects == subj).sum()}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--target_len", type=int, default=512)
    parser.add_argument("--save_model", type=str, default="skate_minirocket_loso.joblib")
    parser.add_argument("--no_normalize", action="store_true")
    args = parser.parse_args()

    try:
        from sktime.transformations.panel.rocket import MiniRocketMultivariate
    except ImportError as e:
        raise ImportError(
            "MiniRocket requires sktime. Install it first, e.g. pip install sktime numba"
        ) from e

    normalize = not args.no_normalize

    X, y_str, subjects, file_paths = build_dataset(
        args.data_dir,
        target_len=args.target_len,
        normalize=normalize,
    )

    print_dataset_summary(X, y_str, subjects)

    le = LabelEncoder()
    y = le.fit_transform(y_str)

    # MiniRocket wants (n_instances, n_dims, series_length)
    X_panel = np.transpose(X, (0, 2, 1)).astype(np.float32)

    logo = LeaveOneGroupOut()

    all_y_true = []
    all_y_pred = []
    fold_accuracies = []
    fold_f1s = []

    unique_subjects = np.unique(subjects)

    print("\nRunning LOSO cross-validation")
    print("-----------------------------")

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_panel, y, groups=subjects), start=1):
        test_subject = np.unique(subjects[test_idx])
        test_subject_str = ", ".join(test_subject)

        X_train, X_test = X_panel[train_idx], X_panel[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = Pipeline([
            ("minirocket", MiniRocketMultivariate(random_state=42)),
            ("scaler", StandardScaler(with_mean=False)),
            ("clf", RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))),
        ])

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

        fold_accuracies.append(acc)
        fold_f1s.append(macro_f1)

        all_y_true.extend(y_test.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(
            f"Fold {fold_idx:02d}/{len(unique_subjects)} | "
            f"Test subject: {test_subject_str} | "
            f"n_test={len(test_idx)} | "
            f"Accuracy={acc:.3f} | Macro F1={macro_f1:.3f}"
        )

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)

    print("\nMiniRocket LOSO results")
    print("-----------------------")
    print(f"Mean Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
    print(f"Mean Macro F1: {mean_f1:.3f} ± {std_f1:.3f}")

    print("\nOverall classification report:")
    print(
        classification_report(
            all_y_true,
            all_y_pred,
            target_names=le.classes_,
            digits=3,
            zero_division=0,
        )
    )

    cm = confusion_matrix(all_y_true, all_y_pred)
    print("Overall confusion matrix:")
    print(cm)

    # Train final model on full dataset for saving
    final_model = Pipeline([
        ("minirocket", MiniRocketMultivariate(random_state=42)),
        ("scaler", StandardScaler(with_mean=False)),
        ("clf", RidgeClassifierCV(alphas=np.logspace(-3, 3, 10))),
    ])
    final_model.fit(X_panel, y)

    payload = {
        "model": final_model,
        "classes": list(le.classes_),
        "target_len": args.target_len,
        "normalize": normalize,
        "channels": ["ax", "ay", "az", "gx", "gy", "gz"],
        "loso_mean_accuracy": float(mean_acc),
        "loso_std_accuracy": float(std_acc),
        "loso_mean_macro_f1": float(mean_f1),
        "loso_std_macro_f1": float(std_f1),
        "confusion_matrix": cm,
    }

    joblib.dump(payload, args.save_model)
    print(f"\nSaved model to: {args.save_model}")


if __name__ == "__main__":
    main()