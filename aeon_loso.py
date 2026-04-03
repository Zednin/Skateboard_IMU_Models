import argparse
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from utils import build_dataset, encode_labels, print_dataset_summary


def make_model(model_name: str, time_limit_in_minutes: int):
    """ Factory function to create an aeon model based on the given name. Supported names: "hivecotev2", "drcif", "arsenal". Raises ValueError for unknown model names.
     For "hivecotev2", the time_limit_in_minutes parameter is passed to the model constructor to limit training time.
     For "drcif" and "arsenal", the time limit parameter is not used as they do not support it directly, but you could implement your own timeout logic if needed.
     """
    if model_name == "hivecotev2":
        from aeon.classification.hybrid import HIVECOTEV2
        return HIVECOTEV2(
            time_limit_in_minutes=time_limit_in_minutes,
            random_state=42,
            n_jobs=-1,
        )

    if model_name == "drcif":
        from aeon.classification.interval_based import DrCIFClassifier
        return DrCIFClassifier(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )

    if model_name == "arsenal":
        from aeon.classification.convolution_based import Arsenal
        return Arsenal(
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {model_name}")


def main():
    print("Beginning LOSO CV with aeon models", flush=True)
    print("\nRunning LOSO cross-validation", flush=True)
    
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["hivecotev2", "drcif", "arsenal"], default="hivecotev2")
    parser.add_argument("--target_len", type=int, default=1024)
    parser.add_argument("--time_limit_in_minutes", type=int, default=10)
    parser.add_argument("--save_model", type=str, default="aeon_model_loso.joblib")
    parser.add_argument("--no_normalize", action="store_true")
    args = parser.parse_args()

    try:
        # Just checking aeon is installed
        import aeon  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "This script requires aeon. Install it first, e.g. pip install aeon"
        ) from e
    normalize = not args.no_normalize

    print(f"Loading data from: {args.data_dir}")
    X, y_str, subjects, _ = build_dataset(
        args.data_dir,
        target_len=args.target_len,
        normalize=normalize,
    )
    print(f"Data loaded. Shape of X: {X.shape}, number of classes: {len(set(y_str))}")
    print_dataset_summary(X, y_str, subjects)
    y, le = encode_labels(y_str)

    # aeon expects (n_instances, n_channels, n_timepoints)
    dtype = np.float64 if args.model == "hivecotev2" else np.float32
    X_ts = np.transpose(X, (0, 2, 1)).astype(dtype)

    print(f"\nUsing model: {args.model}")
    logo = LeaveOneGroupOut()

    fold_accuracies = []
    fold_f1s = []
    all_y_true = []
    all_y_pred = []

    unique_subjects = np.unique(subjects)

    print("\nRunning LOSO cross-validation with aeon model...", flush=True)
    print("-----------------------------")

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_ts, y, groups=subjects), start=1):
        test_subject = np.unique(subjects[test_idx])
        test_subject_str = ", ".join(test_subject)

        X_train, X_test = X_ts[train_idx], X_ts[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        clf = make_model(args.model, args.time_limit_in_minutes)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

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
            f"Accuracy={acc:.3f} | Macro F1={macro_f1:.3f}",
            flush=True
        )

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)

    print(f"\n{args.model} LOSO results", flush=True)
    print("-" * (len(args.model) + 13), flush=True)
    print(f"Mean Accuracy: {mean_acc:.3f} ± {std_acc:.3f}", flush=True)
    print(f"Mean Macro F1: {mean_f1:.3f} ± {std_f1:.3f}", flush=True)

    print("\nOverall classification report:", flush=True)
    print(classification_report(all_y_true, all_y_pred, target_names=le.classes_, digits=3, zero_division=0), flush=True)
    print("Overall confusion matrix:", flush=True)
    print(confusion_matrix(all_y_true, all_y_pred), flush=True)

    # final model on full dataset
    final_clf = make_model(args.model, args.time_limit_in_minutes)
    final_clf.fit(X_ts, y)

    payload = {
        "model": final_clf,
        "classes": list(le.classes_),
        "target_len": args.target_len,
        "model_name": args.model,
        "normalize": normalize,
        "loso_mean_accuracy": float(mean_acc),
        "loso_std_accuracy": float(std_acc),
        "loso_mean_macro_f1": float(mean_f1),
        "loso_std_macro_f1": float(std_f1),
        "confusion_matrix": confusion_matrix(all_y_true, all_y_pred),
    }
    joblib.dump(payload, args.save_model)
    print(f"\nSaved model to: {args.save_model}", flush=True)


if __name__ == "__main__":
    main()