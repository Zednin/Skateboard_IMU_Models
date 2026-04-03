import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from feature_extraction import extract_handcrafted_features
from utils import (
    SENSOR_COLS,
    build_dataset,
    encode_labels,
    print_dataset_summary,
)


def make_model(name: str, use_svm_grid: bool = False):
    """ 
    Factory function to create a scikit-learn model based on the given name.
     Supported names: "gaussian_nb", "decision_tree", "knn", "svm_rbf".
        For "svm_rbf", if use_svm_grid is True, a GridSearchCV wrapper is returned to search over C and gamma.
        Raises ValueError for unknown model names.
        """
    if name == "gaussian_nb":
        return GaussianNB()

    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
        )

    if name == "knn":
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5, weights="distance")),
        ])

    if name == "svm_rbf":
        if use_svm_grid:
            svm = Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", class_weight="balanced")),
            ])
            param_grid = {
                "clf__C": [0.1, 1.0, 10.0, 100.0],
                "clf__gamma": ["scale", 0.1, 0.01, 0.001],
            }
            return GridSearchCV(
                svm,
                param_grid=param_grid,
                scoring="accuracy",
                cv=3,
                n_jobs=-1,
                refit=True,
                verbose=1,
            )
        else:
            return Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    class_weight="balanced",
                )),
            ])

    raise ValueError(f"Unknown model name: {name}")


def evaluate_model_loso(name, X_feat, y, subjects, class_names, use_svm_grid=False):
    """ Evaluate the given model using Leave-One-Group-Out cross-validation, where groups are defined by the subjects. Prints fold-wise and overall metrics, and returns a dictionary of results including the fitted final model on all data.
     Args:
        name (str): Name of the model to evaluate. Supported: "gaussian_nb", "decision_tree", "knn", "svm_rbf".
        X_feat (np.ndarray): Feature matrix of shape (N, F).
        y (np.ndarray): Array of integer labels of shape (N,).
        subjects (np.ndarray): Array of subject identifiers of shape (N,).
        class_names (list[str]): List of class names corresponding to label integers.
        use_svm_grid (bool): If True and name is "svm_rbf", perform a grid search for hyperparameters inside each fold.
     Returns:
        dict with keys: name, mean_accuracy, std_accuracy, mean_macro_f1, std_macro_f1, report, confusion_matrix, estimator
     """
    logo = LeaveOneGroupOut()

    fold_accuracies = []
    fold_f1s = []
    all_y_true = []
    all_y_pred = []

    unique_subjects = np.unique(subjects)

    print(f"\n{name}")
    print("-" * len(name))

    for fold_idx, (train_idx, test_idx) in enumerate(
        logo.split(X_feat, y, groups=subjects),
        start=1
    ):
        test_subject = np.unique(subjects[test_idx])
        test_subject_str = ", ".join(test_subject)

        X_train, X_test = X_feat[train_idx], X_feat[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model = make_model(name, use_svm_grid=use_svm_grid)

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
    cm = confusion_matrix(all_y_true, all_y_pred)

    print(f"\n{name} LOSO results")
    print("-" * (len(name) + 13))
    print(f"Mean Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
    print(f"Mean Macro F1: {mean_f1:.3f} ± {std_f1:.3f}")
    print("\nOverall classification report:")
    print(
        classification_report(
            all_y_true,
            all_y_pred,
            target_names=class_names,
            digits=3,
            zero_division=0,
        )
    )
    print("Overall confusion matrix:")
    print(cm)

    # fit final model on all data for saving
    final_model = make_model(name, use_svm_grid=use_svm_grid)
    final_model.fit(X_feat, y)

    return {
        "name": name,
        "mean_accuracy": float(mean_acc),
        "std_accuracy": float(std_acc),
        "mean_macro_f1": float(mean_f1),
        "std_macro_f1": float(std_f1),
        "report": classification_report(
            all_y_true,
            all_y_pred,
            target_names=class_names,
            digits=3,
            zero_division=0,
        ),
        "confusion_matrix": cm.tolist(),
        "estimator": final_model,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--target_len", type=int, default=1024)
    parser.add_argument("--save_dir", type=str, default="classical_outputs_loso")
    parser.add_argument(
        "--svm_grid",
        action="store_true",
        help="Run a small grid search for RBF SVM hyperparameters inside each fold.",
    )
    parser.add_argument("--no_normalize", action="store_true")
    args = parser.parse_args()

    np.random.seed(42)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    normalize = not args.no_normalize

    X, y_str, subjects, _ = build_dataset(
        args.data_dir,
        target_len=args.target_len,
        normalize=normalize,
    )
    print_dataset_summary(X, y_str, subjects)

    y, le = encode_labels(y_str)

    feat_df = extract_handcrafted_features(X, SENSOR_COLS)
    X_feat = feat_df.to_numpy(dtype=np.float32)
    print("\nFeature matrix shape:", X_feat.shape)

    model_names = [
        "gaussian_nb",
        "decision_tree",
        "knn",
        "svm_rbf",
    ]

    results = []
    for name in model_names:
        result = evaluate_model_loso(
            name=name,
            X_feat=X_feat,
            y=y,
            subjects=subjects,
            class_names=le.classes_,
            use_svm_grid=(args.svm_grid and name == "svm_rbf"),
        )
        results.append(result)
        joblib.dump(result["estimator"], save_dir / f"{name}.joblib")

    feat_df.to_csv(save_dir / "features_debug.csv", index=False)

    leaderboard = sorted(
        [
            {
                "name": r["name"],
                "mean_accuracy": r["mean_accuracy"],
                "std_accuracy": r["std_accuracy"],
                "mean_macro_f1": r["mean_macro_f1"],
                "std_macro_f1": r["std_macro_f1"],
            }
            for r in results
        ],
        key=lambda x: x["mean_accuracy"],
        reverse=True,
    )

    with open(save_dir / "leaderboard.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "results": leaderboard,
                "classes": list(le.classes_),
                "target_len": args.target_len,
                "normalize": normalize,
            },
            f,
            indent=2,
        )

    print("\nSaved outputs to:", save_dir)
    print("\nLeaderboard:")
    for item in leaderboard:
        print(
            f"{item['name']}: "
            f"acc={item['mean_accuracy']:.3f} ± {item['std_accuracy']:.3f}, "
            f"macro_f1={item['mean_macro_f1']:.3f} ± {item['std_macro_f1']:.3f}"
        )


if __name__ == "__main__":
    main()