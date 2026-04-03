import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import LeaveOneGroupOut

from utils import (
    SENSOR_COLS,
    build_dataset,
    encode_labels,
)
#This thing is so confusing

class CNN1D(nn.Module):
    def __init__(self, n_channels: int, n_classes: int):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(n_channels, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Dropout(0.2),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def parse_args() -> argparse.Namespace:
    """ all args for the SHAP LOSO explanation script, with detailed help messages. Returns the parsed arguments as a Namespace object. """
    parser = argparse.ArgumentParser(
        description="Generate SHAP explanations for a CNN classifier using a LOSO split."
    )
    parser.add_argument("--data_dir", type=str, required=True, help="Dataset directory used for training.")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to the saved model payload from training.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="cnn_shap_outputs_loso",
        help="Directory where plots and arrays will be saved.",
    )
    parser.add_argument(
        "--target_len",
        type=int,
        default=None,
        help="Sequence length used during training. Defaults to the value stored in the model payload.",
    )
    parser.add_argument(
        "--subject",
        type=str,
        required=True,
        help="Subject ID to hold out and explain under LOSO.",
    )
    parser.add_argument(
        "--background_size",
        type=int,
        default=32,
        help="Number of background examples for the SHAP explainer (taken from training subjects only).",
    )
    parser.add_argument(
        "--num_explain",
        type=int,
        default=12,
        help="Number of held-out subject examples to explain.",
    )
    parser.add_argument(
        "--ranked_outputs",
        type=int,
        default=1,
        help="How many top predicted classes to explain per example when force_class is not used.",
    )
    parser.add_argument(
        "--force_class",
        type=str,
        default=None,
        help="Force SHAP explanations for a specific class name (e.g. 'ollie', 'shuvit').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed used for sample selection.",
    )
    return parser.parse_args()


def load_payload(model_path: str):
    """ Load the model payload from the given path. The payload is expected to be a dictionary containing at least:
    - 'model_state_dict': the state dict for the CNN1D model
    - 'n_channels': the number of input channels the model expects
    - 'n_classes': the number of output classes the model predicts
    Optionally, it can also contain:
    - 'target_len': the sequence length used during training
    - 'sensor_cols': the list of sensor column names used during training
    - 'label_classes': the list of class names corresponding to the output indices
    """
    try:
        payload = torch.load(model_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(model_path, map_location="cpu")

    required_keys = {"model_state_dict", "n_channels", "n_classes"}
    missing = required_keys - set(payload.keys())
    if missing:
        raise ValueError(f"Model payload is missing required keys: {sorted(missing)}")

    return payload


def build_model_from_payload(payload: Dict, device: torch.device) -> CNN1D:
    """ Build a CNN1D model instance from the given payload dictionary, and load the state dict. The model is moved to the specified device. 
     The payload must contain 'model_state_dict', 'n_channels', and 'n_classes'. Returns the loaded model ready for evaluation. 
     Raises ValueError if required keys are missing from the payload.
     
     """
    model = CNN1D(
        n_channels=int(payload["n_channels"]),
        n_classes=int(payload["n_classes"]),
        ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    model.eval()
    return model


def load_data_loso(
    data_dir: str,
    target_len: int,
    held_out_subject: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """ Load the dataset and construct a LOSO split for the specified held-out subject. Returns:
    - X_train: training signals for all subjects except the held-out one
    - X_test: test signals for the held-out subject
    - y_train: training labels for all subjects except the held-out one
    - y_test: test labels for the held-out subject
    - train_subjects: subject IDs for the training set
    - test_subjects: subject IDs for the test set (should all be the held-out subject)
    - test_paths: file paths for the test set examples
    - class_names: list of class names corresponding to label indices
    The function uses the build_dataset() function to load and preprocess the data, and then applies LeaveOneGroupOut to create the LOSO split.
    Raises ValueError if the held-out subject is not found in the dataset, or if build_dataset() does not return subjects.
    """
    built = build_dataset(data_dir, target_len=target_len, normalize=True)

    if len(built) == 4:
        X, y_str, subjects, paths = built
    elif len(built) == 3:
        raise ValueError(
            "build_dataset() did not return subjects. LOSO requires subject IDs. "
            "Expected something like: X, y_str, subjects, paths"
        )
    else:
        raise ValueError(
            "Unexpected build_dataset() return format. LOSO version requires subject IDs."
        )

    y, le = encode_labels(y_str)

    subjects = np.asarray(subjects)
    paths = np.asarray(paths)

    unique_subjects = np.unique(subjects)
    if held_out_subject not in unique_subjects:
        raise ValueError(
            f"Subject '{held_out_subject}' not found.\n"
            f"Available subjects: {', '.join(map(str, unique_subjects))}"
        )

    logo = LeaveOneGroupOut()

    for train_idx, test_idx in logo.split(X, y, groups=subjects):
        test_subjects = np.unique(subjects[test_idx])
        if len(test_subjects) == 1 and test_subjects[0] == held_out_subject:
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            train_subjects = subjects[train_idx]
            test_subjects = subjects[test_idx]
            test_paths = paths[test_idx]
            return (
                X_train,
                X_test,
                y_train,
                y_test,
                train_subjects,
                test_subjects,
                test_paths,
                list(le.classes_),
            )

    raise RuntimeError(f"Could not construct LOSO split for subject '{held_out_subject}'")


def choose_subset(X: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """ Randomly choose a subset of n samples from X using the provided random generator. 
    If n is greater than the number of samples in X, all samples are returned. 
    Returns the chosen subset as a numpy array. """
    n = min(n, len(X))
    indices = rng.choice(len(X), size=n, replace=False)
    return X[indices]


def to_channels_first(x: np.ndarray, device: torch.device) -> torch.Tensor:
    """ Convert the input array x to a PyTorch tensor with channels first format (N, C, T) and move it to the specified device. 
    The input x is expected to be in shape (N, T, C). Returns the converted tensor. 
    """
    return torch.tensor(x, dtype=torch.float32, device=device).permute(0, 2, 1)


def load_shap():
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "This script requires the 'shap' package. Install it with: pip install shap"
            ) from exc
    return shap


def normalize_shap_output(
    shap_values,
    ranked_outputs: int,
    num_classes: int,) -> List[np.ndarray]:
    """ Normalize the SHAP output to a consistent format. SHAP can return different shapes depending on the model and version."""
    if isinstance(shap_values, list):
        normalized = []
        for v in shap_values:
            if isinstance(v, torch.Tensor):
                normalized.append(v.detach().cpu().numpy())
            else:
                normalized.append(np.asarray(v))
        return normalized

    if isinstance(shap_values, torch.Tensor):
        arr = shap_values.detach().cpu().numpy()
    else:
        arr = np.asarray(shap_values)

    if arr.ndim == 3:
        return [arr]

    if arr.ndim == 4:
        if arr.shape[-1] == ranked_outputs or arr.shape[-1] == num_classes:
            return [arr[..., i] for i in range(arr.shape[-1])]
        if arr.shape[0] == ranked_outputs or arr.shape[0] == num_classes:
            return [arr[i] for i in range(arr.shape[0])]

    raise ValueError(
        f"Unsupported SHAP value shape {arr.shape}. Inspect the returned object and adapt the parser."
        )


def explain_with_shap(
    model: nn.Module,
    background_cf: torch.Tensor,
    explain_cf: torch.Tensor,
    ranked_outputs: int,):
    shap = load_shap()
    explainer = shap.GradientExplainer(model, background_cf)
    shap_values, indexes = explainer.shap_values(explain_cf, ranked_outputs=ranked_outputs)
    return shap_values, indexes


def explain_with_shap_forced_class(model: nn.Module,
                                   background_cf: torch.Tensor,
                                   explain_cf: torch.Tensor,
                                   class_idx: int,):
    shap = load_shap()
    explainer = shap.GradientExplainer(model, background_cf)

    shap_values_raw = explainer.shap_values(explain_cf)

    if isinstance(shap_values_raw, list):
        if class_idx >= len(shap_values_raw):
            raise ValueError(
                f"Requested class index {class_idx}, but SHAP returned only {len(shap_values_raw)} outputs."
            )
        shap_values_raw = [shap_values_raw[class_idx]]
    else:
        if isinstance(shap_values_raw, torch.Tensor):
            shap_values_raw = shap_values_raw.detach().cpu().numpy()
        else:
            shap_values_raw = np.asarray(shap_values_raw)

        if shap_values_raw.ndim != 4:
            raise ValueError(
                f"Expected 4D SHAP output for forced class selection, got shape {shap_values_raw.shape}."
            )

        if shap_values_raw.shape[-1] > class_idx:
            shap_values_raw = shap_values_raw[..., class_idx]
        elif shap_values_raw.shape[0] > class_idx:
            shap_values_raw = shap_values_raw[class_idx]
        else:
            raise ValueError(
                f"Could not select class index {class_idx} from SHAP output shape {shap_values_raw.shape}."
            )

    ranked_indexes = np.array([[class_idx]])
    return shap_values_raw, ranked_indexes


def predict(model: nn.Module, xb_cf: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """ Get the predicted probabilities and class indices from the model for the given input tensor."""
    with torch.no_grad():
        logits = model(xb_cf)
        probs = torch.softmax(logits, dim=1)
        pred_idx = probs.argmax(dim=1)
    return probs.detach().cpu().numpy(), pred_idx.detach().cpu().numpy()


def aggregate_sensor_importance(shap_arr: np.ndarray) -> np.ndarray:
    """ Aggregate the SHAP values across time steps to get a single importance value per sensor channel."""
    return np.abs(shap_arr).mean(axis=(0, 2))


def aggregate_time_importance(shap_arr: np.ndarray) -> np.ndarray:
    """ """
    return np.abs(shap_arr).mean(axis=(0, 1))


def save_sensor_bar_plot(sensor_names: List[str],
                         importances: np.ndarray,
                         output_path: Path,
                         title: str,) -> None:
    """ Save a bar plot of mean absolute SHAP values per sensor channel. The input importances should be a 1D array with length equal to the number of sensor channels."""
    order = np.argsort(importances)[::-1]
    names_sorted = [sensor_names[i] for i in order]
    vals_sorted = importances[order]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(vals_sorted)), vals_sorted)
    plt.xticks(range(len(vals_sorted)), names_sorted, rotation=45, ha="right")
    plt.ylabel("mean(|SHAP|)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_time_line_plot(importances: np.ndarray, output_path: Path, title: str) -> None:
    """ Save a line plot of mean absolute SHAP values across time steps. The input importances should be a 1D array with length equal to the number of time steps."""
    plt.figure(figsize=(10, 4))
    plt.plot(importances)
    plt.xlabel("Time step")
    plt.ylabel("mean(|SHAP|)")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_sample_heatmap(sample_shap: np.ndarray,sensor_names: List[str],output_path: Path,title: str,) -> None:
    plt.figure(figsize=(12, 5))
    plt.imshow(sample_shap, aspect="auto")
    plt.yticks(range(len(sensor_names)), sensor_names)
    plt.xlabel("Time step")
    plt.ylabel("Sensor channel")
    plt.title(title)
    plt.colorbar(label="SHAP value")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_summary_text(output_path: Path,
                      sensor_names: List[str],
                      sensor_importance: np.ndarray,
                      class_name: str,
                      explained_indices: np.ndarray,
                      predicted_labels: List[str],
                      true_labels: List[str],
                      held_out_subject: str,) -> None:
    order = np.argsort(sensor_importance)[::-1]
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(f"Held-out LOSO subject: {held_out_subject}\n")
        f.write(f"Explained output class: {class_name}\n")
        f.write(f"Explained sample indices (within held-out subject set): {explained_indices.tolist()}\n\n")
        f.write("Per-sample predictions\n")
        f.write("----------------------\n")
        for idx, pred, truth in zip(explained_indices, predicted_labels, true_labels):
            f.write(f"sample={int(idx):03d} predicted={pred} true={truth}\n")

        f.write("\nGlobal sensor ranking (mean absolute SHAP)\n")
        f.write("-----------------------------------------\n")
        for rank, sensor_idx in enumerate(order, start=1):
            f.write(
                f"{rank:02d}. {sensor_names[sensor_idx]}: {float(sensor_importance[sensor_idx]):.8f}\n"
            )


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    payload = load_payload(args.model_path)
    target_len = args.target_len if args.target_len is not None else int(payload.get("target_len", 512))
    sensor_names = list(payload.get("sensor_cols", SENSOR_COLS))
    class_names = list(payload.get("label_classes", []))

    model = build_model_from_payload(payload, device)
    
    (
        X_train,
        X_test,
        _,
        y_test,
        train_subjects,
        test_subjects,
        test_paths,
        encoded_class_names,
    ) = load_data_loso(
        data_dir=args.data_dir,
        target_len=target_len,
        held_out_subject=args.subject,
    )

    if not class_names:
        class_names = encoded_class_names

    if args.force_class is not None and args.force_class not in class_names:
        raise ValueError(
            f"Class '{args.force_class}' not found.\n"
            f"Available classes: {', '.join(map(str, class_names))}"
        )

    print(f"LOSO held-out subject: {args.subject}", flush=True)
    print(f"Training samples: {len(X_train)} from {len(np.unique(train_subjects))} subjects", flush=True)
    print(f"Test samples: {len(X_test)} from subject {np.unique(test_subjects).tolist()}", flush=True)
    if args.force_class is not None:
        print(f"Explaining forced class: {args.force_class}", flush=True)

    output_dir = Path(args.output_dir) / f"subject_{args.subject}"
    if args.force_class is not None:
        output_dir = output_dir / f"class_{args.force_class}"
    output_dir.mkdir(parents=True, exist_ok=True)

    background = choose_subset(X_train, args.background_size, rng)
    explain_indices = rng.choice(len(X_test), size=min(args.num_explain, len(X_test)), replace=False)
    explain_x = X_test[explain_indices]
    explain_y = y_test[explain_indices]
    explain_paths = test_paths[explain_indices]

    background_cf = to_channels_first(background, device)
    explain_cf = to_channels_first(explain_x, device)

    probs, pred_idx = predict(model, explain_cf)
    pred_labels = [class_names[i] for i in pred_idx]
    true_labels = [class_names[i] for i in explain_y]

    if args.force_class is not None:
        class_idx = class_names.index(args.force_class)
        shap_values_raw, ranked_indexes = explain_with_shap_forced_class(
            model=model,
            background_cf=background_cf,
            explain_cf=explain_cf,
            class_idx=class_idx,
        )
        effective_ranked_outputs = 1
    else:
        shap_values_raw, ranked_indexes = explain_with_shap(
            model=model,
            background_cf=background_cf,
            explain_cf=explain_cf,
            ranked_outputs=args.ranked_outputs,
        )
        effective_ranked_outputs = args.ranked_outputs

    shap_values_list = normalize_shap_output(
        shap_values_raw,
        ranked_outputs=effective_ranked_outputs,
        num_classes=len(class_names),
    )

    if isinstance(ranked_indexes, torch.Tensor):
        ranked_indexes = ranked_indexes.detach().cpu().numpy()
    else:
        ranked_indexes = np.asarray(ranked_indexes)

    if ranked_indexes.ndim == 1:
        ranked_indexes = ranked_indexes[:, None]

    np.save(output_dir / "predicted_probabilities.npy", probs)
    np.save(output_dir / "explained_sample_indices.npy", explain_indices)
    np.save(output_dir / "explained_sample_paths.npy", explain_paths)

    for output_rank, shap_arr in enumerate(shap_values_list):
        if args.force_class is not None:
            class_idx = class_names.index(args.force_class)
        elif ranked_indexes.size:
            class_idx = int(ranked_indexes[0, output_rank])
        else:
            class_idx = int(pred_idx[0])

        class_name = class_names[class_idx]

        sensor_importance = aggregate_sensor_importance(shap_arr)
        time_importance = aggregate_time_importance(shap_arr)

        np.save(output_dir / f"shap_values_rank{output_rank + 1}.npy", shap_arr)
        np.save(output_dir / f"sensor_importance_rank{output_rank + 1}.npy", sensor_importance)
        np.save(output_dir / f"time_importance_rank{output_rank + 1}.npy", time_importance)

        save_sensor_bar_plot(
            sensor_names=sensor_names,
            importances=sensor_importance,
            output_path=output_dir / f"sensor_importance_rank{output_rank + 1}.png",
            title=f"Global sensor importance for LOSO subject {args.subject}: {class_name}",
        )
        save_time_line_plot(
            importances=time_importance,
            output_path=output_dir / f"time_importance_rank{output_rank + 1}.png",
            title=f"Global time-step importance for LOSO subject {args.subject}: {class_name}",
        )
        save_summary_text(
            output_path=output_dir / f"summary_rank{output_rank + 1}.txt",
            sensor_names=sensor_names,
            sensor_importance=sensor_importance,
            class_name=class_name,
            explained_indices=explain_indices,
            predicted_labels=pred_labels,
            true_labels=true_labels,
            held_out_subject=args.subject,
        )

        for sample_pos, test_idx in enumerate(explain_indices):
            predicted_class_name = class_names[int(pred_idx[sample_pos])]
            true_class_name = class_names[int(explain_y[sample_pos])]
            confidence = float(probs[sample_pos, pred_idx[sample_pos]])
            title = (
                f"subject={args.subject} sample={int(test_idx)} "
                f"true={true_class_name} predicted={predicted_class_name} p={confidence:.3f}"
            )
            save_sample_heatmap(
                sample_shap=shap_arr[sample_pos],
                sensor_names=sensor_names,
                output_path=output_dir / f"sample_{int(test_idx):03d}_rank{output_rank + 1}.png",
                title=title,
            )

    print("\nSaved LOSO SHAP outputs to:", output_dir.resolve(), flush=True)
    print("Files:", flush=True)
    for path in sorted(output_dir.iterdir()):
        print(" -", path.name, flush=True)


if __name__ == "__main__":
    main()