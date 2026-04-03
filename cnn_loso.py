import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import LeaveOneGroupOut

from utils import (
    SENSOR_COLS,
    build_dataset,
    encode_labels,
    compute_class_weights,
    print_dataset_summary,
    IMUDataset,
)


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


def train_one_epoch(model, loader, criterion, optimizer, device):
    """ 
    Train the model for one epoch on the given data loader. Returns average loss and accuracy.
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == yb).sum().item()
        total += xb.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device):
    """ 
    Evaluate the model on the given data loader. Returns average loss, accuracy, true labels, and predicted labels.
     """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    all_preds = []
    all_true = []

    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)

        logits = model(xb)
        loss = criterion(logits, yb)

        total_loss += loss.item() * xb.size(0)
        preds = logits.argmax(dim=1)

        total_correct += (preds == yb).sum().item()
        total += xb.size(0)

        all_preds.extend(preds.cpu().numpy())
        all_true.extend(yb.cpu().numpy())

    return total_loss / total, total_correct / total, np.array(all_true), np.array(all_preds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--target_len", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_model", type=str, default="skate_cnn_loso.pth")
    parser.add_argument("--no_normalize", action="store_true")
    args = parser.parse_args()

    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    normalize = not args.no_normalize

    X, y_str, subjects, _ = build_dataset(
        args.data_dir,
        target_len=args.target_len,
        normalize=normalize,
    )
    print_dataset_summary(X, y_str, subjects)

    y, le = encode_labels(y_str)

    logo = LeaveOneGroupOut()

    fold_accuracies = []
    fold_f1s = []
    all_y_true = []
    all_y_pred = []

    unique_subjects = np.unique(subjects)

    print("\nRunning LOSO cross-validation")
    print("-----------------------------")

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X, y, groups=subjects), start=1):
        test_subject = np.unique(subjects[test_idx])
        test_subject_str = ", ".join(test_subject)

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        train_ds = IMUDataset(X_train, y_train, channels_first=True)
        test_ds = IMUDataset(X_test, y_test, channels_first=True)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

        model = CNN1D(n_channels=X.shape[2], n_classes=len(le.classes_)).to(device)

        class_weights = compute_class_weights(y_train)
        class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

        best_test_acc = -1.0
        best_state = None

        print(f"\nFold {fold_idx:02d}/{len(unique_subjects)} | Test subject: {test_subject_str} | n_test={len(test_idx)}")

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            test_loss, test_acc, _, _ = eval_one_epoch(model, test_loader, criterion, device)

            if test_acc > best_test_acc:
                best_test_acc = test_acc
                best_state = copy.deepcopy(model.state_dict())

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)

        _, test_acc, y_true, y_pred = eval_one_epoch(model, test_loader, criterion, device)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        fold_accuracies.append(test_acc)
        fold_f1s.append(macro_f1)
        all_y_true.extend(y_true.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(
            f"Fold result | Accuracy={test_acc:.3f} | Macro F1={macro_f1:.3f}"
        )

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)

    print("\nCNN LOSO results")
    print("----------------")
    print(f"Mean Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
    print(f"Mean Macro F1: {mean_f1:.3f} ± {std_f1:.3f}")

    print("\nOverall classification report:")
    print(classification_report(all_y_true, all_y_pred, target_names=le.classes_, digits=3, zero_division=0))
    print("Overall confusion matrix:")
    print(confusion_matrix(all_y_true, all_y_pred))

    # final model trained on all data
    full_ds = IMUDataset(X, y, channels_first=True)
    full_loader = DataLoader(full_ds, batch_size=args.batch_size, shuffle=True)

    final_model = CNN1D(n_channels=X.shape[2], n_classes=len(le.classes_)).to(device)
    full_class_weights = torch.tensor(compute_class_weights(y), dtype=torch.float32).to(device)
    full_criterion = nn.CrossEntropyLoss(weight=full_class_weights)
    full_optimizer = torch.optim.Adam(final_model.parameters(), lr=args.lr, weight_decay=1e-4)

    for epoch in range(args.epochs):
        train_one_epoch(final_model, full_loader, full_criterion, full_optimizer, device)

    payload = {
        "model_state_dict": final_model.state_dict(),
        "label_classes": list(le.classes_),
        "target_len": args.target_len,
        "sensor_cols": SENSOR_COLS,
        "n_channels": X.shape[2],
        "n_classes": len(le.classes_),
        "normalize": normalize,
        "loso_mean_accuracy": float(mean_acc),
        "loso_std_accuracy": float(std_acc),
        "loso_mean_macro_f1": float(mean_f1),
        "loso_std_macro_f1": float(std_f1),
    }
    torch.save(payload, args.save_model)
    print(f"\nSaved model to: {args.save_model}")


if __name__ == "__main__":
    main()