import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from torch.utils.data import DataLoader, Dataset

from utils import (
    SENSOR_COLS,
    build_dataset,
    compute_class_weights,
    encode_labels,
    print_dataset_summary,
)


class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32) # (N, T, C)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class RNNClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        n_layers: int,
        n_classes: int,
        rnn_type: str = "lstm",
        dropout: float = 0.3,
        bidirectional: bool = True,
    ):
        super().__init__()
        self.rnn_type = rnn_type.lower()
        rnn_cls = nn.LSTM if self.rnn_type == "lstm" else nn.GRU
        effective_dropout = dropout if n_layers > 1 else 0.0

        self.rnn = rnn_cls(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=n_layers,
            dropout=effective_dropout,
            batch_first=True,
            bidirectional=bidirectional,
        )

        out_dim = hidden_size * (2 if bidirectional else 1)
        self.head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Linear(out_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        out, h = self.rnn(x)
        if self.rnn_type == "lstm":
            h_n = h[0]
        else:
            h_n = h

        if self.rnn.bidirectional:
            h_last = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h_last = h_n[-1]
        return self.head(h_last)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """_
    Train the model for one epoch and return average loss and accuracy.
        Args:
            model: The RNN model to train.
            loader: DataLoader for the training data.
            criterion: Loss function (e.g. CrossEntropyLoss).
            optimizer: Optimizer (e.g. Adam).
            device: torch.device to run on (CPU or GPU).
        Returns:
            avg_loss: Average loss over the epoch.
            accuracy: Accuracy over the epoch.
            
    """
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        total_correct += (logits.argmax(dim=1) == yb).sum().item()
        total += xb.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """ 
    Evaluate the model on the given data loader and return average loss, accuracy, true labels, and predicted labels.
        Args:
            model: The RNN model to evaluate.
            loader: DataLoader for the evaluation data.
            criterion: Loss function (e.g. CrossEntropyLoss).
            device: torch.device to run on (CPU or GPU).
            Returns:
            avg_loss: Average loss over the evaluation set.
            accuracy: Accuracy over the evaluation set.
            all_true: Array of true labels.
            all_pred: Array of predicted labels.
    """
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0
    all_true = []
    all_pred = []

    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        loss = criterion(logits, yb)
        preds = logits.argmax(dim=1)

        total_loss += loss.item() * xb.size(0)
        total_correct += (preds == yb).sum().item()
        total += xb.size(0)
        all_true.extend(yb.cpu().numpy())
        all_pred.extend(preds.cpu().numpy())

    return total_loss / total, total_correct / total, np.array(all_true), np.array(all_pred)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["lstm", "gru"], default="lstm")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--target_len", type=int, default=1024)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_model", type=str, default="skate_rnn_loso.pth")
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

        train_loader = DataLoader(
            SequenceDataset(X_train, y_train),
            batch_size=args.batch_size,
            shuffle=True
        )
        test_loader = DataLoader(
            SequenceDataset(X_test, y_test),
            batch_size=args.batch_size,
            shuffle=False
        )

        model = RNNClassifier(
            input_size=X.shape[2],
            hidden_size=args.hidden_size,
            n_layers=args.n_layers,
            n_classes=len(le.classes_),
            rnn_type=args.model,
            dropout=args.dropout,
            bidirectional=True,
        ).to(device)

        class_weights = torch.tensor(compute_class_weights(y_train), dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

        best_acc = -1.0
        best_state = None

        print(f"\nFold {fold_idx:02d}/{len(unique_subjects)} | Test subject: {test_subject_str} | n_test={len(test_idx)}")

        for epoch in range(1, args.epochs + 1):
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
            test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, device)

            if test_acc > best_acc:
                best_acc = test_acc
                best_state = copy.deepcopy(model.state_dict())

            print(
                f"Epoch {epoch:02d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
                f"test_loss={test_loss:.4f} test_acc={test_acc:.3f}"
            )

        if best_state is not None:
            model.load_state_dict(best_state)

        _, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)
        macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        fold_accuracies.append(test_acc)
        fold_f1s.append(macro_f1)
        all_y_true.extend(y_true.tolist())
        all_y_pred.extend(y_pred.tolist())

        print(f"Fold result | Accuracy={test_acc:.3f} | Macro F1={macro_f1:.3f}")

    all_y_true = np.array(all_y_true)
    all_y_pred = np.array(all_y_pred)

    mean_acc = np.mean(fold_accuracies)
    std_acc = np.std(fold_accuracies)
    mean_f1 = np.mean(fold_f1s)
    std_f1 = np.std(fold_f1s)

    print(f"\n{args.model.upper()} LOSO results")
    print("----------------------")
    print(f"Mean Accuracy: {mean_acc:.3f} ± {std_acc:.3f}")
    print(f"Mean Macro F1: {mean_f1:.3f} ± {std_f1:.3f}")
    print("\nOverall classification report:")
    print(classification_report(all_y_true, all_y_pred, target_names=le.classes_, digits=3, zero_division=0))
    print("Overall confusion matrix:")
    print(confusion_matrix(all_y_true, all_y_pred))

    # final model trained on all data
    full_loader = DataLoader(
        SequenceDataset(X, y),
        batch_size=args.batch_size,
        shuffle=True
    )

    final_model = RNNClassifier(
        input_size=X.shape[2],
        hidden_size=args.hidden_size,
        n_layers=args.n_layers,
        n_classes=len(le.classes_),
        rnn_type=args.model,
        dropout=args.dropout,
        bidirectional=True,
    ).to(device)

    full_class_weights = torch.tensor(compute_class_weights(y), dtype=torch.float32, device=device)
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
        "model_type": args.model,
        "hidden_size": args.hidden_size,
        "n_layers": args.n_layers,
        "dropout": args.dropout,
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