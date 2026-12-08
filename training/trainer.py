from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .evaluator import evaluate


def train_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return (
        total_loss / total if total else 0.0,
        correct / total if total else 0.0,
    )


def gradient_ascent_epoch(
    model: nn.Module,
    forget_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Apply gradient ascent to maximize CrossEntropyLoss on forget samples."""
    model.train()
    cross_entropy_total = 0.0
    target_predictions = 0
    total = 0

    for images, labels in forget_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        cross_entropy = criterion(logits, labels)
        (-cross_entropy).backward()
        optimizer.step()

        cross_entropy_total += cross_entropy.item() * labels.size(0)
        target_predictions += (logits.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    forget_loss = cross_entropy_total / total if total else 0.0
    forget_accuracy = target_predictions / total if total else 0.0
    return forget_loss, forget_accuracy


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
) -> dict[str, list[dict[str, Any]]]:
    history: dict[str, list[dict[str, Any]]] = {"epochs": []}

    for epoch in range(1, epochs + 1):
        train_loss, train_accuracy = train_epoch(
            model, train_loader, optimizer, criterion, device
        )
        test_metrics = evaluate(model, test_loader, criterion, device)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "per_class_accuracy": test_metrics["per_class_accuracy"],
            "confusion_matrix": test_metrics["confusion_matrix"],
        }
        history["epochs"].append(epoch_record)
        print(
            f"Epoch {epoch}/{epochs} - "
            f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
            f"test_loss={test_metrics['loss']:.4f} test_acc={test_metrics['accuracy']:.4f}"
        )

    return history


def gradient_ascent_unlearn(
    model: nn.Module,
    forget_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    target_class: int,
) -> dict[str, list[dict[str, Any]]]:
    history: dict[str, list[dict[str, Any]]] = {"epochs": []}

    for epoch in range(1, epochs + 1):
        forget_loss, forget_accuracy = gradient_ascent_epoch(
            model, forget_loader, optimizer, criterion, device
        )
        test_metrics = evaluate(model, test_loader, criterion, device)

        epoch_record = {
            "epoch": epoch,
            "forget_loss": forget_loss,
            "forget_accuracy_before_update": forget_accuracy,
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "target_class": target_class,
            "target_class_accuracy": test_metrics["per_class_accuracy"][str(target_class)]["accuracy"],
            "per_class_accuracy": test_metrics["per_class_accuracy"],
            "confusion_matrix": test_metrics["confusion_matrix"],
        }
        history["epochs"].append(epoch_record)
        print(
            f"Ascent epoch {epoch}/{epochs} - "
            f"forget_loss={forget_loss:.4f} "
            f"forget_acc_before_update={forget_accuracy:.4f} "
            f"test_acc={test_metrics['accuracy']:.4f} "
            f"digit_{target_class}_acc={epoch_record['target_class_accuracy']:.4f}"
        )

    return history

def random_wrong_labels(
    labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Sample a random label different from each original label."""

    if num_classes < 2:
        raise ValueError("At least two classes are required")

    random_labels = torch.randint(
        low=0,
        high=num_classes - 1,
        size=labels.shape,
        device=labels.device,
    )

    # Skip the original label
    random_labels += (random_labels >= labels).long()

    return random_labels


def random_relabel_epoch(
    model: nn.Module,
    forget_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Train forget samples using randomly assigned incorrect labels."""

    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in forget_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)

        wrong_labels = random_wrong_labels(
            labels,
            num_classes=logits.shape[1],
        )

        loss = criterion(logits, wrong_labels)

        # Ordinary gradient descent, but on incorrect labels
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        # Accuracy relative to the new, incorrect labels
        correct += (
            logits.argmax(dim=1) == wrong_labels
        ).sum().item()

        total += labels.size(0)

    return (
        total_loss / total if total else 0.0,
        correct / total if total else 0.0,
    )

def unlearn_model(
    model: nn.Module,
    update_loader: DataLoader,
    test_loader: DataLoader,
    optimizer: Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    target_class: int,
    method: str = "gradient_ascent",
) -> dict[str, list[dict[str, Any]]]:

    history = {"epochs": []}

    for epoch in range(1, epochs + 1):

        # -------------------------------------
        # Select unlearning method
        # -------------------------------------

        if method == "gradient_ascent":
            train_loss, train_accuracy = gradient_ascent_epoch(
                model, update_loader, optimizer, criterion, device
            )

        elif method == "random_relabel":
            train_loss, train_accuracy = random_relabel_epoch(
                model, update_loader, optimizer, criterion, device
            )

        elif method == "retain_finetune":
            train_loss, train_accuracy = train_epoch(
                model, update_loader, optimizer, criterion, device
            )

        else:
            raise ValueError(f"Unknown unlearning method: {method}")

        # -------------------------------------
        # Shared evaluation
        # -------------------------------------

        test_metrics = evaluate(
            model, test_loader, criterion, device
        )

        per_class = test_metrics["per_class_accuracy"]

        target_accuracy = per_class[str(target_class)]["accuracy"]

        retained_correct = sum(
            stats["correct"]
            for label, stats in per_class.items()
            if int(label) != target_class
        )

        retained_total = sum(
            stats["total"]
            for label, stats in per_class.items()
            if int(label) != target_class
        )

        retained_accuracy = (
            retained_correct / retained_total
            if retained_total else 0.0
        )

        # -------------------------------------
        # Record epoch metrics
        # -------------------------------------

        epoch_record = {
            "epoch": epoch,
            "method": method,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "train_label_type": (
                "random_incorrect"
                if method == "random_relabel"
                else "original"
            ),
            "test_loss": test_metrics["loss"],
            "test_accuracy": test_metrics["accuracy"],
            "target_class": target_class,
            "target_class_accuracy": target_accuracy,
            "retained_class_accuracy": retained_accuracy,
            "per_class_accuracy": per_class,
            "confusion_matrix": test_metrics["confusion_matrix"],
            "optimizer_steps": epoch * len(update_loader),
        }

        # Preserve legacy gradient-ascent history fields
        if method == "gradient_ascent":
            epoch_record["forget_loss"] = train_loss
            epoch_record["forget_accuracy_before_update"] = (
                train_accuracy
            )

        history["epochs"].append(epoch_record)

        print(
            f"[{method}] Epoch {epoch}/{epochs} - "
            f"train_loss={train_loss:.4f} "
            f"target_acc={target_accuracy:.4f} "
            f"retained_acc={retained_accuracy:.4f} "
            f"test_acc={test_metrics['accuracy']:.4f}"
        )

    return history