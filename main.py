import argparse
import json
from pathlib import Path

import torch
from torch import nn

from config import ExperimentConfig
from data.mnist import (
    create_mnist_loaders,
    create_unlearning_loaders,
)
from models.cnn import SimpleCNN
from training.evaluator import evaluate
from training.trainer import unlearn_model, train_model
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.reproducibility import get_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MNIST class-exclusion training framework")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Train an MNIST CNN")
    train_parser.add_argument("--experiment", choices=["full", "exclude"], default="full")
    train_parser.add_argument("--target-class", type=int, default=None)
    train_parser.add_argument("--epochs", type=int, default=5)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--learning-rate", type=float, default=1e-3)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--data-dir", default="./data")
    train_parser.add_argument("--output-dir", default="./")
    train_parser.add_argument("--num-workers", type=int, default=2)

    eval_parser = subparsers.add_parser("evaluate", help="Evaluate a saved checkpoint")
    eval_parser.add_argument("--checkpoint", required=True)
    eval_parser.add_argument("--data-dir", default="./data")
    eval_parser.add_argument("--batch-size", type=int, default=64)
    eval_parser.add_argument("--num-workers", type=int, default=2)
    eval_parser.add_argument("--output", default=None)

    unlearn_parser = subparsers.add_parser("unlearn", help="Unlearn a specific class from the model")
    unlearn_parser.add_argument("--checkpoint", required=True, help="Path to the model checkpoint")
    unlearn_parser.add_argument("--target-class", type=int, required=True, help="Class index to unlearn")
    unlearn_parser.add_argument("--epochs", type=int, default=1, help="Number of epochs for unlearning")
    unlearn_parser.add_argument("--batch-size", type=int, default=64, help="Batch size for unlearning")
    unlearn_parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate for unlearning")
    unlearn_parser.add_argument("--seed", type=int, default=42, help="Random seed")
    unlearn_parser.add_argument("--data-dir", default="./data", help="Data directory")
    unlearn_parser.add_argument("--output-dir", default="./", help="Output directory")
    unlearn_parser.add_argument("--num-workers", type=int, default=2, help="Number of workers for data loading")
    
    unlearn_parser.add_argument("--method", choices=[
        "gradient_ascent",
        "random_relabel",
        "retain_finetune",
    ], default="gradient_ascent", help="Unlearning method to apply")

    return parser


def validate_experiment(config: ExperimentConfig) -> None:
    if config.experiment == "exclude":
        if config.target_class is None:
            raise ValueError("--target-class is required for --experiment exclude")
        if config.target_class not in range(10):
            raise ValueError("--target-class must be between 0 and 9")
    elif config.target_class is not None:
        raise ValueError("--target-class is only valid with --experiment exclude")


def train(config: ExperimentConfig) -> tuple[dict, Path, Path]:
    validate_experiment(config)
    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    excluded_class = config.target_class if config.experiment == "exclude" else None
    training_dataset, test_dataset, train_loader, test_loader = create_mnist_loaders(
        data_dir=config.data_dir,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        excluded_class=excluded_class,
    )

    print(f"Training samples: {len(training_dataset)}")
    print(f"Test samples: {len(test_dataset)}")

    model = SimpleCNN(num_classes=10).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    criterion = nn.CrossEntropyLoss()

    history = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=config.epochs,
    )
    final_evaluation = evaluate(model, test_loader, criterion, device)

    checkpoint_name = (
        f"mnist_exclude_class_{excluded_class}_seed_{config.seed}.pt"
        if excluded_class is not None
        else f"mnist_full_seed_{config.seed}.pt"
    )
    result_name = checkpoint_name.replace(".pt", ".json")

    output_root = Path(config.output_dir)
    checkpoint_path = output_root / "checkpoints" / "baselines" / checkpoint_name
    result_path = output_root / "results" / result_name

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": {"name": "SimpleCNN", "num_classes": 10},
        "training_config": config.to_dict(),
        "random_seed": config.seed,
        "training_history": history,
        "excluded_class": excluded_class,
        "final_evaluation": final_evaluation,
    }
    save_checkpoint(checkpoint_path, checkpoint)

    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_record = {
        "training_config": config.to_dict(),
        "random_seed": config.seed,
        "excluded_class": excluded_class,
        "training_history": history,
        "final_evaluation": final_evaluation,
    }
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(result_record, handle, indent=2)

    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved results: {result_path}")
    print(f"Final test accuracy: {final_evaluation['accuracy']:.4f}")
    if excluded_class is not None:
        print(
            "Excluded class "
            f"{excluded_class} test accuracy: "
            f"{final_evaluation['per_class_accuracy'][str(excluded_class)]['accuracy']:.4f}"
        )
    return checkpoint, checkpoint_path, result_path


def evaluate_checkpoint(args: argparse.Namespace) -> None:
    set_seed(42)
    device = get_device()
    checkpoint = load_checkpoint(args.checkpoint, map_location=device)
    model_config = checkpoint.get("model_config", {})
    num_classes = int(model_config.get("num_classes", 10))
    model = SimpleCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    _, test_dataset, _, test_loader = create_mnist_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        excluded_class=None,
    )
    metrics = evaluate(model, test_loader, nn.CrossEntropyLoss(), device)

    output = {
        "checkpoint": args.checkpoint,
        "test_samples": len(test_dataset),
        "excluded_class": checkpoint.get("excluded_class"),
        "evaluation": metrics,
    }
    print(json.dumps(output, indent=2))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", encoding="utf-8") as handle:
            json.dump(output, handle, indent=2)


def unlearn_class(config: ExperimentConfig, source_checkpoint: dict, source_checkpoint_path: str) -> None:
    if config.target_class is None:
        raise ValueError("--target-class is required")
    if config.target_class not in range(10):
        raise ValueError("--target-class must be between 0 and 9")
    if config.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if (
        source_checkpoint.get("excluded_class") is not None
        or source_checkpoint.get("unlearning_method") is not None
    ):
        raise ValueError("Start from a fully trained, non-unlearned checkpoint")

    set_seed(config.seed)
    device = get_device()
    print(f"Using device: {device}")

    if config.method == "retain_finetune":

        # Retain dataset: all classes except target class
        update_dataset, test_dataset, update_loader, test_loader = (
            create_mnist_loaders(
                data_dir=config.data_dir,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                excluded_class=config.target_class,
            )
        )

        print(f"Retained samples: {len(update_dataset)}")

    else:

        # Forget dataset: target class only
        update_dataset, test_dataset, update_loader, test_loader = (
            create_unlearning_loaders(
                data_dir=config.data_dir,
                target_class=config.target_class,
                batch_size=config.batch_size,
                num_workers=config.num_workers,
            )
        )

        print(f"Forget samples: {len(update_dataset)}")

    print(f"Unlearning method: {config.method}")
    print(f"Complete test samples: {len(test_dataset)}")

    model_config = source_checkpoint.get("model_config", {})
    num_classes = int(model_config.get("num_classes", 10))
    model = SimpleCNN(num_classes=num_classes).to(device)
    model.load_state_dict(source_checkpoint["model_state_dict"])

    criterion = nn.CrossEntropyLoss()
    before_evaluation = evaluate(model, test_loader, criterion, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history = unlearn_model(
        model=model,
        update_loader=update_loader,
        test_loader=test_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        epochs=config.epochs,
        target_class=config.target_class,
        method=config.method,
    )
    final_evaluation = evaluate(model, test_loader, criterion, device)

    retained_class_correct = sum(
        final_evaluation["confusion_matrix"][digit][digit]
        for digit in range(10)
        if digit != config.target_class
    )
    retained_class_total = sum(
        sum(final_evaluation["confusion_matrix"][digit])
        for digit in range(10)
        if digit != config.target_class
    )

    learning_rate_label = f"lr_{config.learning_rate!r}"
    source_name = Path(source_checkpoint_path).stem
    checkpoint_name = (
        f"{source_name}_"
        f"{config.method}_"
        f"forget_{config.target_class}_"
        f"epochs_{config.epochs}_"
        f"bs_{config.batch_size}_"
        f"{learning_rate_label}_"
        f"seed_{config.seed}.pt"
    )
    result_name = checkpoint_name.replace(".pt", ".json")

    output_root = Path(config.output_dir)
    checkpoint_path = output_root / "checkpoints" / checkpoint_name
    result_path = output_root / "results" / result_name

    unlearn_checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": {"name": "SimpleCNN", "num_classes": num_classes},
        "source_checkpoint": str(source_checkpoint_path),
        "unlearning_method": ("gradient_ascent_cross_entropy" if config.method == "gradient_ascent" else config.method),
        "unlearning_config": {
            "target_class": config.target_class,
            "epochs": config.epochs,
            "batch_size": config.batch_size,
            "learning_rate": config.learning_rate,
            "seed": config.seed,
            "data_dir": config.data_dir,
            "num_workers": config.num_workers,
            "method": config.method,
            "update_dataset_size": len(update_dataset),
            "steps_per_epoch": len(update_loader),
        },
        "training_config": config.to_dict(),
        "random_seed": config.seed,
        "training_history": history,
        "excluded_class": None,
        "target_class": config.target_class,
        "before_evaluation": before_evaluation,
        "final_evaluation": final_evaluation,
        "retained_class_accuracy": (
            retained_class_correct / retained_class_total
            if retained_class_total else 0.0
        ),
    }
    save_checkpoint(checkpoint_path, unlearn_checkpoint)

    result_record = {
        "source_checkpoint": str(source_checkpoint_path),
        "unlearning_method": ("gradient_ascent_cross_entropy" if config.method == "gradient_ascent" else config.method),
        "unlearning_config": unlearn_checkpoint["unlearning_config"],
        "random_seed": config.seed,
        "target_class": config.target_class,
        "training_history": history,
        "before_evaluation": before_evaluation,
        "final_evaluation": final_evaluation,
        "retained_class_accuracy": unlearn_checkpoint["retained_class_accuracy"],
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    with result_path.open("w", encoding="utf-8") as handle:
        json.dump(result_record, handle, indent=2)

    print(f"Saved unlearning checkpoint: {checkpoint_path}")
    print(f"Saved unlearning results: {result_path}")
    print(f"Digit-{config.target_class} accuracy before: {before_evaluation['per_class_accuracy'][str(config.target_class)]['accuracy']:.4f}")
    print(f"Digit-{config.target_class} accuracy after: {final_evaluation['per_class_accuracy'][str(config.target_class)]['accuracy']:.4f}")
    print(f"Retained-class accuracy after: {unlearn_checkpoint['retained_class_accuracy']:.4f}")


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "train":
        config = ExperimentConfig(
            experiment=args.experiment,
            target_class=args.target_class,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            num_workers=args.num_workers,
        )
        train(config)
    elif args.command == "evaluate":
        evaluate_checkpoint(args)
    elif args.command == "unlearn":
        device = get_device()

        checkpoint = load_checkpoint(
            args.checkpoint,
            map_location=device,
        )

        config = ExperimentConfig(
            experiment="unlearn",
            target_class=args.target_class,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            num_workers=args.num_workers,
            method=args.method,
        )

        unlearn_class(
            config,
            checkpoint,
            args.checkpoint,
        )


if __name__ == "__main__":
    main()
