"""Stage 2: train a transfer-learning classifier on the Stage 1 splits.

Two phases: the new head is trained against a frozen backbone, then the upper
backbone is unfrozen and fine-tuned at a lower learning rate. Model selection and
early stopping use the validation split only; the test split is never touched
here.

Usage:
    uv run python scripts/train.py --config training/configs/resnet18.yaml
    uv run python scripts/train.py --config training/configs/smoke.yaml --device cpu
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch import nn

from anime_training.config import IMAGENET_MEAN, IMAGENET_STD, Config
from anime_training.data import (
    KnownDataset,
    build_loader,
    load_class_map,
    split_path,
)
from anime_training.engine import (
    EarlyStopping,
    TrainingHistory,
    evaluate,
    run_phase,
    seed_everything,
)
from anime_training.models import (
    GRADCAM_LAYER,
    build_model,
    freeze_backbone,
    select_device,
    trainable_parameter_count,
    unfreeze_from,
)
from anime_training.transforms import (
    build_inference_transform,
    build_train_transform,
    resize_edge,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a YAML training config")
    parser.add_argument("--device", default=None, help="Override device (cpu, cuda, mps)")
    parser.add_argument("--output-dir", default=str(MODELS_DIR))
    args = parser.parse_args()

    config = Config.from_yaml(args.config)
    seed_everything(config.seed)
    device = select_device(args.device)

    class_map = load_class_map()
    train_transform = build_train_transform(config.data, config.augment)
    inference_transform = build_inference_transform(config.data)

    train_dataset = KnownDataset(split_path("known_train"), train_transform, class_map)
    # Validation deliberately uses the inference transform, so the number driving
    # model selection is measured through the pipeline that will run in the API.
    val_dataset = KnownDataset(split_path("known_validation"), inference_transform, class_map)

    train_loader = build_loader(
        train_dataset, config.data.batch_size, shuffle=True,
        num_workers=config.data.num_workers, seed=config.seed,
    )
    val_loader = build_loader(
        val_dataset, config.data.batch_size, shuffle=False,
        num_workers=config.data.num_workers,
    )

    model = build_model(config.model, class_map.num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.train.label_smoothing)
    history = TrainingHistory()
    stopper = EarlyStopping(config.train.early_stopping_patience, mode="max")

    print(f"config      : {config.name}")
    print(f"device      : {device}")
    print(f"architecture: {config.model.architecture}")
    print(f"input       : {config.data.input_size}px "
          f"(resize {resize_edge(config.data)} -> centre crop {config.data.input_size})")
    print(f"data        : {len(train_dataset)} train / {len(val_dataset)} val, "
          f"{class_map.num_classes} classes")

    # ---- Phase A: frozen backbone, head only -------------------------------
    freeze_backbone(model, config.model.architecture)
    trainable, total = trainable_parameter_count(model)
    print(f"\nPhase A (head only): {trainable:,} / {total:,} parameters trainable")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=config.train.head_lr,
        weight_decay=config.train.weight_decay,
    )
    stopped = run_phase(
        phase="head", epochs=config.train.head_epochs, model=model,
        train_loader=train_loader, val_loader=val_loader, criterion=criterion,
        optimizer=optimizer, scheduler=None, device=device, class_map=class_map,
        config=config, history=history, stopper=stopper,
    )

    # ---- Phase B: unfreeze upper backbone, fine-tune ------------------------
    if not stopped:
        unfrozen = unfreeze_from(model, config.model.architecture, config.train.unfreeze_from)
        trainable, total = trainable_parameter_count(model)
        print(f"\nPhase B (fine-tune {', '.join(unfrozen)}): "
              f"{trainable:,} / {total:,} parameters trainable")

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=config.train.finetune_lr,
            weight_decay=config.train.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(config.train.finetune_epochs, 1)
        )
        run_phase(
            phase="finetune", epochs=config.train.finetune_epochs, model=model,
            train_loader=train_loader, val_loader=val_loader, criterion=criterion,
            optimizer=optimizer, scheduler=scheduler, device=device, class_map=class_map,
            config=config, history=history, stopper=stopper,
            epoch_offset=config.train.head_epochs,
        )

    # ---- Select best weights and record validation performance -------------
    stopper.restore(model)
    val_loss, val_metrics = evaluate(model, val_loader, criterion, device, class_map)
    print(f"\nBest checkpoint (epoch {stopper.best_epoch}): {val_metrics.summary()}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = {
        "model_version": "0.1.0",
        "config_name": config.name,
        "architecture": config.model.architecture,
        "num_classes": class_map.num_classes,
        "class_to_index": class_map.to_dict(),
        "index_to_slug": list(class_map.slugs),
        "input_size": config.data.input_size,
        "resize_edge": resize_edge(config.data),
        "center_crop_ratio": config.data.center_crop_ratio,
        "normalization": {"mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "pad_color": [114, 114, 114],
        "gradcam_layer": GRADCAM_LAYER[config.model.architecture],
        # Filled in by scripts/calibrate_threshold.py once the model exists.
        "rejection_threshold": None,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "best_epoch": stopper.best_epoch,
        "validation_metrics": {
            "loss": round(val_loss, 4),
            "top1_accuracy": round(val_metrics.top1_accuracy, 4),
            "macro_precision": round(val_metrics.macro_precision, 4),
            "macro_recall": round(val_metrics.macro_recall, 4),
            "macro_f1": round(val_metrics.macro_f1, 4),
            "per_class": val_metrics.per_class,
        },
        "training_config": config.to_dict(),
    }

    checkpoint_path = output_dir / f"{config.name}.pt"
    torch.save({"state_dict": model.state_dict(), "metadata": metadata}, checkpoint_path)
    (output_dir / f"{config.name}.metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / f"{config.name}.history.json").write_text(
        json.dumps(history.to_dict(), indent=2) + "\n", encoding="utf-8"
    )

    size_mb = checkpoint_path.stat().st_size / (1024 * 1024)
    print(f"\nSaved {checkpoint_path} ({size_mb:.1f} MB)")
    print(f"Saved {output_dir / f'{config.name}.metadata.json'}")
    print("\nNext: calibrate the rejection threshold on the OOD validation set.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
