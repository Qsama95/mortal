import json
import math
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import GestureImages, split_dataset
from .config import CHECKPOINT_VERSION
from .model import GestureModel, image_transform


def train(args, *, labels, split=None):
    if (
        args.epochs < 1 or args.batch_size < 1
        or not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        raise ValueError("Epochs, batch size and learning rate must be positive.")
    train_rows, valid_rows = split_dataset(args.data, args.seed, labels=labels) if split is None else split
    for name, rows in (("training", train_rows), ("validation", valid_rows)):
        present = {index for _, index in rows}
        missing = [label for index, label in enumerate(labels) if index not in present]
        if missing:
            raise ValueError(f"Missing classes in {name}: {', '.join(missing)}")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 4))
    training = DataLoader(GestureImages(train_rows, image_transform(training=True)),
                          batch_size=args.batch_size, shuffle=True)
    validation = DataLoader(GestureImages(valid_rows, image_transform()),
                            batch_size=args.batch_size)
    counts = Counter(index for _, index in train_rows)
    classes = len(labels)
    weights = torch.tensor([len(train_rows) / (classes * counts[i])
                            for i in range(classes)], device=device)
    model = GestureModel(pretrained=True, labels=labels).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    best_key = (-1.0, -1.0)
    history = []
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    report_path = args.checkpoint.with_suffix(".metrics.json")
    print(f"Device: {device} | training: {len(train_rows)} | validation: {len(valid_rows)}")

    for epoch in range(1, args.epochs + 1):
        model.train()
        for images, targets in training:
            optimizer.zero_grad()
            loss = loss_fn(model(images.to(device)), targets.to(device))
            loss.backward()
            optimizer.step()

        model.eval()
        confusion = torch.zeros(classes, classes, dtype=torch.int64)
        with torch.inference_mode():
            for images, targets in validation:
                predictions = model(images.to(device)).argmax(dim=1).cpu()
                confusion += torch.bincount(targets * classes + predictions,
                                            minlength=classes ** 2).reshape(classes, classes)
        correct = confusion.diag()
        recall = correct / confusion.sum(dim=1)
        accuracy = correct.sum().item() / len(valid_rows)
        macro_recall = recall.mean().item()
        metrics = {"epoch": epoch, "accuracy": accuracy, "macro_recall": macro_recall}
        history.append(metrics)
        print(f"Epoch {epoch}: accuracy {accuracy:.1%}, macro recall {macro_recall:.1%}")
        key = (macro_recall, accuracy)
        if key > best_key:
            best_key = key
            best = {**metrics, "confusion_matrix": confusion.tolist(),
                    "recall_by_label": dict(zip(labels, recall.tolist(), strict=True))}
            with TemporaryDirectory(dir=args.checkpoint.parent) as scratch:
                temporary = Path(scratch) / args.checkpoint.name
                torch.save({"version": CHECKPOINT_VERSION, "labels": list(labels),
                            "state_dict": model.state_dict()}, temporary)
                temporary.replace(args.checkpoint)

    report = {"labels": labels, "seed": args.seed, "batch_size": args.batch_size,
              "learning_rate": args.learning_rate, "device": str(device), "epochs": history, "best": best,
              "train_images": len(train_rows), "validation_images": len(valid_rows),
              "train_sessions": sorted({str(path.parent.relative_to(args.data)) for path, _ in train_rows}),
              "validation_sessions": sorted({str(path.parent.relative_to(args.data)) for path, _ in valid_rows})}
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.checkpoint} and {report_path}")

