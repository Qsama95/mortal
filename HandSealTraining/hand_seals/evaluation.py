import json
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset import GestureImages, IMAGE_SUFFIXES
from .model import image_transform, load_model


def read_holdout(root, labels, report):
    test_root = root.resolve()
    train_root = Path(report["data_root"])
    if test_root == train_root or train_root in test_root.parents or test_root in train_root.parents:
        raise ValueError("独立测试目录须和训练目录分开。")
    used_sessions = set(report["train_sessions"]) | set(report["validation_sessions"])
    rows = []
    for index, label in enumerate(labels):
        class_rows = []
        folder = test_root / label
        if folder.is_dir():
            for session in sorted(folder.iterdir()):
                if not session.is_dir():
                    continue
                files = sorted(p for p in session.iterdir()
                               if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                if files and str(session.relative_to(test_root)) in used_sessions:
                    raise ValueError(f"独立测试里发现训练或验证已用的同名批次：{session.name}")
                class_rows.extend((p, index) for p in files)
        if not class_rows:
            raise ValueError(f"独立测试缺少 {label} 的录制批次。")
        rows.extend(class_rows)
    return rows


@torch.inference_mode()
def run_predictions(model, images, threshold):
    scores, labels = model(images).softmax(1).max(1)
    return torch.where(scores >= threshold, labels, -1)


def evaluate(args, labels):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    report = json.loads(args.checkpoint.with_suffix(".metrics.json").read_text(encoding="utf-8"))
    rows = read_holdout(args.data, labels, report)
    dataset = GestureImages(rows, image_transform())
    model = load_model(args.checkpoint, labels=labels)
    baseline = load_model(args.baseline, labels=labels) if args.baseline else None
    if baseline is not None:
        previous_report = json.loads(args.baseline.with_suffix(".metrics.json").read_text(encoding="utf-8"))
        read_holdout(args.data, labels, previous_report)
    none = labels.index("none")
    results = {label: Counter() for label in labels}
    previous_correct = regressions = new_false_triggers = 0
    for images, targets in DataLoader(dataset, batch_size=16):
        predicted = run_predictions(model, images, args.threshold)
        for actual, returned in zip(targets.tolist(), predicted.tolist()):
            results[labels[actual]]["uncertain" if returned == -1 else labels[returned]] += 1
        if baseline is not None:
            earlier = run_predictions(baseline, images, args.threshold)
            was_correct = earlier == targets
            previous_correct += int(was_correct.sum())
            regressions += int((was_correct & (predicted != targets)).sum())
            quiet_before = (earlier == none) | (earlier == -1)
            quiet_now = (predicted == none) | (predicted == -1)
            new_false_triggers += int(((targets == none) & quiet_before & ~quiet_now).sum())

    stats = {
        "threshold": args.threshold, "images": len(rows),
        "sessions": sorted({str(p.parent.relative_to(args.data.resolve())) for p, _ in rows}),
        "correct": sum(counts[label] for label, counts in results.items()),
        "none_false_triggers": sum(n for label, n in results["none"].items()
                                   if label not in ("none", "uncertain")),
        "predictions_by_label": {label: dict(counts) for label, counts in results.items()},
        "recall_by_label": {label: counts[label] / counts.total() for label, counts in results.items()},
    }
    if baseline is not None:
        stats.update(previous_correct=previous_correct, regressions=regressions,
                     new_none_false_triggers=new_false_triggers)
    serialized = json.dumps(stats, ensure_ascii=False, indent=2) + "\n"
    report_path = args.run / "test.metrics.json"
    report_path.write_text(serialized, encoding="utf-8")
    print(serialized)
    print(f"Saved {report_path}")
