import json
from pathlib import Path, PureWindowsPath
import re

ROOT = Path(__file__).resolve().parents[1]
LABELS_PATH = ROOT / "labels.json"
TRAIN_DATA = ROOT / "data" / "hand-seals"
HOLDOUT_DATA = ROOT / "data" / "holdout"
DEFAULT_RUN = ROOT / "models" / "v1"
IMAGE_SIZE = 224
CHECKPOINT_VERSION = 1
THRESHOLD = 0.65
CAPTURE_SAMPLES = 24
CAPTURE_INTERVAL = 0.25
CAPTURE_COUNTDOWN = 3.0


def load_labels(path, *, allow_none_only=False):
    names = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(names, dict) or next(iter(names), None) != "none":
        raise ValueError("labels.json 的第一项须为 none。")
    for label, display in names.items():
        if (not re.fullmatch(r"[a-z][a-z0-9_]*", label) or label == "uncertain"
                or PureWindowsPath(label).is_reserved()):
            raise ValueError(f"标签 ID 无效：{label!r}。请用小写英文、数字或下划线。")
        if not isinstance(display, str) or not display.strip():
            raise ValueError(f"标签 {label!r} 需要显示名。")
    if len(names) < 2 and not allow_none_only:
        raise ValueError("请先在 labels.json 中添加至少一个正式手型。")
    return names
