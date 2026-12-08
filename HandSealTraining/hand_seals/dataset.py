import random



IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def split_dataset(root, seed, *, labels):
    """Assign entire recording sessions to one split, stratified by class."""
    rng = random.Random(seed)
    train, validation = [], []
    missing = []
    for index, label in enumerate(labels):
        folder = root / label
        sessions = []
        if folder.is_dir():
            for session in sorted(folder.iterdir()):
                if session.is_dir():
                    images = sorted(p for p in session.iterdir()
                                    if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
                    if images:
                        sessions.append(images)
        if len(sessions) < 2:
            missing.append(label)
            continue
        rng.shuffle(sessions)
        held_out = max(1, len(sessions) // 5)
        for output, subset in ((validation, sessions[:held_out]), (train, sessions[held_out:])):
            output.extend((image, index) for session in subset for image in session)
    if missing:
        raise ValueError("Need at least two nonempty sessions for: " + ", ".join(missing))
    return train, validation


class GestureImages:
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        from PIL import Image, ImageOps

        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                return self.transform(ImageOps.exif_transpose(image).convert("RGB")), label
        except OSError as error:
            raise ValueError(f"Could not decode {path}: {error}") from error

