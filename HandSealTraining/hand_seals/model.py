import torch
from torch import nn
from torchvision import transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .config import CHECKPOINT_VERSION, IMAGE_SIZE


def image_transform(training=False):
    steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True)]
    if training:
        steps.extend([
            transforms.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.94, 1.06),
                                    interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ])
    return transforms.Compose([*steps, transforms.ToTensor()])


class GestureModel(nn.Module):
    def __init__(self, pretrained=False, *, labels):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        self.network = mobilenet_v3_small(weights=weights)
        self.network.classifier[-1] = nn.Linear(self.network.classifier[-1].in_features, len(labels))
        self.labels = tuple(labels)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1))

    def forward(self, images):
        return self.network((images - self.mean) / self.std)


def load_model(path, *, labels):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    stored_labels = checkpoint.get("labels")
    if checkpoint.get("version") != CHECKPOINT_VERSION or stored_labels != list(labels):
        raise ValueError("Checkpoint format or label order differs. Train a new model.")
    model = GestureModel(labels=labels)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()


@torch.inference_mode()
def classify(model, image_tensor, threshold):
    logits = model(image_tensor.unsqueeze(0))[0]
    score, index = logits.softmax(dim=0).max(dim=0)
    confidence = score.item()
    label = model.labels[index.item()] if confidence >= threshold else "uncertain"
    return label, confidence, logits.tolist()


def predict_image(image_path, checkpoint, threshold, *, cropper=None, labels):
    import json
    from PIL import Image, ImageOps

    torch.set_num_threads(min(torch.get_num_threads(), 4))
    model = load_model(checkpoint, labels=labels)
    with Image.open(image_path) as photo:
        image = ImageOps.exif_transpose(photo).convert("RGB")
    if cropper is not None:
        image = cropper(image)
    tensor = image_transform()(image)
    label, confidence, logits = classify(model, tensor, threshold)
    print(json.dumps({"label": label, "confidence": confidence, "logits": logits}))

