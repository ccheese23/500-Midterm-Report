"""Model definitions and checkpoint loading for the EXSU 500 pneumonia project."""
import torch
import torch.nn as nn
from torchvision import models


class SmallCNN(nn.Module):
    """Four convolutional blocks (32-64-128-256 filters), global average pooling, dropout, linear head."""

    def __init__(self, n_classes=2, dropout=0.3):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(1, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, n_classes))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name, pretrained=True, n_classes=2):
    """name: 'CNN from scratch', 'ResNet-18' or 'DenseNet-121'. Output: 2 logits (normal, pneumonia)."""
    if name == "CNN from scratch":
        return SmallCNN(n_classes)
    if name == "ResNet-18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, n_classes)
        return m
    if name == "DenseNet-121":
        m = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, n_classes)
        return m
    raise ValueError(f"Unknown model: {name}")


def load_trained_model(name, checkpoint_path, device="cpu"):
    """Rebuild the architecture and load a saved checkpoint, ready for inference (eval mode)."""
    model = build_model(name, pretrained=False)
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    return model.to(device).eval()


@torch.no_grad()
def predict_scores(model, loader, device="cpu"):
    """Return the predicted probability of pneumonia (class 1) for every image, in loader order."""
    model.eval()
    out = []
    for x, _ in loader:
        out.append(torch.softmax(model(x.to(device)), dim=1)[:, 1].float().cpu())
    return torch.cat(out).numpy()
