"""
Parallel PyTorch implementation of the project's Java/DJL CNN.
Run from project root: python cnn_pytorch.py
Install: py -m pip install torch torchvision
Expected data folders:
data/processed/NEU-DET/classification/{train,val,test}/<class_name>/
"""
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

IMAGE_SIZE, BATCH_SIZE, EPOCHS = 64, 8, 10
LEARNING_RATE = 0.001
ROOT = Path(__file__).resolve().parent
DATA_ROOT = ROOT / "data" / "processed" / "NEU-DET" / "classification"
SAVE_DIR = ROOT / "models_python"
SAVE_DIR.mkdir(exist_ok=True)

class DefectCNN(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        # 64x64 -> 62x62 -> 31x31 -> 29x29 -> 14x14
        # -> 12x12 -> 6x6; 64 * 6 * 6 = 2304
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

def load_data():
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
    ])
    folders = {split: DATA_ROOT / split for split in ("train", "val", "test")}
    for path in folders.values():
        if not path.exists():
            raise FileNotFoundError(f"Missing dataset folder: {path}")
    datasets_by_split = {
        split: datasets.ImageFolder(path, transform=transform)
        for split, path in folders.items()
    }
    mappings = [ds.class_to_idx for ds in datasets_by_split.values()]
    if not (mappings[0] == mappings[1] == mappings[2]):
        raise ValueError("Class-folder mappings differ between splits.")
    print("Class mapping:", mappings[0])
    for split, ds in datasets_by_split.items():
        print(f"{split}: {len(ds)} images")
    loaders = {
        "train": DataLoader(datasets_by_split["train"], batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=0),
        "val": DataLoader(datasets_by_split["val"], batch_size=BATCH_SIZE,
                          shuffle=False, num_workers=0),
        "test": DataLoader(datasets_by_split["test"], batch_size=BATCH_SIZE,
                           shuffle=False, num_workers=0),
    }
    return loaders, datasets_by_split["train"].classes

def evaluate_or_train_epoch(model, loader, loss_fn, optimizer, device, training):
    model.train() if training else model.eval()
    total_loss = correct = total = 0
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad()
            outputs = model(images)
            loss = loss_fn(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, 100.0 * correct / total

def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device("cpu")
    loaders, class_names = load_data()
    model = DefectCNN(num_classes=len(class_names)).to(device)
    print("\nCNN architecture:\n", model)
    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE,
                                 betas=(0.9, 0.999))
    best_val = -1.0
    checkpoint_path = SAVE_DIR / "neu_defect_cnn_pytorch.pth"

    for epoch in range(EPOCHS):
        tr_loss, tr_acc = evaluate_or_train_epoch(
            model, loaders["train"], loss_fn, optimizer, device, True)
        va_loss, va_acc = evaluate_or_train_epoch(
            model, loaders["val"], loss_fn, optimizer, device, False)
        print(f"Epoch {epoch+1:02d}/{EPOCHS} | "
              f"train loss {tr_loss:.4f}, acc {tr_acc:.2f}% | "
              f"val loss {va_loss:.4f}, acc {va_acc:.2f}%")
        if va_acc > best_val:
            best_val = va_acc
            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "image_size": IMAGE_SIZE,
            }, checkpoint_path)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    te_loss, te_acc = evaluate_or_train_epoch(
        model, loaders["test"], loss_fn, optimizer, device, False)
    print(f"\nPython CNN test loss: {te_loss:.4f}")
    print(f"Python CNN test accuracy: {te_acc:.2f}%")
    print("Saved checkpoint:", checkpoint_path)
    print("These are new Python results, not the Java model's reported metrics.")

if __name__ == "__main__":
    main()
