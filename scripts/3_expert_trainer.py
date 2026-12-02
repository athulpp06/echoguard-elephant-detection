import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MODEL_PATH, PROCESSED_DIR
from src.model import MultiTaskResNet

# --- 1. SETUP ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = PROCESSED_DIR


def train_fix():
    if not DATA_DIR.exists():
        print(f"❌ Processed spectrograms folder not found: {DATA_DIR}")
        print("   Run scripts/2_audio_to_images.py first.")
        return

    transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),  # Higher resolution to see harmonics
            transforms.RandomHorizontalFlip(),  # Data augmentation to make it robust
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    dataset = datasets.ImageFolder(str(DATA_DIR), transform=transform)

    # --- CRITICAL: SENSITIVITY WEIGHTS ---
    # We tell the model: "Missing an Aggressive rumble is 3x worse than missing noise."
    # [Noise Weight, Calm Weight, Aggressive Weight]
    class_weights = torch.tensor([1.0, 1.5, 4.0]).to(device)

    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    model = MultiTaskResNet(3, pretrained=True).to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)  # Slower learning for precision
    criterion_b = nn.CrossEntropyLoss(weight=class_weights)  # Weighted Loss
    criterion_c = nn.MSELoss()

    print("🔥 Starting Emergency Sensitivity Retraining...")

    # Mapping folders to our weighted classes
    behavior_map = {}
    for c in dataset.classes:
        if "noise" in c:
            behavior_map[c] = 0
        elif "calm" in c or "herd" in c:
            behavior_map[c] = 1
        elif "aggressive" in c:
            behavior_map[c] = 2

    for epoch in range(15):  # More epochs to lock in the aggression detection
        model.train()
        for images, labels in loader:
            batch_folders = [dataset.classes[l] for l in labels]
            b_t = torch.tensor([behavior_map[f] for f in batch_folders]).to(device)
            c_t = (
                torch.tensor([float(f.split("_")[1]) for f in batch_folders])
                .unsqueeze(1)
                .to(device)
            )

            optimizer.zero_grad()
            out_b, out_c = model(images.to(device))
            loss = criterion_b(out_b, b_t) + (2.0 * criterion_c(out_c, c_t))
            loss.backward()
            optimizer.step()
        print(f"Epoch {epoch + 1} complete. Signal Sensitivity improving...")

    os.makedirs(MODEL_PATH.parent, exist_ok=True)
    torch.save(model.state_dict(), str(MODEL_PATH))
    print("✨ Sensitivity Retraining Complete. Run the Dashboard now!")


if __name__ == "__main__":
    train_fix()
