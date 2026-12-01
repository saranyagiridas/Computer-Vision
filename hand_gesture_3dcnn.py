"""
Hand Gesture Recognition using a 3D CNN.

Dataset layout:
dataset/
    train/
        thumbs_up/
            clip1.mp4
            clip2.mp4
        palm/
            clip1.mp4
    test/
        thumbs_up/
            clip3.mp4
        palm/
            clip2.mp4

Train:
    python hand_gesture_3dcnn.py --mode train --data dataset --epochs 10

Predict:
    python hand_gesture_3dcnn.py --mode predict --data dataset

Predict one video:
    python hand_gesture_3dcnn.py --mode predict --video path/to/video.mp4
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


FRAMES = 16
IMAGE_SIZE = 64
BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "hand_gesture_3dcnn.pth"


def read_video(path, frames=FRAMES, size=IMAGE_SIZE):
    cap = cv2.VideoCapture(str(path))
    all_frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (size, size))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        all_frames.append(frame)
    cap.release()

    if not all_frames:
        raise ValueError(f"Could not read video: {path}")

    # Select evenly spaced frames so every clip has the same temporal length.
    indices = np.linspace(0, len(all_frames) - 1, frames).astype(int)
    clip = np.stack([all_frames[i] for i in indices])
    clip = clip.astype(np.float32) / 255.0
    # (T, H, W, C) -> (C, T, H, W), required by Conv3D.
    return torch.from_numpy(clip).permute(3, 0, 1, 2)


class GestureDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.classes = sorted(p.name for p in self.root.iterdir() if p.is_dir())
        if not self.classes:
            raise ValueError(f"No gesture folders found in {self.root}")
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        extensions = {".mp4", ".avi", ".mov", ".mkv"}
        self.samples = [
            (video, self.class_to_idx[class_name])
            for class_name in self.classes
            for video in (self.root / class_name).rglob("*")
            if video.suffix.lower() in extensions
        ]
        if not self.samples:
            raise ValueError(f"No video files found in {self.root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return read_video(path), label


class Gesture3DCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def train(args):
    train_data = GestureDataset(Path(args.data) / "train")
    train_loader = DataLoader(
        train_data, batch_size=args.batch_size, shuffle=True, num_workers=0
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Gesture3DCNN(len(train_data.classes)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    print("Gesture classes:", train_data.classes)
    print("Training on:", device)

    for epoch in range(args.epochs):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for clips, labels in train_loader:
            clips, labels = clips.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(clips)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        accuracy = 100.0 * correct / max(total, 1)
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"Loss: {total_loss / max(len(train_loader), 1):.4f} | "
            f"Accuracy: {accuracy:.2f}%"
        )

    model_path = Path(args.model)
    torch.save({"model": model.state_dict(), "classes": train_data.classes}, model_path)
    print(f"Model saved to {model_path}")


def predict(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.model, map_location=device, weights_only=False)
    classes = checkpoint["classes"]
    model = Gesture3DCNN(len(classes)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    if args.video:
        clip = read_video(args.video).unsqueeze(0).to(device)
        with torch.no_grad():
            probabilities = torch.softmax(model(clip), dim=1)[0]
            index = int(probabilities.argmax())
        print(f"Predicted gesture: {classes[index]}")
        print(f"Confidence: {probabilities[index].item() * 100:.2f}%")
        return

    test_data = GestureDataset(Path(args.data) / "test")
    if test_data.classes != classes:
        raise ValueError(
            "Test dataset classes do not match the classes saved in the model. "
            f"Model classes: {classes}; dataset classes: {test_data.classes}"
        )

    test_loader = DataLoader(
        test_data, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    criterion = nn.CrossEntropyLoss()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for clips, labels in test_loader:
            clips, labels = clips.to(device), labels.to(device)
            outputs = model(clips)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

    print(f"Test samples: {total}")
    print(f"Test loss: {total_loss / total:.4f}")
    print(f"Test accuracy: {100.0 * correct / total:.2f}% ({correct}/{total})")


def main():
    parser = argparse.ArgumentParser(description="Hand gesture recognition with a 3D CNN")
    parser.add_argument("--mode", choices=["train", "predict"], required=True)
    parser.add_argument(
        "--data",
        default=str(BASE_DIR / "dataset"),
        help="Dataset folder containing train/ and test/ splits",
    )
    parser.add_argument("--video", help="Optional video file for single-video prediction")
    parser.add_argument("--model", default=str(MODEL_FILE), help="Saved model path")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    if args.mode == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
