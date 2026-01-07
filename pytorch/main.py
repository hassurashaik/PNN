
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import time
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from models import Cnn14
from utils.dataset import UrbanSoundDataset
from utils import config



def train(args):
    device = torch.device("cuda" if args.cuda and torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Dataset
    dataset = UrbanSoundDataset(config.dataset_dir)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True
    )

    # Model
    model = Cnn14(
        sample_rate=config.sample_rate,
        window_size=1024,
        hop_size=320,
        mel_bins=64,
        fmin=50,
        fmax=14000,
        classes_num=config.classes_num
    )

    model.to(device)

    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))

    # Loss & optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training loop
    model.train()
    iteration = 0

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        start_time = time.time()

        for waveforms, targets in loader:
            waveforms = waveforms.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            outputs = model(waveforms, None)
            logits = outputs["clipwise_output"]

            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            iteration += 1

        epoch_time = time.time() - start_time
        print(
            f"Epoch [{epoch+1}/{args.epochs}] "
            f"Loss: {epoch_loss / len(loader):.4f} "
            f"Time: {epoch_time:.2f}s"
        )

        # Save checkpoint
        if (epoch + 1) % args.save_every == 0:
            os.makedirs(args.checkpoint_dir, exist_ok=True)
            ckpt_path = os.path.join(
                args.checkpoint_dir, f"cnn14_epoch_{epoch+1}.pth"
            )
            torch.save(model.state_dict(), ckpt_path)
            print("Saved checkpoint:", ckpt_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--cuda", action="store_true")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--save_every", type=int, default=5)

    args = parser.parse_args()
    train(args)
