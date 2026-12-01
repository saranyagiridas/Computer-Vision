"""
Simple fully connected GAN trained on the MNIST handwritten digit dataset.

Run:
    python gan_mnist.py --epochs 30

Generated samples are saved in the generated_digits folder.
The MNIST dataset is downloaded automatically the first time (internet required).
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image


LATENT_SIZE = 100


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(LATENT_SIZE, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 512),
            nn.BatchNorm1d(512),
            nn.LeakyReLU(0.2),
            nn.Linear(512, 1024),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(0.2),
            nn.Linear(1024, 28 * 28),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.network(z).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LeakyReLU(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid(),
        )

    def forward(self, image):
        return self.network(image)


def main():
    parser = argparse.ArgumentParser(description="Train a GAN on MNIST")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--output", default="generated_digits")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    dataset = datasets.MNIST(
        root="data", train=True, download=True, transform=transform
    )
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=0
    )

    generator = Generator().to(device)
    discriminator = Discriminator().to(device)
    loss_fn = nn.BCELoss()

    optimizer_g = torch.optim.Adam(generator.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=args.lr, betas=(0.5, 0.999))

    fixed_noise = torch.randn(64, LATENT_SIZE, device=device)

    print("Training GAN on MNIST using:", device)
    for epoch in range(args.epochs):
        for real_images, _ in loader:
            real_images = real_images.to(device)
            batch_size = real_images.size(0)

            # Train discriminator with real and generated images.
            real_targets = torch.ones(batch_size, 1, device=device)
            fake_targets = torch.zeros(batch_size, 1, device=device)

            optimizer_d.zero_grad()
            real_loss = loss_fn(discriminator(real_images), real_targets)

            noise = torch.randn(batch_size, LATENT_SIZE, device=device)
            fake_images = generator(noise)
            fake_loss = loss_fn(discriminator(fake_images.detach()), fake_targets)

            d_loss = real_loss + fake_loss
            d_loss.backward()
            optimizer_d.step()

            # Train generator to make generated images look real.
            optimizer_g.zero_grad()
            noise = torch.randn(batch_size, LATENT_SIZE, device=device)
            generated = generator(noise)
            g_loss = loss_fn(discriminator(generated), real_targets)
            g_loss.backward()
            optimizer_g.step()

        with torch.no_grad():
            samples = generator(fixed_noise).cpu()
            save_image(
                samples,
                output_dir / f"epoch_{epoch + 1:03d}.png",
                nrow=8,
                normalize=True,
                value_range=(-1, 1),
            )

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] "
            f"Discriminator Loss: {d_loss.item():.4f} | "
            f"Generator Loss: {g_loss.item():.4f}"
        )

    torch.save(generator.state_dict(), output_dir / "generator.pth")
    print("Training complete. Generated images saved in:", output_dir.resolve())


if __name__ == "__main__":
    main()
