"""Small, shape-consistent MNIST GAN baseline. Run with --smoke for offline testing."""
import argparse
from pathlib import Path

import torch
from torch import nn
import models
from torchvision import datasets, transforms
from torchvision.utils import save_image


def train(steps, batch, smoke, output, conv):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    image_shape = (3, 64, 64) if conv else (1, 28, 28)
    noise_shape = image_shape if conv else (64,)
    torch.manual_seed(42)
    if smoke:
        real_images = torch.rand(batch, *image_shape) * 2 - 1
    else:
        dataset = datasets.MNIST("data", train=True, download=True,
            transform=transforms.Compose([transforms.Resize(image_shape[-1]), transforms.Grayscale(image_shape[0]), transforms.ToTensor(), transforms.Normalize((.5,), (.5,))]))
        loader = torch.utils.data.DataLoader(dataset, batch_size=batch, shuffle=True, drop_last=conv)
        batches = iter(loader)

    generator = nn.Sequential(nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, 784),
                              nn.Tanh(), nn.Unflatten(1, (1, 28, 28)))
    discriminator = nn.Sequential(nn.Flatten(), nn.Linear(784, 128),
                                  nn.LeakyReLU(.2), nn.Linear(128, 1))
    if conv:
        generator = models.Generator()
        discriminator = models.discriminator()
    g_opt = torch.optim.Adam(generator.parameters(), lr=.0002, betas=(.5, .999))
    d_opt = torch.optim.Adam(discriminator.parameters(), lr=.0002, betas=(.5, .999))
    loss = nn.BCEWithLogitsLoss()
    for step in range(steps):
        if not smoke:
            try:
                real_images, _ = next(batches)
            except StopIteration:
                batches = iter(loader)
                real_images, _ = next(batches)
        size = len(real_images)
        fake = generator(torch.randn(size, *noise_shape))
        assert fake.shape == real_images.shape
        real_logits = discriminator(real_images)
        ones = torch.ones_like(real_logits)
        d_opt.zero_grad()
        d = (loss(real_logits, ones) +
             loss(discriminator(fake.detach()), torch.zeros_like(ones))) / 2
        d.backward()
        d_opt.step()
        discriminator.requires_grad_(False).eval()
        g_opt.zero_grad()
        g = loss(discriminator(fake), ones)
        g.backward()
        g_opt.step()
        discriminator.requires_grad_(True).train()
        if not torch.isfinite(d + g):
            raise ArithmeticError("Non-finite training loss")
        if step % 100 == 0 or step == steps - 1:
            print(f"Step {step + 1}: discriminator={d.item():.4f} generator={g.item():.4f}")
    with torch.no_grad():
        samples = generator.eval()(torch.randn(16, *noise_shape))
        save_image(samples, output, nrow=4, normalize=True, value_range=(-1, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("samples.png"))
    parser.add_argument("--conv", action="store_true", help="Use the archived convolutional topology")
    args = parser.parse_args()
    if args.conv and not 2 <= args.batch <= 60000:
        parser.error("The convolutional model requires a batch of 2 to 60000")
    if min(args.steps, args.batch) < 1:
        parser.error("steps and batch must be positive")
    train(args.steps, args.batch, args.smoke, args.output, args.conv)
