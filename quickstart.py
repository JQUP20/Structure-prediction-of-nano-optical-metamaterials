"""
Quick start script to generate data, train a model, and make predictions.
This script provides a minimal example to get started quickly.
"""

import os
import sys
import torch

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.data.data_generator import MetamaterialDataGenerator
from src.models.metamaterial_net import MetamaterialNet, MetamaterialLoss
from src.data.dataset import get_dataloaders
from src.utils.trainer import Trainer


def main():
    print("=" * 70)
    print("Nano-Optical Metamaterial Property Prediction - Quick Start")
    print("=" * 70)

    # Configuration
    data_dir = 'data/processed'
    checkpoint_dir = 'models/checkpoints'
    log_dir = 'logs'

    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Step 1: Generate Data
    print("\nStep 1: Generating synthetic data...")
    generator = MetamaterialDataGenerator(image_size=64, seed=42)

    train_path = os.path.join(data_dir, 'quickstart_train.npz')
    val_path = os.path.join(data_dir, 'quickstart_val.npz')
    test_path = os.path.join(data_dir, 'quickstart_test.npz')

    if not os.path.exists(train_path):
        generator.generate_dataset(n_samples=1000, save_path=train_path)
    else:
        print(f"Training data already exists at {train_path}")

    if not os.path.exists(val_path):
        generator.generate_dataset(n_samples=200, save_path=val_path)
    else:
        print(f"Validation data already exists at {val_path}")

    if not os.path.exists(test_path):
        generator.generate_dataset(n_samples=200, save_path=test_path)
    else:
        print(f"Test data already exists at {test_path}")

    # Step 2: Create Model and Data Loaders
    print("\nStep 2: Setting up model and data loaders...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    dataloaders = get_dataloaders(
        train_path=train_path,
        val_path=val_path,
        test_path=test_path,
        batch_size=32,
        num_workers=0
    )

    model = MetamaterialNet(
        image_size=64,
        composition_dim=10,
        hidden_dim=256,
        dropout=0.3
    ).to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Step 3: Train
    print("\nStep 3: Training model...")
    criterion = MetamaterialLoss(alpha=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=checkpoint_dir,
        log_dir=log_dir
    )

    # Train for 20 epochs (quick demo)
    trainer.train(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=20
    )

    print("\n" + "=" * 70)
    print("Quick start completed!")
    print("=" * 70)
    print(f"\nBest model saved to: {os.path.join(checkpoint_dir, 'best_model.pth')}")
    print(f"TensorBoard logs saved to: {log_dir}")
    print("\nNext steps:")
    print("1. View training logs: tensorboard --logdir logs")
    print("2. Evaluate model: python predict.py --model_path models/checkpoints/best_model.pth --data_path data/processed/quickstart_test.npz --visualize")
    print("3. Explore the demo notebook: jupyter notebook notebooks/demo.ipynb")


if __name__ == "__main__":
    main()
