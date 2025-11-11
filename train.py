"""
Main training script for the metamaterial optical property prediction model.
"""

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import argparse
import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.metamaterial_net import MetamaterialNet, MetamaterialLoss
from data.dataset import get_dataloaders
from utils.trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(description='Train metamaterial optical property prediction model')

    # Data parameters
    parser.add_argument('--train_data', type=str, default='data/processed/train_data.npz',
                        help='Path to training data')
    parser.add_argument('--val_data', type=str, default='data/processed/val_data.npz',
                        help='Path to validation data')
    parser.add_argument('--test_data', type=str, default='data/processed/test_data.npz',
                        help='Path to test data')

    # Model parameters
    parser.add_argument('--image_size', type=int, default=64,
                        help='Size of input geometric pattern')
    parser.add_argument('--composition_dim', type=int, default=10,
                        help='Dimension of composition vector')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden dimension size')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout probability')

    # Training parameters
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--num_epochs', type=int, default=100,
                        help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                        help='Weight decay')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')

    # Loss parameters
    parser.add_argument('--constraint_weight', type=float, default=0.1,
                        help='Weight for physical constraint loss')

    # Other parameters
    parser.add_argument('--checkpoint_dir', type=str, default='models/checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--log_dir', type=str, default='logs',
                        help='Directory for tensorboard logs')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parse_args()

    # Set seed
    set_seed(args.seed)

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create dataloaders
    print("\nLoading data...")
    dataloaders = get_dataloaders(
        train_path=args.train_data,
        val_path=args.val_data,
        test_path=args.test_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Create model
    print("\nCreating model...")
    model = MetamaterialNet(
        image_size=args.image_size,
        composition_dim=args.composition_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Create loss function
    criterion = MetamaterialLoss(alpha=args.constraint_weight)

    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay
    )

    # Create learning rate scheduler
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=10,
        verbose=True
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        checkpoint_dir=args.checkpoint_dir,
        log_dir=args.log_dir
    )

    # Resume from checkpoint if specified
    start_epoch = 0
    if args.resume:
        start_epoch = trainer.load_checkpoint(args.resume)
        print(f"Resumed from epoch {start_epoch}")

    # Train
    print("\n" + "=" * 50)
    print("Starting training...")
    print("=" * 50)
    trainer.train(
        train_loader=dataloaders['train'],
        val_loader=dataloaders['val'],
        num_epochs=args.num_epochs
    )

    print("\nTraining completed successfully!")
    print(f"Best validation loss: {trainer.best_val_loss:.4f}")
    print(f"Best model saved to: {os.path.join(args.checkpoint_dir, 'best_model.pth')}")


if __name__ == "__main__":
    main()
