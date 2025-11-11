"""
Dataset class for loading metamaterial data.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class MetamaterialDataset(Dataset):
    """
    PyTorch Dataset for metamaterial data.
    """

    def __init__(self, data_path: str, transform=None):
        """
        Args:
            data_path: Path to .npz file containing the dataset
            transform: Optional transform to apply to patterns
        """
        # Load data
        data = np.load(data_path)
        self.patterns = data['patterns']
        self.compositions = data['compositions']
        self.transmittance = data['transmittance']
        self.absorptance = data['absorptance']
        self.reflectance = data['reflectance']
        self.transform = transform

        print(f"Loaded dataset from {data_path}")
        print(f"Number of samples: {len(self.patterns)}")

    def __len__(self):
        return len(self.patterns)

    def __getitem__(self, idx):
        # Get pattern and add channel dimension
        pattern = self.patterns[idx]
        pattern = pattern[np.newaxis, :, :]  # Add channel dimension

        # Get composition
        composition = self.compositions[idx]

        # Get targets
        targets = {
            'transmittance': self.transmittance[idx],
            'absorptance': self.absorptance[idx],
            'reflectance': self.reflectance[idx]
        }

        # Convert to tensors
        pattern = torch.FloatTensor(pattern)
        composition = torch.FloatTensor(composition)
        targets = {k: torch.FloatTensor([v]).squeeze() for k, v in targets.items()}

        if self.transform:
            pattern = self.transform(pattern)

        return pattern, composition, targets


def get_dataloaders(train_path: str,
                    val_path: str,
                    test_path: str = None,
                    batch_size: int = 32,
                    num_workers: int = 4):
    """
    Create dataloaders for training, validation, and optionally test sets.

    Args:
        train_path: Path to training data
        val_path: Path to validation data
        test_path: Path to test data (optional)
        batch_size: Batch size
        num_workers: Number of workers for data loading

    Returns:
        Dictionary with dataloaders
    """
    # Create datasets
    train_dataset = MetamaterialDataset(train_path)
    val_dataset = MetamaterialDataset(val_path)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    dataloaders = {
        'train': train_loader,
        'val': val_loader
    }

    if test_path:
        test_dataset = MetamaterialDataset(test_path)
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        dataloaders['test'] = test_loader

    return dataloaders


if __name__ == "__main__":
    # Test dataset loading
    train_dataset = MetamaterialDataset('../../data/processed/train_data.npz')

    print(f"\nDataset size: {len(train_dataset)}")

    # Get a sample
    pattern, composition, targets = train_dataset[0]
    print(f"\nSample shapes:")
    print(f"Pattern: {pattern.shape}")
    print(f"Composition: {composition.shape}")
    print(f"Targets: {[(k, v.shape) for k, v in targets.items()]}")

    # Test dataloader
    train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
    batch_pattern, batch_composition, batch_targets = next(iter(train_loader))

    print(f"\nBatch shapes:")
    print(f"Pattern: {batch_pattern.shape}")
    print(f"Composition: {batch_composition.shape}")
    print(f"Transmittance: {batch_targets['transmittance'].shape}")
