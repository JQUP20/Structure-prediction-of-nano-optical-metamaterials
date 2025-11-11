"""
Deep learning model for predicting optical properties of nano-optical metamaterials.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MetamaterialNet(nn.Module):
    """
    Neural network for predicting optical properties of metamaterials.

    Architecture:
    - CNN branch for processing geometric patterns
    - MLP branch for processing material composition
    - Fusion module combining both branches
    - Multi-task output for transmittance, absorptance, and reflectance
    """

    def __init__(self,
                 image_size: int = 64,
                 composition_dim: int = 10,
                 hidden_dim: int = 256,
                 dropout: float = 0.3):
        """
        Args:
            image_size: Size of input geometric pattern
            composition_dim: Dimension of composition vector (number of materials + additional features)
            hidden_dim: Hidden dimension size
            dropout: Dropout probability
        """
        super(MetamaterialNet, self).__init__()

        # CNN branch for geometric pattern
        self.conv_branch = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64 -> 32
            nn.Dropout2d(dropout * 0.5),

            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32 -> 16
            nn.Dropout2d(dropout * 0.5),

            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 16 -> 8
            nn.Dropout2d(dropout * 0.5),

            # Block 4
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),  # -> 4x4
        )

        # Calculate CNN output size
        self.cnn_output_size = 256 * 4 * 4

        # MLP branch for material composition
        self.composition_branch = nn.Sequential(
            nn.Linear(composition_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Fusion module
        fusion_input_dim = self.cnn_output_size + 256
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim * 2),
            nn.BatchNorm1d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        # Output heads for each optical property
        self.transmittance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()  # Ensure output in [0, 1]
        )

        self.absorptance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        self.reflectance_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

    def forward(self, pattern, composition):
        """
        Forward pass.

        Args:
            pattern: Geometric pattern tensor [batch_size, 1, H, W]
            composition: Material composition tensor [batch_size, composition_dim]

        Returns:
            Dictionary with predictions for transmittance, absorptance, reflectance
        """
        # Process geometric pattern through CNN
        conv_features = self.conv_branch(pattern)
        conv_features = conv_features.view(conv_features.size(0), -1)

        # Process material composition through MLP
        comp_features = self.composition_branch(composition)

        # Fuse features
        fused_features = torch.cat([conv_features, comp_features], dim=1)
        fused_features = self.fusion(fused_features)

        # Predict optical properties
        transmittance = self.transmittance_head(fused_features)
        absorptance = self.absorptance_head(fused_features)
        reflectance = self.reflectance_head(fused_features)

        return {
            'transmittance': transmittance.squeeze(-1),
            'absorptance': absorptance.squeeze(-1),
            'reflectance': reflectance.squeeze(-1)
        }


class MetamaterialLoss(nn.Module):
    """
    Custom loss function for metamaterial optical property prediction.
    Combines MSE loss for each property with a physical constraint loss.
    """

    def __init__(self, alpha: float = 0.1):
        """
        Args:
            alpha: Weight for the physical constraint loss (T + A + R ≈ 1)
        """
        super(MetamaterialLoss, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()

    def forward(self, predictions, targets):
        """
        Compute loss.

        Args:
            predictions: Dictionary with 'transmittance', 'absorptance', 'reflectance'
            targets: Dictionary with 'transmittance', 'absorptance', 'reflectance'

        Returns:
            Total loss
        """
        # MSE loss for each property
        loss_t = self.mse(predictions['transmittance'], targets['transmittance'])
        loss_a = self.mse(predictions['absorptance'], targets['absorptance'])
        loss_r = self.mse(predictions['reflectance'], targets['reflectance'])

        mse_loss = loss_t + loss_a + loss_r

        # Physical constraint: T + A + R should equal 1
        pred_sum = (predictions['transmittance'] +
                    predictions['absorptance'] +
                    predictions['reflectance'])
        target_sum = (targets['transmittance'] +
                      targets['absorptance'] +
                      targets['reflectance'])

        constraint_loss = self.mse(pred_sum, target_sum)

        # Total loss
        total_loss = mse_loss + self.alpha * constraint_loss

        return total_loss, {
            'mse_loss': mse_loss.item(),
            'constraint_loss': constraint_loss.item(),
            'total_loss': total_loss.item()
        }


if __name__ == "__main__":
    # Test the model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create model
    model = MetamaterialNet(image_size=64, composition_dim=10).to(device)

    # Print model architecture
    print("\nModel Architecture:")
    print(model)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    # Test forward pass
    batch_size = 4
    pattern = torch.randn(batch_size, 1, 64, 64).to(device)
    composition = torch.randn(batch_size, 10).to(device)

    print("\nTesting forward pass...")
    predictions = model(pattern, composition)

    print(f"Transmittance shape: {predictions['transmittance'].shape}")
    print(f"Absorptance shape: {predictions['absorptance'].shape}")
    print(f"Reflectance shape: {predictions['reflectance'].shape}")

    # Test loss function
    targets = {
        'transmittance': torch.rand(batch_size).to(device),
        'absorptance': torch.rand(batch_size).to(device),
        'reflectance': torch.rand(batch_size).to(device)
    }

    loss_fn = MetamaterialLoss()
    loss, loss_dict = loss_fn(predictions, targets)
    print(f"\nLoss test:")
    print(f"Total loss: {loss.item():.4f}")
    print(f"Loss components: {loss_dict}")
