"""
Prediction and evaluation script for the metamaterial optical property prediction model.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import argparse
import os
import sys
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from models.metamaterial_net import MetamaterialNet
from data.dataset import MetamaterialDataset
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description='Predict and evaluate metamaterial optical properties')

    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model checkpoint')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to data for prediction')
    parser.add_argument('--output_dir', type=str, default='results',
                        help='Directory to save results')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization plots')

    # Model parameters (should match training)
    parser.add_argument('--image_size', type=int, default=64,
                        help='Size of input geometric pattern')
    parser.add_argument('--composition_dim', type=int, default=10,
                        help='Dimension of composition vector')
    parser.add_argument('--hidden_dim', type=int, default=256,
                        help='Hidden dimension size')
    parser.add_argument('--dropout', type=float, default=0.3,
                        help='Dropout probability')

    return parser.parse_args()


def predict(model, dataloader, device):
    """
    Make predictions on a dataset.
    """
    model.eval()

    all_predictions = {'transmittance': [], 'absorptance': [], 'reflectance': []}
    all_targets = {'transmittance': [], 'absorptance': [], 'reflectance': []}
    all_patterns = []
    all_compositions = []

    with torch.no_grad():
        for patterns, compositions, targets in dataloader:
            patterns = patterns.to(device)
            compositions = compositions.to(device)

            # Predict
            predictions = model(patterns, compositions)

            # Store results
            for key in all_predictions.keys():
                all_predictions[key].append(predictions[key].cpu().numpy())
                all_targets[key].append(targets[key].numpy())

            all_patterns.append(patterns.cpu().numpy())
            all_compositions.append(compositions.cpu().numpy())

    # Concatenate results
    for key in all_predictions.keys():
        all_predictions[key] = np.concatenate(all_predictions[key])
        all_targets[key] = np.concatenate(all_targets[key])

    all_patterns = np.concatenate(all_patterns)
    all_compositions = np.concatenate(all_compositions)

    return all_predictions, all_targets, all_patterns, all_compositions


def evaluate_metrics(predictions, targets):
    """
    Calculate evaluation metrics.
    """
    metrics = {}

    for key in predictions.keys():
        pred = predictions[key]
        true = targets[key]

        metrics[key] = {
            'mae': mean_absolute_error(true, pred),
            'rmse': np.sqrt(mean_squared_error(true, pred)),
            'r2': r2_score(true, pred),
            'correlation': np.corrcoef(pred, true)[0, 1]
        }

    return metrics


def visualize_results(predictions, targets, patterns, output_dir):
    """
    Create visualization plots.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Set style
    sns.set_style("whitegrid")

    # 1. Prediction vs True scatter plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    properties = ['transmittance', 'absorptance', 'reflectance']
    titles = ['Transmittance', 'Absorptance', 'Reflectance']

    for i, (prop, title) in enumerate(zip(properties, titles)):
        ax = axes[i]
        pred = predictions[prop]
        true = targets[prop]

        ax.scatter(true, pred, alpha=0.5, s=20)
        ax.plot([0, 1], [0, 1], 'r--', lw=2)
        ax.set_xlabel(f'True {title}', fontsize=12)
        ax.set_ylabel(f'Predicted {title}', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add metrics text
        mae = mean_absolute_error(true, pred)
        r2 = r2_score(true, pred)
        ax.text(0.05, 0.95, f'MAE: {mae:.4f}\nR²: {r2:.4f}',
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'prediction_scatter.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Error distribution
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    for i, (prop, title) in enumerate(zip(properties, titles)):
        ax = axes[i]
        errors = predictions[prop] - targets[prop]

        ax.hist(errors, bins=50, edgecolor='black', alpha=0.7)
        ax.axvline(x=0, color='r', linestyle='--', lw=2)
        ax.set_xlabel(f'Prediction Error', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'{title} Error Distribution', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

        # Add statistics
        mean_error = np.mean(errors)
        std_error = np.std(errors)
        ax.text(0.05, 0.95, f'Mean: {mean_error:.4f}\nStd: {std_error:.4f}',
                transform=ax.transAxes, fontsize=10,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'error_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 3. Example predictions (first 9 samples)
    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    for i in range(min(9, len(patterns))):
        ax = axes[i // 3, i % 3]
        pattern = patterns[i, 0, :, :]  # Remove channel dimension

        ax.imshow(pattern, cmap='viridis')
        ax.axis('off')

        # Add prediction and true values as text
        text = f"True: T={targets['transmittance'][i]:.3f}, A={targets['absorptance'][i]:.3f}, R={targets['reflectance'][i]:.3f}\n"
        text += f"Pred: T={predictions['transmittance'][i]:.3f}, A={predictions['absorptance'][i]:.3f}, R={predictions['reflectance'][i]:.3f}"

        ax.set_title(text, fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'example_predictions.png'), dpi=300, bbox_inches='tight')
    plt.close()

    # 4. Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))

    # Combine all predictions and targets
    data = np.column_stack([
        targets['transmittance'], predictions['transmittance'],
        targets['absorptance'], predictions['absorptance'],
        targets['reflectance'], predictions['reflectance']
    ])

    labels = ['True T', 'Pred T', 'True A', 'Pred A', 'True R', 'Pred R']

    corr_matrix = np.corrcoef(data.T)

    sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm',
                xticklabels=labels, yticklabels=labels,
                vmin=-1, vmax=1, center=0, square=True, ax=ax)
    ax.set_title('Correlation Matrix', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'correlation_heatmap.png'), dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Visualizations saved to {output_dir}")


def main():
    args = parse_args()

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print(f"\nLoading data from {args.data_path}")
    dataset = MetamaterialDataset(args.data_path)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)

    # Create model
    print("\nCreating model...")
    model = MetamaterialNet(
        image_size=args.image_size,
        composition_dim=args.composition_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)

    # Load checkpoint
    print(f"Loading model from {args.model_path}")
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Model loaded successfully (trained for {checkpoint['epoch'] + 1} epochs)")

    # Make predictions
    print("\nMaking predictions...")
    predictions, targets, patterns, compositions = predict(model, dataloader, device)

    # Evaluate metrics
    print("\nEvaluating metrics...")
    metrics = evaluate_metrics(predictions, targets)

    # Print metrics
    print("\n" + "=" * 60)
    print("EVALUATION METRICS")
    print("=" * 60)
    for prop in ['transmittance', 'absorptance', 'reflectance']:
        print(f"\n{prop.upper()}:")
        print(f"  MAE:         {metrics[prop]['mae']:.6f}")
        print(f"  RMSE:        {metrics[prop]['rmse']:.6f}")
        print(f"  R²:          {metrics[prop]['r2']:.6f}")
        print(f"  Correlation: {metrics[prop]['correlation']:.6f}")

    # Save metrics to file
    os.makedirs(args.output_dir, exist_ok=True)
    metrics_file = os.path.join(args.output_dir, 'metrics.txt')
    with open(metrics_file, 'w') as f:
        f.write("EVALUATION METRICS\n")
        f.write("=" * 60 + "\n")
        for prop in ['transmittance', 'absorptance', 'reflectance']:
            f.write(f"\n{prop.upper()}:\n")
            f.write(f"  MAE:         {metrics[prop]['mae']:.6f}\n")
            f.write(f"  RMSE:        {metrics[prop]['rmse']:.6f}\n")
            f.write(f"  R²:          {metrics[prop]['r2']:.6f}\n")
            f.write(f"  Correlation: {metrics[prop]['correlation']:.6f}\n")

    print(f"\nMetrics saved to {metrics_file}")

    # Visualize results
    if args.visualize:
        print("\nGenerating visualizations...")
        visualize_results(predictions, targets, patterns, args.output_dir)

    print("\nPrediction completed successfully!")


if __name__ == "__main__":
    main()
