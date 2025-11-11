# Nano-Optical Metamaterial Structure and Optical Property Prediction

A deep learning framework for predicting optical properties (transmittance, absorptance, reflectance) of nano-optical metamaterials based on their geometric structure and atomic composition.

## Overview

This project implements a CNN-based deep learning model that predicts the optical characteristics of nano-optical metamaterials. The model takes as input:
- **Geometric structure**: Periodic patterns represented as 2D images
- **Material composition**: Atomic components and their fractions
- **Physical parameters**: Thickness and wavelength

And outputs:
- **Transmittance**: Fraction of light that passes through
- **Absorptance**: Fraction of light absorbed
- **Reflectance**: Fraction of light reflected

## Features

- **Synthetic Data Generation**: Create realistic training data with various geometric patterns (circles, squares, crosses, hexagons)
- **Multi-modal Architecture**: CNN branch for geometric patterns + MLP branch for material composition
- **Multi-task Learning**: Simultaneous prediction of three optical properties
- **Physical Constraints**: Loss function enforces energy conservation (T + A + R = 1)
- **Comprehensive Evaluation**: Detailed metrics and visualizations

## Project Structure

```
Structure-prediction-of-nano-optical-metamaterials/
├── data/
│   ├── raw/                    # Raw data files
│   └── processed/              # Processed training data
│       ├── train_data.npz
│       ├── val_data.npz
│       └── test_data.npz
├── models/
│   └── checkpoints/            # Saved model checkpoints
├── logs/                       # TensorBoard logs
├── results/                    # Prediction results and visualizations
├── src/
│   ├── data/
│   │   ├── data_generator.py  # Synthetic data generation
│   │   └── dataset.py         # PyTorch dataset classes
│   ├── models/
│   │   └── metamaterial_net.py # Neural network architecture
│   └── utils/
│       └── trainer.py         # Training utilities
├── notebooks/
│   └── demo.ipynb             # Demonstration notebook
├── train.py                   # Training script
├── predict.py                 # Prediction and evaluation script
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

## Installation

### Prerequisites
- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd Structure-prediction-of-nano-optical-metamaterials
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Generate Synthetic Data

Generate training, validation, and test datasets:

```bash
cd src/data
python data_generator.py
```

This will create three `.npz` files in `data/processed/`:
- `train_data.npz` (5,000 samples)
- `val_data.npz` (1,000 samples)
- `test_data.npz` (1,000 samples)

### 2. Train the Model

Train the model with default parameters:

```bash
python train.py
```

Or customize training parameters:

```bash
python train.py \
    --batch_size 64 \
    --num_epochs 100 \
    --lr 0.001 \
    --hidden_dim 256 \
    --dropout 0.3 \
    --checkpoint_dir models/checkpoints \
    --log_dir logs
```

Key training parameters:
- `--batch_size`: Batch size (default: 32)
- `--num_epochs`: Number of training epochs (default: 100)
- `--lr`: Learning rate (default: 0.001)
- `--hidden_dim`: Hidden dimension size (default: 256)
- `--dropout`: Dropout probability (default: 0.3)
- `--constraint_weight`: Weight for physical constraint loss (default: 0.1)

Monitor training with TensorBoard:
```bash
tensorboard --logdir logs
```

### 3. Evaluate the Model

Evaluate on test data and generate visualizations:

```bash
python predict.py \
    --model_path models/checkpoints/best_model.pth \
    --data_path data/processed/test_data.npz \
    --output_dir results \
    --visualize
```

This will generate:
- `metrics.txt`: Detailed evaluation metrics (MAE, RMSE, R², Correlation)
- `prediction_scatter.png`: Scatter plots of predictions vs true values
- `error_distribution.png`: Error distribution histograms
- `example_predictions.png`: Visualization of example predictions
- `correlation_heatmap.png`: Correlation matrix heatmap

## Model Architecture

### MetamaterialNet

The model uses a dual-branch architecture:

1. **CNN Branch** (Geometric Patterns):
   - 4 convolutional blocks with batch normalization
   - Progressive feature extraction: 32 → 64 → 128 → 256 channels
   - Adaptive pooling to fixed size
   - Total: ~4M parameters

2. **MLP Branch** (Material Composition):
   - 2 fully connected layers with batch normalization
   - Processes material fractions and physical parameters
   - Output: 256-dimensional feature vector

3. **Fusion Module**:
   - Combines CNN and MLP features
   - 2 fully connected layers with dropout
   - Shared representation for all optical properties

4. **Task-Specific Heads**:
   - Separate prediction heads for transmittance, absorptance, reflectance
   - Sigmoid activation to constrain outputs to [0, 1]

### Loss Function

Custom multi-task loss with physical constraints:

```
L_total = L_MSE(T) + L_MSE(A) + L_MSE(R) + α * L_constraint

where L_constraint = MSE(T_pred + A_pred + R_pred, 1)
```

## Supported Materials

The model supports 8 common metamaterial components:

| Material | Refractive Index | Extinction Coeff. | Density (g/cm³) |
|----------|------------------|-------------------|-----------------|
| Au (Gold) | 0.47 | 2.82 | 19.3 |
| Ag (Silver) | 0.18 | 3.44 | 10.5 |
| Cu (Copper) | 0.94 | 2.43 | 8.96 |
| Al (Aluminum) | 1.44 | 5.23 | 2.70 |
| Ti (Titanium) | 2.07 | 2.89 | 4.51 |
| SiO₂ (Silicon Dioxide) | 1.46 | 0.0 | 2.65 |
| Si (Silicon) | 3.88 | 0.02 | 2.33 |
| TiO₂ (Titanium Dioxide) | 2.61 | 0.0 | 4.23 |

## Geometric Patterns

Supported periodic pattern types:
- **Circles**: Circular nanodisks arranged in periodic array
- **Squares**: Square nanopatches in grid formation
- **Crosses**: Cross-shaped nanostructures
- **Hexagons**: Hexagonal close-packed arrangements

Pattern parameters:
- Image size: 64×64 pixels (default)
- Number of periodic units: 3-8
- Feature sizes: Randomly varied within physical constraints

## Results

Expected performance on test set:
- **Transmittance**: MAE < 0.02, R² > 0.95
- **Absorptance**: MAE < 0.02, R² > 0.95
- **Reflectance**: MAE < 0.02, R² > 0.95

## Customization

### Adding New Materials

Edit `src/data/data_generator.py` and add to the `materials` dictionary:

```python
self.materials = {
    ...
    'NewMaterial': {
        'refractive_index': 2.0,
        'extinction': 0.1,
        'density': 5.0
    }
}
```

### Adding New Pattern Types

Add a new pattern generation method in `MetamaterialDataGenerator.generate_geometric_pattern()`:

```python
elif pattern_type == 'new_pattern':
    # Your pattern generation code here
    pass
```

### Adjusting Model Capacity

Modify the model architecture in `src/models/metamaterial_net.py`:
- Change number of convolutional layers
- Adjust hidden dimensions
- Modify dropout rates

## Performance Tips

1. **GPU Acceleration**: Use CUDA-enabled GPU for 10-20× speedup
2. **Batch Size**: Increase batch size for faster training (if GPU memory allows)
3. **Data Augmentation**: Add rotation/flip augmentations for better generalization
4. **Learning Rate**: Use learning rate finder to optimize training
5. **Early Stopping**: Monitor validation loss to prevent overfitting

## Citation

If you use this code in your research, please cite:

```bibtex
@software{metamaterial_prediction,
  title={Nano-Optical Metamaterial Structure and Optical Property Prediction},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/Structure-prediction-of-nano-optical-metamaterials}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the deep learning framework
- Scientific community for metamaterial research insights
- Open-source contributors

## Contact

For questions or issues, please open an issue on GitHub or contact [your-email@example.com].

## Future Work

- [ ] Add support for 3D geometric structures
- [ ] Implement transfer learning from pre-trained models
- [ ] Include wavelength-dependent predictions
- [ ] Add GAN-based inverse design capabilities
- [ ] Integrate with electromagnetic simulation tools (FDTD, FEM)
- [ ] Support for experimental data import and fine-tuning
