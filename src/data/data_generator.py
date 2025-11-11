"""
Data generator for synthetic nano-optical metamaterial data.
Generates geometric structures, atomic compositions, and corresponding optical properties.
"""

import numpy as np
import torch
from typing import Tuple, Dict
import json
import os


class MetamaterialDataGenerator:
    """
    Generator for synthetic nano-optical metamaterial data.
    Creates periodic patterns with various geometries and material compositions.
    """

    def __init__(self, image_size: int = 64, seed: int = 42):
        """
        Args:
            image_size: Size of the geometric pattern images (image_size x image_size)
            seed: Random seed for reproducibility
        """
        self.image_size = image_size
        self.seed = seed
        np.random.seed(seed)

        # Material database with optical properties
        self.materials = {
            'Au': {'refractive_index': 0.47, 'extinction': 2.82, 'density': 19.3},
            'Ag': {'refractive_index': 0.18, 'extinction': 3.44, 'density': 10.5},
            'Cu': {'refractive_index': 0.94, 'extinction': 2.43, 'density': 8.96},
            'Al': {'refractive_index': 1.44, 'extinction': 5.23, 'density': 2.70},
            'Ti': {'refractive_index': 2.07, 'extinction': 2.89, 'density': 4.51},
            'SiO2': {'refractive_index': 1.46, 'extinction': 0.0, 'density': 2.65},
            'Si': {'refractive_index': 3.88, 'extinction': 0.02, 'density': 2.33},
            'TiO2': {'refractive_index': 2.61, 'extinction': 0.0, 'density': 4.23},
        }

        self.material_names = list(self.materials.keys())

    def generate_geometric_pattern(self, pattern_type: str = None) -> np.ndarray:
        """
        Generate a geometric pattern for the metamaterial structure.

        Args:
            pattern_type: Type of pattern ('circles', 'squares', 'crosses', 'random')

        Returns:
            2D array representing the geometric pattern
        """
        if pattern_type is None:
            pattern_type = np.random.choice(['circles', 'squares', 'crosses', 'hexagons'])

        pattern = np.zeros((self.image_size, self.image_size))

        # Number of periodic units
        n_units = np.random.randint(3, 8)
        unit_size = self.image_size // n_units

        if pattern_type == 'circles':
            radius = unit_size // 3 + np.random.randint(0, unit_size // 4)
            for i in range(n_units):
                for j in range(n_units):
                    center_x = i * unit_size + unit_size // 2
                    center_y = j * unit_size + unit_size // 2
                    y, x = np.ogrid[:self.image_size, :self.image_size]
                    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
                    pattern[mask] = 1

        elif pattern_type == 'squares':
            size = unit_size // 2 + np.random.randint(0, unit_size // 4)
            for i in range(n_units):
                for j in range(n_units):
                    center_x = i * unit_size + unit_size // 2
                    center_y = j * unit_size + unit_size // 2
                    x1, x2 = center_x - size // 2, center_x + size // 2
                    y1, y2 = center_y - size // 2, center_y + size // 2
                    x1, x2 = max(0, x1), min(self.image_size, x2)
                    y1, y2 = max(0, y1), min(self.image_size, y2)
                    pattern[y1:y2, x1:x2] = 1

        elif pattern_type == 'crosses':
            width = unit_size // 4 + np.random.randint(1, unit_size // 6)
            length = unit_size // 2 + np.random.randint(0, unit_size // 4)
            for i in range(n_units):
                for j in range(n_units):
                    center_x = i * unit_size + unit_size // 2
                    center_y = j * unit_size + unit_size // 2
                    # Horizontal bar
                    x1, x2 = center_x - length // 2, center_x + length // 2
                    y1, y2 = center_y - width // 2, center_y + width // 2
                    x1, x2 = max(0, x1), min(self.image_size, x2)
                    y1, y2 = max(0, y1), min(self.image_size, y2)
                    pattern[y1:y2, x1:x2] = 1
                    # Vertical bar
                    x1, x2 = center_x - width // 2, center_x + width // 2
                    y1, y2 = center_y - length // 2, center_y + length // 2
                    x1, x2 = max(0, x1), min(self.image_size, x2)
                    y1, y2 = max(0, y1), min(self.image_size, y2)
                    pattern[y1:y2, x1:x2] = 1

        elif pattern_type == 'hexagons':
            radius = unit_size // 3
            for i in range(n_units):
                for j in range(n_units):
                    center_x = i * unit_size + unit_size // 2
                    center_y = j * unit_size + unit_size // 2
                    if j % 2 == 1:
                        center_x += unit_size // 2
                    # Create hexagon approximation with circle
                    y, x = np.ogrid[:self.image_size, :self.image_size]
                    mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
                    pattern[mask] = 1

        return pattern

    def calculate_optical_properties(self,
                                     pattern: np.ndarray,
                                     material_composition: Dict[str, float],
                                     thickness: float,
                                     wavelength: float = 600) -> Dict[str, float]:
        """
        Calculate optical properties based on geometry and material composition.
        This is a simplified physical model for demonstration.

        Args:
            pattern: Geometric pattern
            material_composition: Dictionary of material names and their fractions
            thickness: Thickness of the structure (nm)
            wavelength: Wavelength of light (nm)

        Returns:
            Dictionary with transmittance, absorptance, and reflectance
        """
        # Calculate effective refractive index and extinction coefficient
        n_eff = 0
        k_eff = 0
        for material, fraction in material_composition.items():
            props = self.materials[material]
            n_eff += props['refractive_index'] * fraction
            k_eff += props['extinction'] * fraction

        # Fill factor (fraction of area covered by material)
        fill_factor = np.mean(pattern)

        # Simplified optical calculation using Beer-Lambert law and Fresnel equations
        # This is a phenomenological model

        # Absorption coefficient
        alpha = 4 * np.pi * k_eff / wavelength * thickness * fill_factor

        # Reflection at interface (simplified Fresnel)
        r = ((n_eff - 1) / (n_eff + 1)) ** 2 * fill_factor

        # Transmittance (Beer-Lambert)
        t = (1 - r) * np.exp(-alpha)

        # Absorptance
        a = (1 - r) * (1 - np.exp(-alpha))

        # Reflectance
        r_final = r + (1 - r) * (1 - t - a) * 0.5

        # Ensure physical constraints: T + A + R ≈ 1
        total = t + a + r_final
        if total > 0:
            t = t / total
            a = a / total
            r_final = r_final / total

        # Add some noise to make it more realistic
        noise_level = 0.02
        t = np.clip(t + np.random.normal(0, noise_level), 0, 1)
        a = np.clip(a + np.random.normal(0, noise_level), 0, 1)
        r_final = np.clip(r_final + np.random.normal(0, noise_level), 0, 1)

        # Renormalize
        total = t + a + r_final
        t = t / total
        a = a / total
        r_final = r_final / total

        return {
            'transmittance': float(t),
            'absorptance': float(a),
            'reflectance': float(r_final)
        }

    def generate_sample(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
        """
        Generate a single sample of metamaterial data.

        Returns:
            Tuple of (pattern, composition_vector, optical_properties)
        """
        # Generate geometric pattern
        pattern = self.generate_geometric_pattern()

        # Generate material composition (2-3 materials)
        n_materials = np.random.randint(1, 4)
        selected_materials = np.random.choice(self.material_names, n_materials, replace=False)

        # Random fractions that sum to 1
        fractions = np.random.dirichlet(np.ones(n_materials))
        material_composition = {mat: frac for mat, frac in zip(selected_materials, fractions)}

        # Create composition vector (one-hot encoded + fractions)
        composition_vector = np.zeros(len(self.material_names))
        for material, fraction in material_composition.items():
            idx = self.material_names.index(material)
            composition_vector[idx] = fraction

        # Random thickness (50-500 nm)
        thickness = np.random.uniform(50, 500)

        # Random wavelength (400-800 nm, visible spectrum)
        wavelength = np.random.uniform(400, 800)

        # Calculate optical properties
        optical_props = self.calculate_optical_properties(
            pattern, material_composition, thickness, wavelength
        )

        # Add thickness and wavelength to inputs
        additional_features = np.array([thickness / 500.0, wavelength / 800.0])  # Normalized

        return pattern, np.concatenate([composition_vector, additional_features]), optical_props

    def generate_dataset(self, n_samples: int, save_path: str = None) -> Dict:
        """
        Generate a dataset of metamaterial samples.

        Args:
            n_samples: Number of samples to generate
            save_path: Path to save the dataset (optional)

        Returns:
            Dictionary containing patterns, compositions, and optical properties
        """
        patterns = []
        compositions = []
        transmittances = []
        absorptances = []
        reflectances = []

        for i in range(n_samples):
            pattern, composition, optical_props = self.generate_sample()
            patterns.append(pattern)
            compositions.append(composition)
            transmittances.append(optical_props['transmittance'])
            absorptances.append(optical_props['absorptance'])
            reflectances.append(optical_props['reflectance'])

        dataset = {
            'patterns': np.array(patterns),
            'compositions': np.array(compositions),
            'transmittance': np.array(transmittances),
            'absorptance': np.array(absorptances),
            'reflectance': np.array(reflectances),
            'material_names': self.material_names
        }

        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            np.savez(save_path, **dataset)
            print(f"Dataset saved to {save_path}")

        return dataset


if __name__ == "__main__":
    # Generate example dataset
    generator = MetamaterialDataGenerator(image_size=64)

    # Generate training set
    print("Generating training dataset...")
    train_dataset = generator.generate_dataset(
        n_samples=5000,
        save_path='../../data/processed/train_data.npz'
    )

    # Generate validation set
    print("Generating validation dataset...")
    val_dataset = generator.generate_dataset(
        n_samples=1000,
        save_path='../../data/processed/val_data.npz'
    )

    # Generate test set
    print("Generating test dataset...")
    test_dataset = generator.generate_dataset(
        n_samples=1000,
        save_path='../../data/processed/test_data.npz'
    )

    print(f"\nDataset shapes:")
    print(f"Patterns: {train_dataset['patterns'].shape}")
    print(f"Compositions: {train_dataset['compositions'].shape}")
    print(f"Transmittance: {train_dataset['transmittance'].shape}")
    print(f"\nOptical properties statistics (training set):")
    print(f"Transmittance - mean: {np.mean(train_dataset['transmittance']):.3f}, std: {np.std(train_dataset['transmittance']):.3f}")
    print(f"Absorptance - mean: {np.mean(train_dataset['absorptance']):.3f}, std: {np.std(train_dataset['absorptance']):.3f}")
    print(f"Reflectance - mean: {np.mean(train_dataset['reflectance']):.3f}, std: {np.std(train_dataset['reflectance']):.3f}")
