"""
Training utilities for the metamaterial prediction model.
"""

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import os
import json
import numpy as np
from typing import Dict


class Trainer:
    """
    Trainer class for metamaterial prediction model.
    """

    def __init__(self,
                 model: nn.Module,
                 criterion,
                 optimizer,
                 scheduler,
                 device: torch.device,
                 checkpoint_dir: str = 'models/checkpoints',
                 log_dir: str = 'logs'):
        """
        Args:
            model: The neural network model
            criterion: Loss function
            optimizer: Optimizer
            scheduler: Learning rate scheduler
            device: Device to train on
            checkpoint_dir: Directory to save checkpoints
            log_dir: Directory for tensorboard logs
        """
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.checkpoint_dir = checkpoint_dir
        self.log_dir = log_dir

        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)

        self.writer = SummaryWriter(log_dir)
        self.best_val_loss = float('inf')
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_metrics': [],
            'val_metrics': []
        }

    def train_epoch(self, dataloader):
        """
        Train for one epoch.
        """
        self.model.train()
        total_loss = 0
        metrics_accumulator = {
            'mse_loss': 0,
            'constraint_loss': 0,
            'mae_t': 0,
            'mae_a': 0,
            'mae_r': 0
        }

        pbar = tqdm(dataloader, desc='Training')
        for batch_idx, (patterns, compositions, targets) in enumerate(pbar):
            # Move to device
            patterns = patterns.to(self.device)
            compositions = compositions.to(self.device)
            targets = {k: v.to(self.device) for k, v in targets.items()}

            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(patterns, compositions)

            # Compute loss
            loss, loss_dict = self.criterion(predictions, targets)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()

            # Accumulate metrics
            total_loss += loss.item()
            for key in ['mse_loss', 'constraint_loss']:
                metrics_accumulator[key] += loss_dict[key]

            # Calculate MAE for each property
            with torch.no_grad():
                metrics_accumulator['mae_t'] += torch.mean(
                    torch.abs(predictions['transmittance'] - targets['transmittance'])
                ).item()
                metrics_accumulator['mae_a'] += torch.mean(
                    torch.abs(predictions['absorptance'] - targets['absorptance'])
                ).item()
                metrics_accumulator['mae_r'] += torch.mean(
                    torch.abs(predictions['reflectance'] - targets['reflectance'])
                ).item()

            # Update progress bar
            pbar.set_postfix({'loss': loss.item()})

        # Average metrics
        n_batches = len(dataloader)
        avg_loss = total_loss / n_batches
        avg_metrics = {k: v / n_batches for k, v in metrics_accumulator.items()}

        return avg_loss, avg_metrics

    def validate(self, dataloader):
        """
        Validate the model.
        """
        self.model.eval()
        total_loss = 0
        metrics_accumulator = {
            'mse_loss': 0,
            'constraint_loss': 0,
            'mae_t': 0,
            'mae_a': 0,
            'mae_r': 0
        }

        all_predictions = {'transmittance': [], 'absorptance': [], 'reflectance': []}
        all_targets = {'transmittance': [], 'absorptance': [], 'reflectance': []}

        with torch.no_grad():
            pbar = tqdm(dataloader, desc='Validation')
            for patterns, compositions, targets in pbar:
                # Move to device
                patterns = patterns.to(self.device)
                compositions = compositions.to(self.device)
                targets = {k: v.to(self.device) for k, v in targets.items()}

                # Forward pass
                predictions = self.model(patterns, compositions)

                # Compute loss
                loss, loss_dict = self.criterion(predictions, targets)

                # Accumulate metrics
                total_loss += loss.item()
                for key in ['mse_loss', 'constraint_loss']:
                    metrics_accumulator[key] += loss_dict[key]

                # Calculate MAE
                metrics_accumulator['mae_t'] += torch.mean(
                    torch.abs(predictions['transmittance'] - targets['transmittance'])
                ).item()
                metrics_accumulator['mae_a'] += torch.mean(
                    torch.abs(predictions['absorptance'] - targets['absorptance'])
                ).item()
                metrics_accumulator['mae_r'] += torch.mean(
                    torch.abs(predictions['reflectance'] - targets['reflectance'])
                ).item()

                # Store predictions and targets for correlation analysis
                for key in all_predictions.keys():
                    all_predictions[key].append(predictions[key].cpu().numpy())
                    all_targets[key].append(targets[key].cpu().numpy())

                pbar.set_postfix({'loss': loss.item()})

        # Average metrics
        n_batches = len(dataloader)
        avg_loss = total_loss / n_batches
        avg_metrics = {k: v / n_batches for k, v in metrics_accumulator.items()}

        # Concatenate all predictions and targets
        for key in all_predictions.keys():
            all_predictions[key] = np.concatenate(all_predictions[key])
            all_targets[key] = np.concatenate(all_targets[key])

        # Calculate correlation coefficients
        for key in all_predictions.keys():
            corr = np.corrcoef(all_predictions[key], all_targets[key])[0, 1]
            avg_metrics[f'corr_{key[0]}'] = corr

        return avg_loss, avg_metrics

    def train(self, train_loader, val_loader, num_epochs: int):
        """
        Train the model for multiple epochs.
        """
        print(f"Starting training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        for epoch in range(num_epochs):
            print(f"\nEpoch {epoch + 1}/{num_epochs}")

            # Train
            train_loss, train_metrics = self.train_epoch(train_loader)
            self.history['train_loss'].append(train_loss)
            self.history['train_metrics'].append(train_metrics)

            # Validate
            val_loss, val_metrics = self.validate(val_loader)
            self.history['val_loss'].append(val_loss)
            self.history['val_metrics'].append(val_metrics)

            # Update learning rate
            self.scheduler.step(val_loss)

            # Log to tensorboard
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('LR', self.optimizer.param_groups[0]['lr'], epoch)

            for key, value in train_metrics.items():
                self.writer.add_scalar(f'Train/{key}', value, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'Val/{key}', value, epoch)

            # Print metrics
            print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            print(f"Train MAE - T: {train_metrics['mae_t']:.4f}, "
                  f"A: {train_metrics['mae_a']:.4f}, R: {train_metrics['mae_r']:.4f}")
            print(f"Val MAE - T: {val_metrics['mae_t']:.4f}, "
                  f"A: {val_metrics['mae_a']:.4f}, R: {val_metrics['mae_r']:.4f}")
            if 'corr_t' in val_metrics:
                print(f"Val Correlation - T: {val_metrics['corr_t']:.4f}, "
                      f"A: {val_metrics['corr_a']:.4f}, R: {val_metrics['corr_r']:.4f}")

            # Save best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, is_best=True)
                print(f"Best model saved with val_loss: {val_loss:.4f}")

            # Save regular checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)

        print("\nTraining completed!")
        self.writer.close()

        # Save training history
        history_path = os.path.join(self.checkpoint_dir, 'training_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        Save model checkpoint.
        """
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'history': self.history
        }

        if is_best:
            path = os.path.join(self.checkpoint_dir, 'best_model.pth')
        else:
            path = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch + 1}.pth')

        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """
        Load model checkpoint.
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_loss = checkpoint['best_val_loss']
        self.history = checkpoint['history']
        print(f"Checkpoint loaded from {path}")
        return checkpoint['epoch']
