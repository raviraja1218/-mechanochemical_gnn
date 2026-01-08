"""
Training pipeline for Mechanochemical GNN
Fixed version with proper graph batching
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torch.utils.data import DataLoader
import numpy as np
import os
from pathlib import Path
from tqdm import tqdm
import wandb
import json
from datetime import datetime

# Import the fixed collator
try:
    from .collator_fixed import GraphCollator
except ImportError:
    # For standalone testing
    from collator_fixed import GraphCollator

class TrainerFixed:
    """Trainer for Mechanochemical GNN with fixed batching"""
    
    def __init__(self, model, config, device=None):
        """
        Initialize trainer
        
        Args:
            model: MechanochemicalGNN model
            config: Configuration dictionary
            device: torch device (cuda/cpu)
        """
        self.model = model
        self.config = config
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Move model to device
        self.model.to(self.device)
        
        # Setup optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Setup scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config['training']['T_0'],
            T_mult=config['training']['T_mult']
        )
        
        # Setup loss
        self.criterion = nn.MSELoss()
        
        # Training state
        self.current_epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        # Setup checkpoint directory
        self.checkpoint_dir = Path(config['training']['checkpoint_dir'])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        self.log_dir = Path(config['training']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Wandb logging
        self.use_wandb = config['training'].get('use_wandb', False)
        if self.use_wandb:
            wandb.init(project="mechanochemical-gnn", config=config)
    
    def train_epoch(self, train_loader, epoch):
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch} [Train]")
        for batch in pbar:
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(batch)
            loss = self.criterion(predictions, batch['target'])
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimization step
            self.optimizer.step()
            
            # Update statistics
            total_loss += loss.item()
            num_batches += 1
            
            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def validate(self, val_loader):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        num_batches = 0
        
        with torch.no_grad():
            for batch in val_loader:
                # Move batch to device
                batch = self._move_batch_to_device(batch)
                
                # Forward pass
                predictions = self.model(batch)
                loss = self.criterion(predictions, batch['target'])
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss
    
    def _move_batch_to_device(self, batch):
        """Move batch to appropriate device"""
        moved_batch = {}
        
        for key, value in batch.items():
            if key in ['protein_graph', 'ligand_graph']:
                # PyG Data objects
                if value is not None:
                    moved_batch[key] = value.to(self.device)
                else:
                    moved_batch[key] = value
            elif isinstance(value, torch.Tensor):
                moved_batch[key] = value.to(self.device)
            else:
                moved_batch[key] = value
        
        return moved_batch
    
    def train(self, train_loader, val_loader, num_epochs):
        """Main training loop"""
        print(f"Starting training for {num_epochs} epochs")
        print(f"Using device: {self.device}")
        
        # Early stopping
        patience = self.config['training'].get('patience', 5)
        min_delta = self.config['training'].get('min_delta', 0.01)
        patience_counter = 0
        
        for epoch in range(1, num_epochs + 1):
            print(f"\n{'='*60}")
            print(f"Epoch {epoch}/{num_epochs}")
            print(f"{'='*60}")
            
            # Train
            train_loss = self.train_epoch(train_loader, epoch)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Update scheduler
            self.scheduler.step()
            
            # Logging
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, LR: {current_lr:.6f}")
            
            if self.use_wandb:
                wandb.log({
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'lr': current_lr,
                    'epoch': epoch
                })
            
            # Save checkpoint
            if epoch % self.config['training'].get('save_frequency', 5) == 0:
                self.save_checkpoint(epoch, val_loss, is_best=False)
            
            # Check for best model
            if val_loss < self.best_val_loss - min_delta:
                self.best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best=True)
                patience_counter = 0
                print(f"New best model! Val loss: {val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping triggered at epoch {epoch}")
                    break
        
        # Save final model
        self.save_checkpoint(num_epochs, self.val_losses[-1], is_best=False, is_final=True)
        
        return self.best_val_loss
    
    def save_checkpoint(self, epoch, val_loss, is_best=False, is_final=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_loss': val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'config': self.config
        }
        
        if is_best:
            checkpoint_path = self.checkpoint_dir / 'best_model.pth'
        elif is_final:
            checkpoint_path = self.checkpoint_dir / 'final_model.pth'
        else:
            checkpoint_path = self.checkpoint_dir / f'checkpoint_epoch_{epoch}.pth'
        
        torch.save(checkpoint, checkpoint_path)
        
        # Save loss history
        loss_history = {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'epochs': list(range(1, len(self.train_losses) + 1))
        }
        
        loss_path = self.log_dir / 'loss_history.json'
        with open(loss_path, 'w') as f:
            json.dump(loss_history, f, indent=2)
        
        print(f"Checkpoint saved: {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['val_loss']
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
        print(f"Validation loss: {self.best_val_loss:.4f}")

def create_dataloaders(dataset, config, collator):
    """Create train/val/test dataloaders"""
    from torch.utils.data import random_split
    
    # Split dataset
    total_size = len(dataset)
    train_size = int(0.7 * total_size)
    val_size = int(0.15 * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        num_workers=config['training'].get('num_workers', 0),
        collate_fn=collator.collate_fn
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training'].get('num_workers', 0),
        collate_fn=collator.collate_fn
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        num_workers=config['training'].get('num_workers', 0),
        collate_fn=collator.collate_fn
    )
    
    print(f"Created dataloaders:")
    print(f"  Train: {len(train_dataset)} samples")
    print(f"  Val:   {len(val_dataset)} samples")
    print(f"  Test:  {len(test_dataset)} samples")
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test the trainer
    print("Testing TrainerFixed...")
    
    # Create dummy model and config
    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(26, 1)
        
        def forward(self, batch):
            return self.fc(batch['physics_features']).squeeze(-1)
    
    config = {
        'training': {
            'learning_rate': 0.001,
            'weight_decay': 1e-5,
            'batch_size': 4,
            'T_0': 5,
            'T_mult': 1,
            'checkpoint_dir': 'test_checkpoints',
            'log_dir': 'test_logs',
            'use_wandb': False
        }
    }
    
    # Create trainer
    model = DummyModel()
    trainer = TrainerFixed(model, config, device='cpu')
    
    print("TrainerFixed test completed successfully!")
