#!/usr/bin/env python3
"""
Fixed training script with proper training loop, validation, and early stopping
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from pathlib import Path
import json
import time
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add src to path
import sys
sys.path.append(str(Path(__file__).parent.parent / "src"))

from data.real_affinity_dataset import RealAffinityDataset
from models.fixed_mechanochemical_gnn import FixedMechanochemicalGNN
from training.collator_fixed import GraphCollator

def setup_training():
    """Setup directories and device"""
    # Create output directories
    output_dir = Path("outputs/training/fixed_model")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    return output_dir, device

def create_datasets():
    """Create train/val/test splits with real data"""
    print("Creating datasets...")
    
    # Load all available graphs (using first 100 for speed)
    graph_dir = Path("data/processed/graphs/")
    graph_files = list(graph_dir.glob("*.pt"))
    
    if not graph_files:
        print("No graph files found! Process some complexes first.")
        return None, None, None
    
    print(f"Found {len(graph_files)} graph files")
    
    # Load real affinities
    affinity_file = Path("data/processed/real_affinities.json")
    with open(affinity_file, 'r') as f:
        all_affinities = json.load(f)
    
    # Create list of valid complexes
    valid_complexes = []
    for graph_file in graph_files[:100]:  # Use first 100 for speed
        pdb_id = graph_file.stem.replace('_graph', '')
        if pdb_id in all_affinities:
            valid_complexes.append((pdb_id, graph_file))
    
    print(f"Using {len(valid_complexes)} complexes with real affinities")
    
    # Split indices
    n_total = len(valid_complexes)
    n_train = int(0.7 * n_total)
    n_val = int(0.15 * n_total)
    n_test = n_total - n_train - n_val
    
    indices = list(range(n_total))
    np.random.shuffle(indices)
    
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train+n_val]
    test_indices = indices[n_train+n_val:]
    
    # Create datasets
    train_complexes = [valid_complexes[i] for i in train_indices]
    val_complexes = [valid_complexes[i] for i in val_indices]
    test_complexes = [valid_complexes[i] for i in test_indices]
    
    # Save splits
    splits_dir = Path("data/splits")
    splits_dir.mkdir(parents=True, exist_ok=True)
    
    with open(splits_dir / "train_ids.txt", 'w') as f:
        for pdb_id, _ in train_complexes:
            f.write(f"{pdb_id}\n")
    
    with open(splits_dir / "val_ids.txt", 'w') as f:
        for pdb_id, _ in val_complexes:
            f.write(f"{pdb_id}\n")
    
    with open(splits_dir / "test_ids.txt", 'w') as f:
        for pdb_id, _ in test_complexes:
            f.write(f"{pdb_id}\n")
    
    return train_complexes, val_complexes, test_complexes, all_affinities

def train_epoch(model, dataloader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []
    
    pbar = tqdm(dataloader, desc="Training")
    for batch in pbar:
        # Move to device
        protein_data = {k: v.to(device) for k, v in batch['protein_data'].items()}
        ligand_data = {k: v.to(device) for k, v in batch['ligand_data'].items()}
        physics_features = {k: v.to(device) for k, v in batch['physics_features'].items()}
        affinity = batch['affinity'].to(device)
        
        # Forward pass
        optimizer.zero_grad()
        output = model(protein_data, ligand_data, physics_features)
        loss = criterion(output['prediction'], affinity)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        predictions.extend(output['prediction'].detach().cpu().numpy())
        targets.extend(affinity.cpu().numpy())
        
        pbar.set_postfix({'loss': loss.item()})
    
    # Calculate metrics
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    
    return total_loss / len(dataloader), mse, mae, predictions, targets

def validate(model, dataloader, criterion, device):
    """Validate model"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation"):
            # Move to device
            protein_data = {k: v.to(device) for k, v in batch['protein_data'].items()}
            ligand_data = {k: v.to(device) for k, v in batch['ligand_data'].items()}
            physics_features = {k: v.to(device) for k, v in batch['physics_features'].items()}
            affinity = batch['affinity'].to(device)
            
            # Forward pass
            output = model(protein_data, ligand_data, physics_features)
            loss = criterion(output['prediction'], affinity)
            
            total_loss += loss.item()
            predictions.extend(output['prediction'].cpu().numpy())
            targets.extend(affinity.cpu().numpy())
    
    # Calculate metrics
    predictions = np.array(predictions).flatten()
    targets = np.array(targets).flatten()
    
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    r2 = 1 - mse / np.var(targets)
    
    return total_loss / len(dataloader), mse, mae, r2, predictions, targets

def main():
    print("=" * 60)
    print("FIXED MECHANOCHEMICAL GNN TRAINING")
    print("=" * 60)
    
    # Setup
    output_dir, device = setup_training()
    
    # Create datasets
    train_data, val_data, test_data, affinities = create_datasets()
    if not train_data:
        return
    
    # Create model
    print("\nCreating model...")
    model = FixedMechanochemicalGNN().to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Loss and optimizer
    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-5
    )
    
    # Training parameters
    epochs = 50
    batch_size = 4
    patience = 10
    best_val_loss = float('inf')
    patience_counter = 0
    
    # Training history
    history = {
        'train_loss': [], 'val_loss': [],
        'train_mse': [], 'val_mse': [],
        'train_mae': [], 'val_mae': [],
        'val_r2': [], 'lr': []
    }
    
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Batch size: {batch_size}")
    print(f"Training samples: {len(train_data)}")
    print(f"Validation samples: {len(val_data)}")
    
    start_time = time.time()
    
    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")
        print("-" * 40)
        
        # Train
        train_loss, train_mse, train_mae, train_preds, train_targets = train_epoch(
            model, train_data, optimizer, criterion, device
        )
        
        # Validate
        val_loss, val_mse, val_mae, val_r2, val_preds, val_targets = validate(
            model, val_data, criterion, device
        )
        
        # Update scheduler
        scheduler.step()
        
        # Store history
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_mse'].append(train_mse)
        history['val_mse'].append(val_mse)
        history['train_mae'].append(train_mae)
        history['val_mae'].append(val_mae)
        history['val_r2'].append(val_r2)
        history['lr'].append(optimizer.param_groups[0]['lr'])
        
        # Print metrics
        print(f"Train Loss: {train_loss:.4f}, MSE: {train_mse:.4f}, MAE: {train_mae:.4f}")
        print(f"Val Loss: {val_loss:.4f}, MSE: {val_mse:.4f}, MAE: {val_mae:.4f}, R²: {val_r2:.4f}")
        print(f"LR: {history['lr'][-1]:.6f}")
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            
            # Save best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'val_r2': val_r2,
            }, output_dir / "best_model.pth")
            
            print(f"✓ Saved best model (val_loss: {val_loss:.4f}, R²: {val_r2:.4f})")
        else:
            patience_counter += 1
            print(f"Early stopping counter: {patience_counter}/{patience}")
            
            if patience_counter >= patience:
                print("Early stopping triggered!")
                break
    
    # Training complete
    training_time = time.time() - start_time
    print(f"\nTraining completed in {training_time:.2f} seconds")
    
    # Load best model
    checkpoint = torch.load(output_dir / "best_model.pth")
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("FINAL EVALUATION")
    print("=" * 60)
    
    test_loss, test_mse, test_mae, test_r2, test_preds, test_targets = validate(
        model, test_data, criterion, device
    )
    
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test MSE:  {test_mse:.4f}")
    print(f"Test MAE:  {test_mae:.4f}")
    print(f"Test R²:   {test_r2:.4f}")
    
    # Save results
    results = {
        'test_metrics': {
            'loss': float(test_loss),
            'mse': float(test_mse),
            'mae': float(test_mae),
            'r2': float(test_r2)
        },
        'training_history': history,
        'best_epoch': checkpoint['epoch'],
        'best_val_r2': float(checkpoint['val_r2']),
        'training_time': float(training_time)
    }
    
    with open(output_dir / "training_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Plot training curves
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train')
    axes[0, 0].plot(history['val_loss'], label='Validation')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # R² curve
    axes[0, 1].plot(history['val_r2'])
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('R²')
    axes[0, 1].set_title('Validation R² Score')
    axes[0, 1].grid(True, alpha=0.3)
    
    # MSE curve
    axes[1, 0].plot(history['train_mse'], label='Train')
    axes[1, 0].plot(history['val_mse'], label='Validation')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('MSE')
    axes[1, 0].set_title('Mean Squared Error')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Learning rate
    axes[1, 1].plot(history['lr'])
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Learning Rate')
    axes[1, 1].set_title('Learning Rate Schedule')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "training_curves.png", dpi=300, bbox_inches='tight')
    plt.savefig(output_dir / "training_curves.pdf", bbox_inches='tight')
    
    # Save predictions
    np.save(output_dir / "test_predictions.npy", test_preds)
    np.save(output_dir / "test_targets.npy", test_targets)
    
    print(f"\n✓ Results saved to: {output_dir}")
    print(f"✓ Best model: {output_dir}/best_model.pth")
    print(f"✓ Training curves: {output_dir}/training_curves.png")
    print(f"✓ Final R² score: {test_r2:.4f}")
    
    if test_r2 > 0:
        print("\n🎉 SUCCESS! Model is learning (R² > 0)")
    else:
        print("\n⚠️ WARNING: Model may not be learning properly (R² ≤ 0)")

if __name__ == "__main__":
    main()
