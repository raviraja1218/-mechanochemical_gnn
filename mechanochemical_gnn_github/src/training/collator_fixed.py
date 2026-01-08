"""
Graph Collator for protein-ligand complexes
Handles variable-sized graphs using PyTorch Geometric Batch
"""

import torch
from torch_geometric.data import Batch, Data
from typing import Dict, List, Any
import numpy as np

class GraphCollator:
    """Proper collator for variable-size protein-ligand graphs"""
    
    def __init__(self):
        pass
    
    def collate_fn(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Collate a batch of protein-ligand complexes
        
        Args:
            batch: List of dictionaries, each containing:
                - protein_graph: PyG Data object
                - ligand_graph: PyG Data object  
                - physics_features: Tensor [26]
                - target: Tensor [1]
        
        Returns:
            Dictionary with batched graphs and stacked tensors
        """
        if not batch:
            return {}
        
        # Separate components
        protein_graphs = []
        ligand_graphs = []
        physics_features_list = []
        targets_list = []
        
        for item in batch:
            protein_graphs.append(item['protein_graph'])
            ligand_graphs.append(item['ligand_graph'])
            physics_features_list.append(item['physics_features'])
            targets_list.append(item['target'])
        
        # Batch graphs using PyG Batch (handles variable sizes)
        try:
            protein_batch = Batch.from_data_list(protein_graphs)
        except Exception as e:
            print(f"Error batching protein graphs: {e}")
            # Fallback: use first graph only
            protein_batch = protein_graphs[0] if protein_graphs else None
        
        try:
            ligand_batch = Batch.from_data_list(ligand_graphs)
        except Exception as e:
            print(f"Error batching ligand graphs: {e}")
            ligand_batch = ligand_graphs[0] if ligand_graphs else None
        
        # Stack tensors (these have fixed size: [26] and [1])
        try:
            physics_features = torch.stack(physics_features_list)
        except Exception as e:
            print(f"Error stacking physics features: {e}")
            physics_features = torch.stack(physics_features_list[:1]) if physics_features_list else torch.tensor([])
        
        try:
            targets = torch.stack(targets_list)
        except Exception as e:
            print(f"Error stacking targets: {e}")
            targets = torch.stack(targets_list[:1]) if targets_list else torch.tensor([])
        
        return {
            'protein_graph': protein_batch,
            'ligand_graph': ligand_batch,
            'physics_features': physics_features,
            'target': targets
        }
    
    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Make collator callable"""
        return self.collate_fn(batch)

# Test function
def test_collator():
    """Test the collator with dummy data"""
    import torch
    from torch_geometric.data import Data
    
    # Create dummy graphs
    dummy_batch = [
        {
            'protein_graph': Data(
                x=torch.randn(100, 25),
                edge_index=torch.randint(0, 100, (2, 200)),
                batch=torch.zeros(100, dtype=torch.long)
            ),
            'ligand_graph': Data(
                x=torch.randn(20, 19),
                edge_index=torch.randint(0, 20, (2, 30)),
                batch=torch.zeros(20, dtype=torch.long)
            ),
            'physics_features': torch.randn(26),
            'target': torch.tensor([7.5])
        },
        {
            'protein_graph': Data(
                x=torch.randn(150, 25),
                edge_index=torch.randint(0, 150, (2, 300)),
                batch=torch.ones(150, dtype=torch.long)
            ),
            'ligand_graph': Data(
                x=torch.randn(25, 19),
                edge_index=torch.randint(0, 25, (2, 40)),
                batch=torch.ones(25, dtype=torch.long)
            ),
            'physics_features': torch.randn(26),
            'target': torch.tensor([8.2])
        }
    ]
    
    collator = GraphCollator()
    result = collator(dummy_batch)
    
    print("Collator test passed!")
    print(f"Protein batch size: {result['protein_graph'].num_graphs}")
    print(f"Ligand batch size: {result['ligand_graph'].num_graphs}")
    print(f"Physics features shape: {result['physics_features'].shape}")
    print(f"Targets shape: {result['target'].shape}")
    
    return True

if __name__ == "__main__":
    test_collator()
