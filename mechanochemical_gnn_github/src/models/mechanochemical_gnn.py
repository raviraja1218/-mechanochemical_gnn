"""
Fixed Mechanochemical GNN Architecture - FIXED VERSION
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, global_mean_pool
import numpy as np

class FixedProteinEncoder(nn.Module):
    def __init__(self, input_dim=25, hidden_dim=128, heads=4, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.gat1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim * heads)
        
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, protein_data):
        x = protein_data['x']
        edge_index = protein_data['edge_index']
        
        # First GAT layer
        x1 = self.gat1(x, edge_index)
        x1 = self.norm1(x1)
        x1 = F.relu(x1)
        x1 = self.dropout(x1)
        
        # Second GAT layer with residual
        x2 = self.gat2(x1, edge_index)
        x2 = self.norm2(x2 + x1[:, :self.hidden_dim])
        x2 = F.relu(x2)
        x2 = self.dropout(x2)
        
        # Attention pooling
        att_weights = torch.softmax(self.attention(x2), dim=0)
        protein_embedding = (x2 * att_weights).sum(dim=0, keepdim=True)
        
        return protein_embedding, att_weights

class FixedLigandEncoder(nn.Module):
    def __init__(self, input_dim=18, hidden_dim=128, heads=4, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        
        self.gat1 = GATConv(input_dim, hidden_dim, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim * heads)
        
        self.gat2 = GATConv(hidden_dim * heads, hidden_dim, heads=1, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        self.pool = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
    def forward(self, ligand_data):
        x = ligand_data['x']
        edge_index = ligand_data['edge_index']
        batch = ligand_data.get('batch', torch.zeros(x.size(0), dtype=torch.long))
        
        x1 = self.gat1(x, edge_index)
        x1 = self.norm1(x1)
        x1 = F.relu(x1)
        
        x2 = self.gat2(x1, edge_index)
        x2 = self.norm2(x2)
        x2 = F.relu(x2)
        
        ligand_embedding = global_mean_pool(x2, batch)
        ligand_embedding = self.pool(ligand_embedding)
        
        return ligand_embedding

class FixedPhysicsLayer(nn.Module):
    def __init__(self, vdw_dim=5, hbond_dim=7, elec_dim=7, hydro_dim=7, hidden_dim=64):
        super().__init__()
        
        self.vdw_mlp = nn.Sequential(
            nn.Linear(vdw_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        self.hbond_mlp = nn.Sequential(
            nn.Linear(hbond_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        self.elec_mlp = nn.Sequential(
            nn.Linear(elec_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        self.hydro_mlp = nn.Sequential(
            nn.Linear(hydro_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        self.importance_weights = nn.Parameter(torch.ones(4))
        
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
    def forward(self, physics_features):
        vdw_encoded = self.vdw_mlp(physics_features['vdw'])
        hbond_encoded = self.hbond_mlp(physics_features['hbond'])
        elec_encoded = self.elec_mlp(physics_features['electrostatic'])
        hydro_encoded = self.hydro_mlp(physics_features['hydrophobic'])
        
        weights = F.softmax(self.importance_weights, dim=0)
        physics_embedding = (
            weights[0] * vdw_encoded +
            weights[1] * hbond_encoded +
            weights[2] * elec_encoded +
            weights[3] * hydro_encoded
        )
        
        return physics_embedding, weights

class FixedFusionModule(nn.Module):
    def __init__(self, protein_dim=128, ligand_dim=128, physics_dim=32, hidden_dim=256):
        super().__init__()
        
        self.fusion = nn.Sequential(
            nn.Linear(protein_dim + ligand_dim + physics_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
    def forward(self, protein_embedding, ligand_embedding, physics_embedding):
        combined = torch.cat([
            protein_embedding,
            ligand_embedding,
            physics_embedding
        ], dim=1)
        
        fused = self.fusion(combined)
        return fused

class FixedMechanochemicalGNN(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.protein_encoder = FixedProteinEncoder()
        self.ligand_encoder = FixedLigandEncoder()
        self.physics_layer = FixedPhysicsLayer()
        self.fusion_module = FixedFusionModule()
        
        self.prediction_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
        self.apply(self._init_weights)
        
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
                
    def forward(self, protein_data, ligand_data, physics_features):
        protein_embedding, protein_att = self.protein_encoder(protein_data)
        ligand_embedding = self.ligand_encoder(ligand_data)
        physics_embedding, physics_weights = self.physics_layer(physics_features)
        
        fused = self.fusion_module(protein_embedding, ligand_embedding, physics_embedding)
        prediction = self.prediction_head(fused)
        
        return {
            'prediction': prediction.squeeze(-1),
            'protein_attention': protein_att,
            'physics_weights': physics_weights
        }

if __name__ == "__main__":
    print("Testing fixed model...")
    model = FixedMechanochemicalGNN()
    
    # Test with correct data structure
    protein_data = {
        'x': torch.randn(100, 25),
        'edge_index': torch.randint(0, 100, (2, 200))
    }
    
    ligand_data = {
        'x': torch.randn(50, 18),
        'edge_index': torch.randint(0, 50, (2, 60)),
        'batch': torch.zeros(50, dtype=torch.long)
    }
    
    physics_features = {
        'vdw': torch.randn(1, 5),
        'hbond': torch.randn(1, 7),
        'electrostatic': torch.randn(1, 7),
        'hydrophobic': torch.randn(1, 7)
    }
    
    output = model(protein_data, ligand_data, physics_features)
    print(f"Output shape: {output['prediction'].shape}")
    print(f"Physics weights: {output['physics_weights']}")
    print("✅ Model forward pass successful!")
