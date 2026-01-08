"""Graph construction utilities for protein-ligand complexes"""

import numpy as np
import torch
from torch_geometric.data import Data
from typing import Dict, List, Tuple, Optional
import networkx as nx
from scipy.spatial import KDTree

def create_protein_graph(protein_data: Dict) -> Data:
    """
    Create protein graph from residue data
    Node features: [residue_type, secondary_structure, hydrophobicity, charge, coords]
    """
    residues = protein_data['residues']
    num_residues = len(residues)
    
    if num_residues == 0:
        raise ValueError("No residues in protein data")
    
    # Map residues to nodes
    node_features = []
    node_coords = []
    
    # Amino acid properties
    amino_acids = {
        'ALA': 0, 'ARG': 1, 'ASN': 2, 'ASP': 3, 'CYS': 4,
        'GLN': 5, 'GLU': 6, 'GLY': 7, 'HIS': 8, 'ILE': 9,
        'LEU': 10, 'LYS': 11, 'MET': 12, 'PHE': 13, 'PRO': 14,
        'SER': 15, 'THR': 16, 'TRP': 17, 'TYR': 18, 'VAL': 19
    }
    
    # Hydrophobicity scale (Kyte-Doolittle)
    hydrophobicity = {
        'ALA': 1.8, 'ARG': -4.5, 'ASN': -3.5, 'ASP': -3.5, 'CYS': 2.5,
        'GLN': -3.5, 'GLU': -3.5, 'GLY': -0.4, 'HIS': -3.2, 'ILE': 4.5,
        'LEU': 3.8, 'LYS': -3.9, 'MET': 1.9, 'PHE': 2.8, 'PRO': -1.6,
        'SER': -0.8, 'THR': -0.7, 'TRP': -0.9, 'TYR': -1.3, 'VAL': 4.2
    }
    
    # Charge at pH 7
    charge = {
        'ASP': -1, 'GLU': -1, 'ARG': 1, 'LYS': 1, 'HIS': 0.5
    }
    
    for residue in residues:
        resname = residue['resname']
        
        # One-hot encode residue type
        aa_onehot = [0] * 20
        if resname in amino_acids:
            aa_onehot[amino_acids[resname]] = 1
        
        # Secondary structure placeholder (simplified - would need DSSP)
        secondary_structure = [0, 0, 1]  # Default to coil
        
        # Hydrophobicity
        hydro = hydrophobicity.get(resname, 0.0)
        
        # Charge
        res_charge = charge.get(resname, 0.0)
        
        # Coordinates (CA atom)
        coords = residue['coords']
        
        # Combine features
        features = aa_onehot + secondary_structure + [hydro, res_charge]
        node_features.append(features)
        node_coords.append(coords)
    
    node_features = torch.tensor(node_features, dtype=torch.float32)  # [N_res, 25]
    node_coords = torch.tensor(node_coords, dtype=torch.float32)      # [N_res, 3]
    
    # Create edges
    # 1. Covalent backbone edges (sequential residues)
    backbone_edges = []
    for i in range(num_residues - 1):
        # Check if same chain and consecutive residue numbers
        if (residues[i]['chain'] == residues[i+1]['chain'] and 
            residues[i+1]['resnum'] == residues[i]['resnum'] + 1):
            backbone_edges.append((i, i+1))
            backbone_edges.append((i+1, i))  # Undirected
    
    # 2. Spatial proximity edges (distance < 4.5 Å)
    spatial_edges = []
    if num_residues > 1:
        coords_np = node_coords.numpy()
        kdtree = KDTree(coords_np)
        pairs = kdtree.query_pairs(r=4.5, output_type='ndarray')
        
        for i, j in pairs:
            if (i, j) not in backbone_edges:  # Don't duplicate backbone edges
                spatial_edges.append((i, j))
                spatial_edges.append((j, i))  # Undirected
    
    # Combine all edges
    all_edges = backbone_edges + spatial_edges
    
    if not all_edges:
        # Create minimal graph with self-loops if no edges
        all_edges = [(i, i) for i in range(num_residues)]
    
    edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
    
    # Create graph data object
    graph = Data(
        x=node_features,
        pos=node_coords,
        edge_index=edge_index,
        num_nodes=num_residues
    )
    
    return graph

def create_ligand_graph(ligand_data: Dict) -> Data:
    """
    Create ligand graph from atom data
    Node features: [atomic_num, hybridization, charge, coords, gasteiger_charge]
    """
    atoms = ligand_data['atoms']
    bonds = ligand_data['bonds']
    num_atoms = len(atoms)
    
    if num_atoms == 0:
        raise ValueError("No atoms in ligand data")
    
    # Node features
    node_features = []
    node_coords = []
    
    # Atom type mapping
    atom_types = {
        1: 0,   # H
        6: 1,   # C
        7: 2,   # N
        8: 3,   # O
        9: 4,   # F
        15: 5,  # P
        16: 6,  # S
        17: 7,  # Cl
        35: 8,  # Br
        53: 9,  # I
    }
    
    # Hybridization mapping
    hybridization_map = {
        'S': 0,    # S (s)
        'SP': 1,   # SP
        'SP2': 2,  # SP2
        'SP3': 3,  # SP3
        'UNSPECIFIED': 4
    }
    
    for atom in atoms:
        atomic_num = atom['atomic_num']
        
        # One-hot encode atom type (10 common types + other)
        atom_type_onehot = [0] * 11
        if atomic_num in atom_types:
            atom_type_onehot[atom_types[atomic_num]] = 1
        else:
            atom_type_onehot[10] = 1  # "Other"
        
        # Hybridization
        hybrid = atom['hybridization']
        hybrid_onehot = [0] * 5
        hybrid_onehot[hybridization_map.get(hybrid, 4)] = 1
        
        # Formal charge (normalized to -1 to +1)
        formal_charge = atom['formal_charge'] / 3.0  # Normalize
        
        # Coordinates
        coords = atom['coords']
        
        # Gasteiger charge placeholder (would compute with RDKit)
        gasteiger_charge = 0.0
        
        # Aromaticity
        is_aromatic = 1.0 if atom['is_aromatic'] else 0.0
        
        # Combine features
        features = atom_type_onehot + hybrid_onehot + [formal_charge, gasteiger_charge, is_aromatic]
        node_features.append(features)
        node_coords.append(coords)
    
    node_features = torch.tensor(node_features, dtype=torch.float32)  # [N_atoms, 18]
    node_coords = torch.tensor(node_coords, dtype=torch.float32)      # [N_atoms, 3]
    
    # Create edges from bonds
    edges = []
    if bonds:
        for bond in bonds:
            i = bond['begin_atom_idx']
            j = bond['end_atom_idx']
            edges.append((i, j))
            edges.append((j, i))  # Undirected
    else:
        # If no bond information, create complete graph (small molecules only)
        for i in range(num_atoms):
            for j in range(i + 1, num_atoms):
                edges.append((i, j))
                edges.append((j, i))
    
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    
    # Create graph data object
    graph = Data(
        x=node_features,
        pos=node_coords,
        edge_index=edge_index,
        num_nodes=num_atoms
    )
    
    return graph

def create_interface_graph(protein_graph: Data, ligand_graph: Data, 
                          cutoff: float = 5.0) -> Data:
    """
    Create interface graph between protein and ligand
    Bipartite edges between protein residues and ligand atoms within cutoff
    """
    protein_coords = protein_graph.pos.numpy()  # [N_res, 3]
    ligand_coords = ligand_graph.pos.numpy()    # [N_atoms, 3]
    
    # Use KDTree for efficient distance calculation
    from scipy.spatial import KDTree
    
    # Find protein residues close to ligand atoms
    protein_tree = KDTree(protein_coords)
    ligand_tree = KDTree(ligand_coords)
    
    # Find all pairs within cutoff
    pairs = protein_tree.query_ball_tree(ligand_tree, r=cutoff)
    
    # Create bipartite edges
    edges = []
    edge_weights = []  # Gaussian weights based on distance
    
    for protein_idx, ligand_indices in enumerate(pairs):
        for ligand_idx in ligand_indices:
            # Calculate distance
            dist = np.linalg.norm(protein_coords[protein_idx] - ligand_coords[ligand_idx])
            
            # Gaussian weight: exp(-d²/σ²) where σ = 2Å
            weight = np.exp(-(dist ** 2) / (2 * 2.0 ** 2))
            
            edges.append((protein_idx, ligand_idx))
            edge_weights.append(weight)
    
    if not edges:
        # If no interface edges, create a single edge
        edges = [(0, 0)]
        edge_weights = [1.0]
    
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    edge_weights = torch.tensor(edge_weights, dtype=torch.float32)
    
    # Create interface graph
    interface_graph = Data(
        protein_x=protein_graph.x,
        ligand_x=ligand_graph.x,
        protein_pos=protein_graph.pos,
        ligand_pos=ligand_graph.pos,
        edge_index=edge_index,
        edge_attr=edge_weights,
        num_protein_nodes=protein_graph.num_nodes,
        num_ligand_nodes=ligand_graph.num_nodes
    )
    
    return interface_graph

def test_graph_construction():
    """Test graph construction functions"""
    # Create dummy data for testing
    protein_data = {
        'residues': [
            {
                'chain': 'A',
                'resnum': 1,
                'resname': 'ALA',
                'coords': np.array([0.0, 0.0, 0.0]),
                'atoms': []
            },
            {
                'chain': 'A', 
                'resnum': 2,
                'resname': 'ARG',
                'coords': np.array([3.8, 0.0, 0.0]),
                'atoms': []
            }
        ]
    }
    
    ligand_data = {
        'atoms': [
            {
                'atomic_num': 6,
                'symbol': 'C',
                'coords': np.array([2.0, 0.0, 0.0]),
                'hybridization': 'SP3',
                'formal_charge': 0,
                'is_aromatic': False
            }
        ],
        'bonds': []
    }
    
    print("Testing graph construction...")
    
    # Create graphs
    protein_graph = create_protein_graph(protein_data)
    ligand_graph = create_ligand_graph(ligand_data)
    interface_graph = create_interface_graph(protein_graph, ligand_graph)
    
    print(f"Protein graph: {protein_graph.num_nodes} nodes, {protein_graph.num_edges} edges")
    print(f"Ligand graph: {ligand_graph.num_nodes} nodes, {ligand_graph.num_edges} edges")
    print(f"Interface graph: {interface_graph.edge_index.shape[1]} edges")
    
    return protein_graph, ligand_graph, interface_graph

if __name__ == "__main__":
    test_graph_construction()
