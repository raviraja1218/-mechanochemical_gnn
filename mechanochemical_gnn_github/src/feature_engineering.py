"""Fixed mechanochemical feature engineering"""

import numpy as np
from scipy.spatial import distance_matrix
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class MechanochemicalFeatures:
    """Compute mechanochemical features for protein-ligand interactions"""
    
    def __init__(self):
        # Van der Waals radii (in Angstroms)
        self.vdw_radii = {
            'H': 1.20, 'C': 1.70, 'N': 1.55, 'O': 1.52, 'F': 1.47,
            'P': 1.80, 'S': 1.80, 'Cl': 1.75, 'Br': 1.85, 'I': 1.98
        }
        
        # Hydrogen bond donor/acceptor atoms
        self.hbond_donors = ['N', 'O']
        self.hbond_acceptors = ['N', 'O', 'S']
        
        # Hydrophobicity scale (Kyte-Doolittle)
        self.hydrophobicity = {
            'ALA': 1.8, 'VAL': 4.2, 'LEU': 3.8, 'ILE': 4.5, 'PHE': 2.8,
            'TRP': -0.9, 'MET': 1.9, 'PRO': -1.6, 'GLY': -0.4, 'SER': -0.8,
            'THR': -0.7, 'CYS': 2.5, 'TYR': -1.3, 'ASN': -3.5, 'GLN': -3.5,
            'ASP': -3.5, 'GLU': -3.5, 'LYS': -3.9, 'ARG': -4.5, 'HIS': -3.2
        }
        
        # Electronegativity (Pauling scale)
        self.electronegativity = {
            'H': 2.20, 'C': 2.55, 'N': 3.04, 'O': 3.44, 'F': 3.98,
            'P': 2.19, 'S': 2.58, 'Cl': 3.16, 'Br': 2.96, 'I': 2.66
        }
    
    def extract_all_features(self, protein_data: Dict, ligand_data: Dict) -> Dict:
        """Extract all mechanochemical features - FIXED VERSION"""
        features = {}
        
        # Get coordinates and elements
        protein_atoms = protein_data['atoms']
        ligand_atoms = ligand_data['atoms']
        
        if not protein_atoms or not ligand_atoms:
            # Return empty features if no atoms
            return {
                'vdw': np.zeros((1, 5)),
                'hbond': np.zeros((1, 7)),
                'electrostatic': np.zeros((1, 7)),
                'hydrophobic': np.zeros((1, 7))
            }
        
        protein_coords = np.array([atom['coords'] for atom in protein_atoms])
        ligand_coords = np.array([atom['coords'] for atom in ligand_atoms])
        
        protein_elements = [atom.get('element', 'C') for atom in protein_atoms]
        ligand_elements = [atom.get('symbol', 'C') for atom in ligand_atoms]
        
        # Extract residue names for hydrophobicity
        protein_resnames = [atom.get('resname', 'ALA') for atom in protein_atoms]
        
        # Compute all features
        features['vdw'] = self.compute_vdw_features(protein_coords, ligand_coords, 
                                                   protein_elements, ligand_elements)
        features['hbond'] = self.compute_hbond_features(protein_coords, ligand_coords,
                                                       protein_elements, ligand_elements)
        features['electrostatic'] = self.compute_electrostatic_features(protein_coords, 
                                                                       ligand_coords,
                                                                       protein_elements,
                                                                       ligand_elements)
        features['hydrophobic'] = self.compute_hydrophobic_features(protein_coords,
                                                                   ligand_coords,
                                                                   protein_resnames,
                                                                   ligand_elements)
        
        return features
    
    def compute_vdw_features(self, protein_coords, ligand_coords, 
                           protein_elements, ligand_elements) -> np.ndarray:
        """Compute 5 Van der Waals features - FIXED"""
        if len(protein_coords) == 0 or len(ligand_coords) == 0:
            return np.zeros((1, 5))
        
        # Calculate distances
        distances = distance_matrix(protein_coords, ligand_coords)
        n_interactions = distances.size
        
        # Get VdW radii
        protein_radii = np.array([self.vdw_radii.get(elem, 1.7) for elem in protein_elements])
        ligand_radii = np.array([self.vdw_radii.get(elem, 1.7) for elem in ligand_elements])
        
        # Feature 1: Distance (Å)
        feat1 = distances.flatten()
        
        # Feature 2: Normalized distance (optimal = 3.8 Å)
        optimal = 3.8
        feat2 = distances.flatten() / optimal
        
        # Feature 3: Repulsion proxy
        feat3 = np.exp(-(distances.flatten() ** 2) / 0.5)
        
        # Feature 4: Optimal range indicator
        sigma = 0.5
        feat4 = np.exp(-((distances.flatten() - optimal) ** 2) / (2 * sigma ** 2))
        
        # Feature 5: Contact area
        # We need to broadcast radii correctly
        protein_radii_exp = protein_radii[:, np.newaxis]
        ligand_radii_exp = ligand_radii[np.newaxis, :]
        sum_radii = (protein_radii_exp + ligand_radii_exp)
        feat5 = np.maximum(0, sum_radii.flatten() - distances.flatten())
        
        # Ensure all features have same length
        min_length = min(len(feat1), len(feat2), len(feat3), len(feat4), len(feat5))
        
        # Stack features
        features = np.column_stack([
            feat1[:min_length],
            feat2[:min_length],
            feat3[:min_length],
            feat4[:min_length],
            feat5[:min_length]
        ])
        
        # Limit to reasonable size
        max_samples = 1000
        if len(features) > max_samples:
            features = features[:max_samples]
        
        return features
    
    def compute_hbond_features(self, protein_coords, ligand_coords,
                             protein_elements, ligand_elements) -> np.ndarray:
        """Compute 7 hydrogen bond features - FIXED SHAPE ISSUE"""
        if len(protein_coords) == 0 or len(ligand_coords) == 0:
            return np.zeros((1, 7))
        
        # Calculate distances
        distances = distance_matrix(protein_coords, ligand_coords)
        n_interactions = distances.size
        
        # Feature 1: Is potential H-bond
        protein_is_donor = np.array([e in self.hbond_donors for e in protein_elements])
        ligand_is_acceptor = np.array([e in self.hbond_acceptors for e in ligand_elements])
        
        # Broadcast correctly
        donor_matrix = protein_is_donor[:, np.newaxis]  # [P, 1]
        acceptor_matrix = ligand_is_acceptor[np.newaxis, :]  # [1, L]
        hbond_potential = (donor_matrix & acceptor_matrix).astype(float).flatten()
        
        # Feature 2: Distance quality
        optimal_distance = 2.0
        sigma = 0.3
        distance_quality = np.exp(-((distances.flatten() - optimal_distance) ** 2) / (2 * sigma ** 2))
        
        # Feature 3: Angle quality placeholder
        angle_quality = np.ones(n_interactions) * 0.7
        
        # Feature 4: Donor strength
        donor_strength_arr = np.array([1.0 if e == 'N' else 0.8 if e == 'O' else 0.0 
                                      for e in protein_elements])
        donor_strength = np.repeat(donor_strength_arr[:, np.newaxis], len(ligand_elements), axis=1).flatten()
        
        # Feature 5: Acceptor strength
        acceptor_strength_arr = np.array([1.0 if e == 'O' else 0.8 if e == 'N' else 0.6
                                         for e in ligand_elements])
        acceptor_strength = np.repeat(acceptor_strength_arr[np.newaxis, :], len(protein_elements), axis=0).flatten()
        
        # Feature 6: Polarization effect
        protein_elec = np.array([self.electronegativity.get(e, 2.0) for e in protein_elements])
        ligand_elec = np.array([self.electronegativity.get(e, 2.0) for e in ligand_elements])
        
        protein_elec_exp = np.repeat(protein_elec[:, np.newaxis], len(ligand_elements), axis=1).flatten()
        ligand_elec_exp = np.repeat(ligand_elec[np.newaxis, :], len(protein_elements), axis=0).flatten()
        polarization = np.abs(protein_elec_exp - ligand_elec_exp) / 3.44
        
        # Feature 7: Clustering indicator
        clustering = np.exp(-distances.flatten() / 5.0)
        
        # Ensure all features have same length
        min_length = n_interactions  # All should be n_interactions
        
        # Stack features
        features = np.column_stack([
            hbond_potential[:min_length],
            distance_quality[:min_length],
            angle_quality[:min_length],
            donor_strength[:min_length],
            acceptor_strength[:min_length],
            polarization[:min_length],
            clustering[:min_length]
        ])
        
        # Limit to reasonable size
        max_samples = 1000
        if len(features) > max_samples:
            features = features[:max_samples]
        
        return features
    
    def compute_electrostatic_features(self, protein_coords, ligand_coords,
                                      protein_elements, ligand_elements) -> np.ndarray:
        """Compute 7 electrostatic features - FIXED"""
        if len(protein_coords) == 0 or len(ligand_coords) == 0:
            return np.zeros((1, 7))
        
        distances = distance_matrix(protein_coords, ligand_coords)
        n_interactions = distances.size
        
        # Feature 1: Charge product proxy
        protein_charge = np.array([-0.5 if e == 'O' else 0.5 if e == 'N' else 0.0 
                                  for e in protein_elements])
        ligand_charge = np.array([-0.5 if e == 'O' else 0.5 if e == 'N' else 0.0 
                                 for e in ligand_elements])
        
        protein_charge_exp = np.repeat(protein_charge[:, np.newaxis], len(ligand_elements), axis=1).flatten()
        ligand_charge_exp = np.repeat(ligand_charge[np.newaxis, :], len(protein_elements), axis=0).flatten()
        charge_product = protein_charge_exp * ligand_charge_exp
        
        # Feature 2: Shielded Coulomb potential
        dielectric = 4.0
        epsilon = 1e-6
        coulomb = 332.0 * charge_product / (distances.flatten() * dielectric + epsilon)
        
        # Feature 3: Distance to surface
        surface_dist = np.maximum(0, distances.flatten() - 2.0)
        
        # Feature 4: Burial status
        burial = np.exp(-distances.flatten() / 3.0)
        
        # Feature 5: Salt bridge indicator
        salt_bridge = ((charge_product < -0.1) & (distances.flatten() < 4.0)).astype(float)
        
        # Feature 6: Cation-pi indicator
        ligand_is_aromatic = np.array([1.0 if e == 'C' else 0.0 for e in ligand_elements])
        ligand_aromatic_exp = np.repeat(ligand_is_aromatic[np.newaxis, :], len(protein_elements), axis=0).flatten()
        cation_pi = ligand_aromatic_exp * np.exp(-distances.flatten() / 5.0)
        
        # Feature 7: Solvent accessibility
        solvent_acc = 1.0 - np.exp(-distances.flatten() / 5.0)
        
        # Stack features
        features = np.column_stack([
            charge_product[:n_interactions],
            coulomb[:n_interactions],
            surface_dist[:n_interactions],
            burial[:n_interactions],
            salt_bridge[:n_interactions],
            cation_pi[:n_interactions],
            solvent_acc[:n_interactions]
        ])
        
        # Limit size
        max_samples = 1000
        if len(features) > max_samples:
            features = features[:max_samples]
        
        return features
    
    def compute_hydrophobic_features(self, protein_coords, ligand_coords,
                                    protein_resnames, ligand_elements) -> np.ndarray:
        """Compute 7 hydrophobic features - FIXED"""
        if len(protein_coords) == 0 or len(ligand_coords) == 0:
            return np.zeros((1, 7))
        
        distances = distance_matrix(protein_coords, ligand_coords)
        n_interactions = distances.size
        
        # Feature 1: Protein hydrophobicity
        protein_hydro_arr = np.array([self.hydrophobicity.get(resname, 0.0) 
                                     for resname in protein_resnames])
        protein_hydro = np.repeat(protein_hydro_arr[:, np.newaxis], len(ligand_elements), axis=1).flatten()
        
        # Feature 2: Ligand hydrophobicity
        ligand_hydro_arr = np.array([1.0 if e == 'C' else -0.5 if e in ['O', 'N'] else 0.0 
                                    for e in ligand_elements])
        ligand_hydro = np.repeat(ligand_hydro_arr[np.newaxis, :], len(protein_resnames), axis=0).flatten()
        
        # Feature 3: Joint hydrophobicity
        joint_hydro = protein_hydro * ligand_hydro
        
        # Feature 4: Contact area proxy
        contact_area = np.exp(-distances.flatten() / 3.0)
        
        # Feature 5: Burial fraction
        burial_frac = np.exp(-distances.flatten() / 2.5)
        
        # Feature 6: Pocket depth
        pocket_depth = np.exp(-distances.flatten() / 4.0)
        
        # Feature 7: Water displacement
        water_disp = 1.0 - np.exp(-distances.flatten() / 3.5)
        
        # Stack features
        features = np.column_stack([
            protein_hydro[:n_interactions],
            ligand_hydro[:n_interactions],
            joint_hydro[:n_interactions],
            contact_area[:n_interactions],
            burial_frac[:n_interactions],
            pocket_depth[:n_interactions],
            water_disp[:n_interactions]
        ])
        
        # Limit size
        max_samples = 1000
        if len(features) > max_samples:
            features = features[:max_samples]
        
        return features
    
    def get_feature_names(self) -> Dict[str, List[str]]:
        """Get names of all features for interpretability"""
        return {
            'vdw': [
                'distance_angstrom',
                'normalized_distance',
                'repulsion_proxy',
                'optimal_range_indicator',
                'contact_area'
            ],
            'hbond': [
                'hbond_potential',
                'distance_quality',
                'angle_quality',
                'donor_strength',
                'acceptor_strength',
                'polarization_effect',
                'clustering_indicator'
            ],
            'electrostatic': [
                'charge_product',
                'coulomb_potential',
                'surface_distance',
                'burial_status',
                'salt_bridge_indicator',
                'cation_pi_indicator',
                'solvent_accessibility'
            ],
            'hydrophobic': [
                'protein_hydrophobicity',
                'ligand_hydrophobicity',
                'joint_hydrophobicity',
                'contact_area_proxy',
                'burial_fraction',
                'pocket_depth',
                'water_displacement'
            ]
        }

# Test function
def test_fixed_features():
    """Test the fixed feature engineering"""
    print("Testing FIXED feature engineering...")
    
    # Create realistic dummy data
    protein_data = {
        'atoms': [
            {'coords': np.array([0.0, 0.0, 0.0]), 'element': 'N', 'resname': 'LYS'},
            {'coords': np.array([1.0, 0.0, 0.0]), 'element': 'O', 'resname': 'ASP'},
            {'coords': np.array([2.0, 0.0, 0.0]), 'element': 'C', 'resname': 'ALA'}
        ]
    }
    
    ligand_data = {
        'atoms': [
            {'coords': np.array([3.0, 0.0, 0.0]), 'symbol': 'O'},
            {'coords': np.array([4.0, 0.0, 0.0]), 'symbol': 'C'},
            {'coords': np.array([5.0, 0.0, 0.0]), 'symbol': 'N'}
        ]
    }
    
    fe = MechanochemicalFeatures()
    
    print("Extracting features...")
    features = fe.extract_all_features(protein_data, ligand_data)
    
    print(f"\n✅ Feature extraction successful!")
    print(f"  VdW features: {features['vdw'].shape}")
    print(f"  H-bond features: {features['hbond'].shape}")
    print(f"  Electrostatic features: {features['electrostatic'].shape}")
    print(f"  Hydrophobic features: {features['hydrophobic'].shape}")
    
    # Verify all features have correct dimensions
    assert features['vdw'].shape[1] == 5, f"VdW should have 5 features, got {features['vdw'].shape[1]}"
    assert features['hbond'].shape[1] == 7, f"H-bond should have 7 features, got {features['hbond'].shape[1]}"
    assert features['electrostatic'].shape[1] == 7, f"Electrostatic should have 7 features, got {features['electrostatic'].shape[1]}"
    assert features['hydrophobic'].shape[1] == 7, f"Hydrophobic should have 7 features, got {features['hydrophobic'].shape[1]}"
    
    print("\n✅ All feature dimensions correct!")
    
    return features

if __name__ == "__main__":
    test_fixed_features()
