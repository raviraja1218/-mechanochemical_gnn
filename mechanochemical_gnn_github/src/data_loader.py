"""PDBbind data loader for protein-ligand complexes - FIXED VERSION"""

import os
from pathlib import Path
from typing import Optional, Dict, Tuple, Any
import numpy as np
from prody import parsePDB
from rdkit import Chem
from rdkit.Chem import AllChem
import warnings
warnings.filterwarnings('ignore')

class PDBbindLoader:
    """Load PDBbind protein-ligand complexes - FIXED for uppercase directories"""
    
    def __init__(self, base_path: Path):
        self.base_path = Path(base_path)
        print(f"Loader initialized with base path: {self.base_path}")
        
    def get_complex_path(self, pdb_id: str) -> Optional[Path]:
        """Get path to complex directory - FIXED to handle uppercase/lowercase"""
        # PDBbind stores complexes in UPPERCASE 4-character IDs
        pdb_id_upper = pdb_id.upper().strip()
        complex_path = self.base_path / pdb_id_upper
        
        print(f"Looking for complex: {pdb_id} -> trying {complex_path}")
        
        if complex_path.exists():
            print(f"  Found at: {complex_path}")
            return complex_path
        else:
            # Try lowercase just in case
            complex_path = self.base_path / pdb_id.lower().strip()
            if complex_path.exists():
                print(f"  Found at (lowercase): {complex_path}")
                return complex_path
        
        print(f"  Not found: {complex_path}")
        return None
    
    def load_protein(self, pdb_id: str) -> Optional[Dict]:
        """Load protein structure from PDB file"""
        complex_path = self.get_complex_path(pdb_id)
        if complex_path is None:
            print(f"ERROR: Complex directory not found: {pdb_id}")
            return None
        
        # Look for protein PDB file - try multiple naming patterns
        pdb_files = []
        
        # Pattern 1: {pdb_id}_protein.pdb
        pdb_files = list(complex_path.glob(f"{pdb_id.upper()}_protein.pdb"))
        
        # Pattern 2: {pdb_id}.pdb (protein only)
        if not pdb_files:
            pdb_files = list(complex_path.glob(f"{pdb_id.upper()}.pdb"))
        
        # Pattern 3: any .pdb file
        if not pdb_files:
            pdb_files = list(complex_path.glob("*.pdb"))
        
        # Pattern 4: any file with "protein" in name
        if not pdb_files:
            pdb_files = list(complex_path.glob("*protein*"))
        
        if not pdb_files:
            print(f"ERROR: No PDB file found for {pdb_id} in {complex_path}")
            print(f"  Available files: {list(complex_path.glob('*'))}")
            return None
        
        pdb_file = pdb_files[0]
        print(f"  Loading protein from: {pdb_file.name}")
        
        try:
            # Parse PDB file using ProDy
            structure = parsePDB(str(pdb_file))
            
            if structure is None:
                print(f"ERROR: Failed to parse PDB file: {pdb_file}")
                return None
            
            # Extract residue information
            residues = []
            for chain in structure.iterChains():
                for residue in chain.iterResidues():
                    # Get CA atom for coordinates
                    ca_atom = residue.select('name CA')
                    if ca_atom is not None:
                        residues.append({
                            'chain': chain.getChid(),
                            'resnum': residue.getResnum(),
                            'resname': residue.getResname(),
                            'coords': ca_atom.getCoords()[0],  # CA coordinates
                            'atoms': [(a.getName(), a.getCoords()) for a in residue.iterAtoms()]
                        })
            
            # Extract all atoms for feature calculation
            atoms = []
            for atom in structure.iterAtoms():
                atoms.append({
                    'name': atom.getName(),
                    'element': atom.getElement(),
                    'coords': atom.getCoords(),
                    'resname': atom.getResname(),
                    'chain': atom.getChid(),
                    'resnum': atom.getResnum()
                })
            
            print(f"  Success: {len(residues)} residues, {len(atoms)} atoms")
            
            return {
                'pdb_id': pdb_id,
                'pdb_file': str(pdb_file),
                'residues': residues,
                'atoms': atoms,
                'num_residues': len(residues),
                'num_atoms': len(atoms)
            }
            
        except Exception as e:
            print(f"ERROR loading protein {pdb_id}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def load_ligand(self, pdb_id: str) -> Optional[Dict]:
        """Load ligand structure from MOL2/SDF file"""
        complex_path = self.get_complex_path(pdb_id)
        if complex_path is None:
            print(f"ERROR: Complex directory not found: {pdb_id}")
            return None
        
        # Look for ligand files - try multiple naming patterns
        ligand_file = None
        file_type = None
        
        # List all files for debugging
        all_files = list(complex_path.glob("*"))
        print(f"  Available files in {complex_path}:")
        for f in all_files[:10]:  # Show first 10
            print(f"    - {f.name}")
        
        # Try different patterns
        patterns = [
            (f"{pdb_id.upper()}_ligand.mol2", 'mol2'),
            (f"{pdb_id.upper()}_ligand.sdf", 'sdf'),
            ("*_ligand.mol2", 'mol2'),
            ("*_ligand.sdf", 'sdf'),
            ("*ligand*.mol2", 'mol2'),
            ("*ligand*.sdf", 'sdf'),
            ("*.mol2", 'mol2'),
            ("*.sdf", 'sdf'),
            ("*.mol", 'mol')
        ]
        
        for pattern, ftype in patterns:
            files = list(complex_path.glob(pattern))
            if files:
                ligand_file = files[0]
                file_type = ftype
                print(f"  Found ligand: {ligand_file.name} (type: {file_type})")
                break
        
        if ligand_file is None:
            print(f"ERROR: No ligand file found for {pdb_id}")
            return None
        
        try:
            # Load using RDKit
            print(f"  Loading ligand with RDKit...")
            if file_type == 'mol2':
                mol = Chem.MolFromMol2File(str(ligand_file))
            elif file_type == 'sdf':
                suppl = Chem.SDMolSupplier(str(ligand_file))
                mol = next(suppl)
            elif file_type == 'mol':
                mol = Chem.MolFromMolFile(str(ligand_file))
            else:
                print(f"ERROR: Unknown file type: {file_type}")
                return None
            
            if mol is None:
                print(f"ERROR: Failed to parse ligand file: {ligand_file}")
                return None
            
            print(f"  RDKit molecule created successfully")
            
            # Add hydrogens and generate 3D coordinates if needed
            try:
                mol = Chem.AddHs(mol)
                AllChem.EmbedMolecule(mol, randomSeed=42)
                AllChem.MMFFOptimizeMolecule(mol)
                print(f"  3D coordinates generated")
            except:
                print(f"  Warning: Could not generate 3D coordinates, using existing")
            
            # Extract atom information
            atoms = []
            if mol.GetNumConformers() > 0:
                conf = mol.GetConformer()
                for i, atom in enumerate(mol.GetAtoms()):
                    pos = conf.GetAtomPosition(i)
                    atoms.append({
                        'atomic_num': atom.GetAtomicNum(),
                        'symbol': atom.GetSymbol(),
                        'coords': np.array([pos.x, pos.y, pos.z]),
                        'hybridization': atom.GetHybridization().name,
                        'formal_charge': atom.GetFormalCharge(),
                        'is_aromatic': atom.GetIsAromatic()
                    })
            else:
                print(f"  Warning: No 3D coordinates in ligand")
                # Create dummy coordinates
                for i, atom in enumerate(mol.GetAtoms()):
                    atoms.append({
                        'atomic_num': atom.GetAtomicNum(),
                        'symbol': atom.GetSymbol(),
                        'coords': np.array([0.0, 0.0, float(i)]),  # Place along z-axis
                        'hybridization': atom.GetHybridization().name,
                        'formal_charge': atom.GetFormalCharge(),
                        'is_aromatic': atom.GetIsAromatic()
                    })
            
            # Extract bond information
            bonds = []
            for bond in mol.GetBonds():
                bonds.append({
                    'begin_atom_idx': bond.GetBeginAtomIdx(),
                    'end_atom_idx': bond.GetEndAtomIdx(),
                    'bond_type': bond.GetBondType().name
                })
            
            print(f"  Success: {len(atoms)} atoms, {len(bonds)} bonds")
            
            return {
                'pdb_id': pdb_id,
                'ligand_file': str(ligand_file),
                'file_type': file_type,
                'atoms': atoms,
                'bonds': bonds,
                'num_atoms': len(atoms),
                'num_bonds': len(bonds),
                'rdkit_mol': mol  # Keep RDKit molecule for features
            }
            
        except Exception as e:
            print(f"ERROR loading ligand {pdb_id}: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def load_complex(self, pdb_id: str) -> Optional[Tuple[Dict, Dict]]:
        """Load both protein and ligand"""
        protein = self.load_protein(pdb_id)
        ligand = self.load_ligand(pdb_id)
        
        if protein is None or ligand is None:
            return None
        
        return protein, ligand

if __name__ == "__main__":
    # Test the loader
    loader = PDBbindLoader(Path("data/raw/PDBbind/refined-set"))
    
    # Test with known complexes
    test_ids = ["10gs", "184l", "185l", "1a4k", "6upj"]
    
    for test_id in test_ids:
        print(f"\n{'='*60}")
        print(f"Testing {test_id}...")
        print(f"{'='*60}")
        
        protein_data = loader.load_protein(test_id)
        ligand_data = loader.load_ligand(test_id)
        
        if protein_data:
            print(f"✓ Protein loaded: {protein_data['num_residues']} residues")
        else:
            print(f"✗ Failed to load protein")
        
        if ligand_data:
            print(f"✓ Ligand loaded: {ligand_data['num_atoms']} atoms")
        else:
            print(f"✗ Failed to load ligand")
