#!/usr/bin/env python3
"""
Extract real binding affinities from PDBbind metadata
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

def parse_pdbbind_affinity(index_path):
    """Parse PDBbind index file to get real binding affinities"""
    
    complexes = []
    with open(index_path, 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
                
            parts = line.strip().split()
            if len(parts) >= 5:
                pdb_id = parts[0].lower()
                resolution = parts[1]
                year = parts[2]
                affinity_type = parts[-2]
                affinity_value = parts[-1]
                
                try:
                    # Convert to pKd properly
                    value = float(affinity_value)
                    
                    if affinity_type == 'Kd':
                        # Kd in M, pKd = -log10(Kd)
                        pkd = -np.log10(value)
                    elif affinity_type == 'Ki':
                        # Ki in M, pKd = -log10(Ki)
                        pkd = -np.log10(value)
                    elif affinity_type == 'IC50':
                        # IC50 in M, approximate as pKd = -log10(IC50)
                        pkd = -np.log10(value)
                    else:
                        continue
                    
                    # Filter reasonable range (pKd 3-13)
                    if 3 <= pkd <= 13:
                        complexes.append({
                            'pdb_id': pdb_id,
                            'resolution': float(resolution) if resolution != 'NA' else None,
                            'affinity_type': affinity_type,
                            'affinity_value': value,
                            'pKd': pkd
                        })
                        
                except (ValueError, TypeError):
                    continue
    
    return pd.DataFrame(complexes)

def main():
    base_path = Path("data/raw/PDBbind/refined-set")
    index_file = base_path / "index" / "INDEX_refined_data.2020"
    
    print("Extracting real PDBbind affinities...")
    
    if not index_file.exists():
        print(f"Error: Index file not found at {index_file}")
        return
    
    # Parse affinities
    df = parse_pdbbind_affinity(index_file)
    
    print(f"Found {len(df)} complexes with valid affinities")
    print(f"Affinity range: {df['pKd'].min():.2f} to {df['pKd'].max():.2f}")
    print(f"Mean pKd: {df['pKd'].mean():.2f} ± {df['pKd'].std():.2f}")
    
    # Save to CSV
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    
    csv_path = output_dir / "real_affinities.csv"
    df.to_csv(csv_path, index=False)
    
    # Also save as JSON for easy loading
    json_path = output_dir / "real_affinities.json"
    aff_dict = dict(zip(df['pdb_id'], df['pKd']))
    with open(json_path, 'w') as f:
        json.dump(aff_dict, f)
    
    print(f"\n✓ Saved to:")
    print(f"  {csv_path}")
    print(f"  {json_path}")
    
    # Show sample
    print("\nSample affinities:")
    for i, (pdb_id, pkd) in enumerate(list(aff_dict.items())[:5]):
        print(f"  {pdb_id}: pKd = {pkd:.2f}")

if __name__ == "__main__":
    main()
