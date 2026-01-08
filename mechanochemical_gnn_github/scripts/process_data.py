#!/usr/bin/env python3
"""Process PDBbind complexes into graphs with mechanochemical features"""

import os
import sys
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
from torch_geometric.data import Data

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

try:
    from data_loader import PDBbindLoader
    from graph_utils import create_protein_graph, create_ligand_graph, create_interface_graph
    from feature_engineering import MechanochemicalFeatures
    FEATURES_AVAILABLE = True
except ImportError as e:
    print(f"Warning: Some modules not available: {e}")
    print("Will process graphs without features for now.")
    FEATURES_AVAILABLE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('outputs/logs/processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def setup_directories():
    """Create necessary directories"""
    dirs = [
        "outputs/figures/exploration",
        "outputs/tables",
        "outputs/logs",
        "data/processed/graphs",
        "data/processed/features",
        "data/splits"
    ]
    
    for dir_path in dirs:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {dir_path}")

def get_complex_ids(base_path, num_samples=None):
    """Get list of complex IDs from directory structure"""
    refined_path = base_path / "refined-set"
    
    if not refined_path.exists():
        logger.error(f"Refined set not found at {refined_path}")
        return []
    
    # Get all directory names (excluding 'index' if it exists)
    complex_dirs = []
    for item in refined_path.iterdir():
        if item.is_dir() and item.name != 'index':
            complex_dirs.append(item.name.lower())
    
    logger.info(f"Found {len(complex_dirs)} complex directories")
    
    # Limit samples if requested
    if num_samples and num_samples < len(complex_dirs):
        complex_dirs = complex_dirs[:num_samples]
    
    return complex_dirs

def process_complex(pdb_id, base_path, save_dir, feature_extractor=None):
    """Process a single protein-ligand complex"""
    try:
        loader = PDBbindLoader(base_path)
        
        # Load complex
        protein_data = loader.load_protein(pdb_id)
        ligand_data = loader.load_ligand(pdb_id)
        
        if protein_data is None or ligand_data is None:
            logger.warning(f"Skipping {pdb_id}: Could not load protein or ligand")
            return None
        
        # Create graphs
        protein_graph = create_protein_graph(protein_data)
        ligand_graph = create_ligand_graph(ligand_data)
        
        if protein_graph.num_nodes == 0 or ligand_graph.num_nodes == 0:
            logger.warning(f"Skipping {pdb_id}: Empty graphs")
            return None
        
        interface_graph = create_interface_graph(protein_graph, ligand_graph)
        
        # Add mechanochemical features if available
        if feature_extractor is not None and FEATURES_AVAILABLE:
            try:
                features = feature_extractor.extract_all_features(protein_data, ligand_data)
                interface_graph.vdw_features = torch.tensor(features['vdw'], dtype=torch.float32)
                interface_graph.hbond_features = torch.tensor(features['hbond'], dtype=torch.float32)
                interface_graph.electrostatic_features = torch.tensor(features['electrostatic'], dtype=torch.float32)
                interface_graph.hydrophobic_features = torch.tensor(features['hydrophobic'], dtype=torch.float32)
            except Exception as e:
                logger.warning(f"Could not extract features for {pdb_id}: {e}")
        
        # Save graph
        save_path = save_dir / f"{pdb_id}_graph.pt"
        torch.save(interface_graph, save_path)
        
        # Return metadata
        metadata = {
            'pdb_id': pdb_id,
            'protein_nodes': protein_graph.num_nodes,
            'protein_edges': protein_graph.num_edges,
            'ligand_nodes': ligand_graph.num_nodes,
            'ligand_edges': ligand_graph.num_edges,
            'interface_edges': interface_graph.edge_index.shape[1] if hasattr(interface_graph, 'edge_index') else 0,
            'success': True
        }
        
        logger.debug(f"Processed {pdb_id}: {protein_graph.num_nodes}P/{ligand_graph.num_nodes}L")
        return metadata
        
    except Exception as e:
        logger.error(f"Error processing {pdb_id}: {str(e)}")
        import traceback
        traceback.print_exc()
        return {
            'pdb_id': pdb_id,
            'error': str(e),
            'success': False
        }

def main():
    parser = argparse.ArgumentParser(description="Process PDBbind complexes")
    parser.add_argument("--num_samples", type=int, default=10, help="Number of complexes to process")
    parser.add_argument("--test", action="store_true", help="Test mode (process first N)")
    parser.add_argument("--features", action="store_true", help="Extract mechanochemical features")
    parser.add_argument("--full", action="store_true", help="Process full dataset")
    parser.add_argument("--parallel", action="store_true", help="Use parallel processing")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of worker processes")
    
    args = parser.parse_args()
    
    # Setup directories
    setup_directories()
    logger.info("Starting PDBbind data processing")
    logger.info(f"Arguments: {vars(args)}")
    
    # Get complex IDs
    base_path = Path("data/raw/PDBbind")
    complex_ids = get_complex_ids(base_path, args.num_samples if args.test else None)
    
    if not complex_ids:
        logger.error("No complex IDs found!")
        sys.exit(1)
    
    logger.info(f"Processing {len(complex_ids)} complexes")
    
    # Initialize feature extractor if requested
    feature_extractor = None
    if args.features and FEATURES_AVAILABLE:
        feature_extractor = MechanochemicalFeatures()
        logger.info("Mechanochemical feature extraction enabled")
    
    # Process complexes
    save_dir = Path("data/processed/graphs")
    metadata_list = []
    
    logger.info(f"Starting processing of {len(complex_ids)} complexes...")
    
    for pdb_id in tqdm(complex_ids, desc="Processing complexes"):
        metadata = process_complex(pdb_id, base_path, save_dir, feature_extractor)
        if metadata:
            metadata_list.append(metadata)
    
    # Save processing metadata
    if metadata_list:
        metadata_df = pd.DataFrame(metadata_list)
        metadata_path = Path("outputs/tables/processing_metadata.csv")
        metadata_df.to_csv(metadata_path, index=False)
        logger.info(f"Metadata saved to: {metadata_path}")
        
        # Calculate statistics
        successful = metadata_df['success'].sum() if 'success' in metadata_df.columns else 0
        logger.info(f"Processing complete: {successful}/{len(complex_ids)} successful")
        
        if successful > 0:
            stats = {
                'total_processed': len(complex_ids),
                'successful': successful,
                'success_rate': successful / len(complex_ids) * 100,
                'avg_protein_nodes': metadata_df['protein_nodes'].mean() if 'protein_nodes' in metadata_df.columns else 0,
                'avg_ligand_nodes': metadata_df['ligand_nodes'].mean() if 'ligand_nodes' in metadata_df.columns else 0,
                'avg_interface_edges': metadata_df['interface_edges'].mean() if 'interface_edges' in metadata_df.columns else 0,
            }
            
            stats_df = pd.DataFrame([stats])
            stats_path = Path("outputs/tables/processing_statistics.csv")
            stats_df.to_csv(stats_path, index=False)
            
            logger.info(f"Statistics saved to: {stats_path}")
            print("\n📊 PROCESSING STATISTICS:")
            for key, value in stats.items():
                print(f"  {key}: {value}")
    
    logger.info("Data processing completed!")

if __name__ == "__main__":
    main()
