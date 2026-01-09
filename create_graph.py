import pandas as pd
import numpy as np
import torch
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# CONFIGURATION
# ============================================================================

# Random seed for reproducibility
SEED = 42
np.random.seed(SEED)

# Base paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
GRAPH_DIR = DATA_DIR / "graph"

# Input file
INPUT_PARQUET = PROCESSED_DIR / "crimes_sample.parquet"

# Output files
OUTPUT_NODE_FEATURES = GRAPH_DIR / "node_features.pt"
OUTPUT_EDGE_INDEX = GRAPH_DIR / "edge_index.pt"
OUTPUT_METADATA = GRAPH_DIR / "node_metadata.parquet"
OUTPUT_MAPPINGS = GRAPH_DIR / "mappings.json"

# Categorical columns to encode
CATEGORICAL_COLUMNS = [
    'country',
    'crime_type',
    'weapon_class',
    'location_type',
    'source_dataset'
]

# Graph construction parameters
K_NEIGHBORS = 10  # Max neighbors to connect per node within same group
GROUPING_COLUMNS = ['country', 'crime_type', 'weapon_class']  # Grouping for edge construction


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def encode_categories(df):
    print("Encoding categories...")
    
    encoders = {}
    encoded_df = df.copy()
    
    for col in CATEGORICAL_COLUMNS:
        if col not in df.columns:
            print(f"  WARNING: Column '{col}' not found, skipping")
            continue
        
        # Get unique categories (including NaN as a category)
        categories = df[col].fillna('MISSING').unique()
        
        # Create mapping: category -> id
        cat_to_id = {cat: idx for idx, cat in enumerate(sorted(categories))}
        encoders[col] = cat_to_id
        
        # Apply encoding
        encoded_df[f'{col}_id'] = df[col].fillna('MISSING').map(cat_to_id)
    
    return encoded_df, encoders


def build_node_features(df, encoders):
    print("Building features...")
    
    features_list = []
    feature_names = []
    
    # 1. Categorical features (as integers for embedding-friendly format)
    for col in CATEGORICAL_COLUMNS:
        if f'{col}_id' in df.columns:
            features_list.append(df[f'{col}_id'].values.reshape(-1, 1))
            feature_names.append(f'{col}_id')
    
    if 'year' in df.columns:
        year_vals = df['year'].fillna(-1).values  # Fill missing with -1
        
        # Scale year (only for non-missing)
        valid_mask = year_vals != -1
        if valid_mask.sum() > 0:
            year_min = year_vals[valid_mask].min()
            year_max = year_vals[valid_mask].max()
            year_scaled = np.where(valid_mask, 
                                   (year_vals - year_min) / (year_max - year_min + 1e-8),
                                   -1)
        else:
            year_scaled = year_vals
        
        features_list.append(year_scaled.reshape(-1, 1))
        feature_names.append('year_scaled')
        
        # Has year flag
        has_year = (df['year'].notna()).astype(float).values.reshape(-1, 1)
        features_list.append(has_year)
        feature_names.append('has_year')
        
        print(f"  Added year_scaled and has_year")
    
    # 3. Numeric features: month
    if 'month' in df.columns:
        month_vals = df['month'].fillna(-1).values
        
        # Scale month (1-12 -> 0-1)
        month_scaled = np.where(month_vals != -1,
                               (month_vals - 1) / 11.0,
                               -1)
        
        features_list.append(month_scaled.reshape(-1, 1))
        feature_names.append('month_scaled')
        
        # Has month flag
        has_month = (df['month'].notna()).astype(float).values.reshape(-1, 1)
        features_list.append(has_month)
        feature_names.append('has_month')
        
        print(f"  Added month_scaled and has_month")
    
    # 4. Geographic features: latitude, longitude
    if 'latitude' in df.columns and 'longitude' in df.columns:
        lat_vals = df['latitude'].fillna(0).values
        lon_vals = df['longitude'].fillna(0).values
        
        # Has geo flag
        has_geo = ((df['latitude'].notna()) & (df['longitude'].notna())).astype(float).values
        
        # Normalize lat/lon to [-1, 1] for non-missing
        valid_mask = has_geo == 1
        if valid_mask.sum() > 0:
            # Latitude: typically -90 to 90
            lat_normalized = np.where(valid_mask,
                                     np.clip(lat_vals / 90.0, -1, 1),
                                     0)
            # Longitude: typically -180 to 180
            lon_normalized = np.where(valid_mask,
                                     np.clip(lon_vals / 180.0, -1, 1),
                                     0)
        else:
            lat_normalized = np.zeros_like(lat_vals)
            lon_normalized = np.zeros_like(lon_vals)
        
        features_list.append(lat_normalized.reshape(-1, 1))
        features_list.append(lon_normalized.reshape(-1, 1))
        features_list.append(has_geo.reshape(-1, 1))
        
        feature_names.extend(['latitude_normalized', 'longitude_normalized', 'has_geo'])
        print(f"  Added latitude_normalized, longitude_normalized, and has_geo")
    
    # Concatenate all features
    features = np.concatenate(features_list, axis=1).astype(np.float32)
    
    print(f"\nTotal feature dimensions: {features.shape}")
    print(f"Feature names: {feature_names}")
    
    # Convert to torch tensor
    features_tensor = torch.from_numpy(features)
    
    return features_tensor, feature_names


def build_edges(df, encoders, k=10, seed=42):
    """
    Build graph edges using rule-based grouping.
    
    For each group defined by GROUPING_COLUMNS:
    - Connect each node to up to K randomly selected other nodes in the same group
    - Add edges as undirected (both directions)
    
    Args:
        df: pandas DataFrame with encoded columns
        encoders: Dict of category encoders
        k: Max neighbors to connect per node
        seed: Random seed
        
    Returns:
        edge_index: torch.LongTensor [2, E]
        edge_stats: Dict with statistics
    """
    print("\nBuilding graph edges...")
    
    rng = np.random.RandomState(seed)
    
    # Create grouping key
    group_cols = [col for col in GROUPING_COLUMNS if col in df.columns]
    if not group_cols:
        print("  ERROR: No grouping columns found!")
        return torch.zeros((2, 0), dtype=torch.long), {}
    
    print(f"  Grouping by: {group_cols}")
    
    # Create a group identifier for each row
    df['_group_key'] = df[group_cols].fillna('MISSING').astype(str).agg('_'.join, axis=1)
    
    # Group by the key
    groups = df.groupby('_group_key').indices
    
    print(f"  Total groups: {len(groups):,}")
    
    # Build edges
    edges_src = []
    edges_dst = []
    
    groups_with_edges = 0
    total_nodes_in_groups = 0
    
    for group_key, indices in groups.items():
        group_size = len(indices)
        
        if group_size < 2:
            continue
        
        groups_with_edges += 1
        total_nodes_in_groups += group_size
        
        # For each node in group, connect to k random other nodes
        for node_idx in indices:
            # Get other nodes in group
            other_indices = [idx for idx in indices if idx != node_idx]
            
            if not other_indices:
                continue
            
            # Sample up to k neighbors
            num_neighbors = min(k, len(other_indices))
            sampled_neighbors = rng.choice(other_indices, size=num_neighbors, replace=False)
            
            # Add edges (undirected: both directions)
            for neighbor_idx in sampled_neighbors:
                edges_src.append(node_idx)
                edges_dst.append(neighbor_idx)
                
                # Add reverse edge for undirected graph
                edges_src.append(neighbor_idx)
                edges_dst.append(node_idx)
    
    # Remove duplicate edges
    edges = set(zip(edges_src, edges_dst))
    edges_src = [e[0] for e in edges]
    edges_dst = [e[1] for e in edges]
    
    print(f"  Groups with edges: {groups_with_edges:,}")
    print(f"  Nodes in groups with edges: {total_nodes_in_groups:,}")
    print(f"  Total edges (after deduplication): {len(edges_src):,}")
    
    # Create edge_index tensor [2, E]
    if edges_src:
        edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
    
    # Calculate statistics
    num_nodes = len(df)
    num_edges = edge_index.shape[1]
    
    # Count degree for each node
    if num_edges > 0:
        degrees = torch.zeros(num_nodes, dtype=torch.long)
        for node in edge_index[0]:
            degrees[node] += 1
        
        avg_degree = degrees.float().mean().item()
        isolated_nodes = (degrees == 0).sum().item()
    else:
        avg_degree = 0.0
        isolated_nodes = num_nodes
    
    edge_stats = {
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'avg_degree': avg_degree,
        'isolated_nodes': isolated_nodes,
        'groups_with_edges': groups_with_edges
    }
    
    return edge_index, edge_stats


def prepare_metadata(df):
    """
    Prepare metadata dataframe for saving.
    
    Args:
        df: Original dataframe
        
    Returns:
        metadata_df: DataFrame with selected columns
    """
    print("\nPreparing node metadata...")
    
    metadata_cols = [
        'case_id', 'country', 'crime_type', 'weapon_class',
        'location_type', 'year', 'month', 'source_dataset'
    ]
    
    # Keep only columns that exist
    available_cols = [col for col in metadata_cols if col in df.columns]
    metadata_df = df[available_cols].copy()
    
    # Add node index
    metadata_df.insert(0, 'node_idx', range(len(metadata_df)))
    
    print(f"  Metadata columns: {list(metadata_df.columns)}")
    print(f"  Metadata shape: {metadata_df.shape}")
    
    return metadata_df


# ============================================================================
# MAIN PROCESSING
# ============================================================================

def create_graph(input_path, output_dir):
    print(f"\nCreating graph from {input_path.name}")
    print(f"Seed: {SEED}, K neighbors: {K_NEIGHBORS}")
    
    if not input_path.exists():
        print(f"ERROR: Input file not found: {input_path}")
        return
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading data...")
    df = pd.read_parquet(input_path)
    print(f"Loaded {len(df):,} rows")
    
    df_encoded, encoders = encode_categories(df)
    
    # Build node features
    node_features, feature_names = build_node_features(df_encoded, encoders)
    
    # Build edges
    edge_index, edge_stats = build_edges(df_encoded, encoders, k=K_NEIGHBORS, seed=SEED)
    
    # Prepare metadata
    metadata_df = prepare_metadata(df)
    
    # Print summary statistics
    print("\n" + "="*80)
    print("GRAPH STATISTICS")
    print("="*80)
    print(f"\nGraph: {edge_stats['num_nodes']:,} nodes, {edge_stats['num_edges']:,} edges, avg degree {edge_stats['avg_degree']:.2f}")
    
    print("Saving outputs...")
    torch.save(node_features, OUTPUT_NODE_FEATURES)
    torch.save(edge_index, OUTPUT_EDGE_INDEX)
    metadata_df.to_parquet(OUTPUT_METADATA, index=False)
    
    mappings_data = {
        'encoders': encoders,
        'feature_names': feature_names,
        'categorical_columns': CATEGORICAL_COLUMNS,
        'grouping_columns': GROUPING_COLUMNS,
        'k_neighbors': K_NEIGHBORS,
        'seed': SEED,
        'graph_stats': edge_stats
    }
    with open(OUTPUT_MAPPINGS, 'w') as f:
        json.dump(mappings_data, f, indent=2, default=int)
    
    print("Graph construction complete\n")


def main():
    create_graph(INPUT_PARQUET, GRAPH_DIR)


if __name__ == "__main__":
    main()
