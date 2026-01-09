import torch
import pandas as pd
import json
from pathlib import Path

GRAPH_DIR = Path("data/graph")

node_features = torch.load(GRAPH_DIR / "node_features.pt")
edge_index = torch.load(GRAPH_DIR / "edge_index.pt")
metadata = pd.read_parquet(GRAPH_DIR / "node_metadata.parquet")

with open(GRAPH_DIR / "mappings.json", 'r') as f:
    mappings = json.load(f)

print(f"\nNode features: {node_features.shape}, dtype: {node_features.dtype}")
print(f"Edge index: {edge_index.shape}, dtype: {edge_index.dtype}")
print(f"Metadata: {metadata.shape}")
print(f"\nCategories:")
for cat, mapping in mappings['encoders'].items():
    print(f"  {cat}: {len(mapping)} unique values")

print(f"\nGraph stats:")
for key, value in mappings['graph_stats'].items():
    print(f"  {key}: {value}")

node_id = 0
edges_from_0 = edge_index[:, edge_index[0] == node_id]
print(f"\nExample node {node_id}: {metadata.iloc[node_id]['case_id']}")
print(f"  Neighbors: {edges_from_0.shape[1]}")

