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

print(f"Loaded graph: {node_features.shape[0]} nodes, {edge_index.shape[1]} edges")

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GCNConv
    import torch.nn.functional as F
    
    data = Data(
        x=node_features,
        edge_index=edge_index,
        num_nodes=node_features.shape[0]
    )
    
    class CrimeGNN(torch.nn.Module):
        def __init__(self, in_channels, hidden_channels, out_channels):
            super().__init__()
            self.conv1 = GCNConv(in_channels, hidden_channels)
            self.conv2 = GCNConv(hidden_channels, hidden_channels)
            self.conv3 = GCNConv(hidden_channels, out_channels)
        
        def forward(self, x, edge_index):
            x = self.conv1(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
            
            x = self.conv2(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
            
            x = self.conv3(x, edge_index)
            return x
    
    model = CrimeGNN(
        in_channels=data.num_node_features,
        hidden_channels=128,
        out_channels=64
    )
    
    model.eval()
    with torch.no_grad():
        embeddings = model(data.x, data.edge_index)
    
    print(f"Forward pass successful: {data.x.shape} -> {embeddings.shape}")
    
except ImportError:
    print("PyTorch Geometric not installed")

