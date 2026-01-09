import torch
import torch.nn.functional as F
from torch.nn import Linear
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
import time
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import SAGEConv
    from torch_geometric.utils import negative_sampling
    try:
        from torch_geometric.loader import NeighborLoader
        USE_NEIGHBOR_LOADER = True
    except:
        USE_NEIGHBOR_LOADER = False
except ImportError:
    print("ERROR: PyTorch Geometric not installed!")
    exit(1)


# ============================================================================
# CONFIGURATION
# ============================================================================

# Random seed for reproducibility
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(SEED)

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
GRAPH_DIR = DATA_DIR / "graph"
MODELS_DIR = DATA_DIR / "models"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

INPUT_NODE_FEATURES = GRAPH_DIR / "node_features.pt"
INPUT_EDGE_INDEX = GRAPH_DIR / "edge_index.pt"
INPUT_METADATA = GRAPH_DIR / "node_metadata.parquet"

OUTPUT_MODEL = MODELS_DIR / "graphsage_linkpred.pt"
OUTPUT_EMBEDDINGS_PT = EMBEDDINGS_DIR / "node_embeddings.pt"
OUTPUT_EMBEDDINGS_NPY = EMBEDDINGS_DIR / "node_embeddings.npy"

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Model hyperparameters
HIDDEN_DIM = 128
NUM_LAYERS = 2
DROPOUT = 0.2

# Training hyperparameters
BATCH_SIZE = 2048
NUM_NEIGHBORS = [15, 10]  # For 2-layer model
LEARNING_RATE = 0.01
WEIGHT_DECAY = 1e-4
NUM_EPOCHS = 5
NEGATIVE_SAMPLE_RATIO = 1.0  # Number of negative samples per positive edge

# Logging
PRINT_EVERY = 50  # Print loss every N batches


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data():
    print("Loading graph data...")
    
    if not INPUT_NODE_FEATURES.exists():
        raise FileNotFoundError(f"Node features not found: {INPUT_NODE_FEATURES}")
    if not INPUT_EDGE_INDEX.exists():
        raise FileNotFoundError(f"Edge index not found: {INPUT_EDGE_INDEX}")
    if not INPUT_METADATA.exists():
        raise FileNotFoundError(f"Metadata not found: {INPUT_METADATA}")
    
    node_features = torch.load(INPUT_NODE_FEATURES)
    edge_index = torch.load(INPUT_EDGE_INDEX)
    metadata = pd.read_parquet(INPUT_METADATA)
    
    data = Data(
        x=node_features,
        edge_index=edge_index,
        num_nodes=node_features.shape[0]
    )
    
    print(f"Loaded: {data.num_nodes:,} nodes, {data.num_edges:,} edges")
    
    return data, metadata


class GraphSAGE(torch.nn.Module):
    
    def __init__(self, in_channels, hidden_channels, num_layers=2, dropout=0.2):
        super().__init__()
        
        self.num_layers = num_layers
        self.dropout = dropout
        
        self.convs = torch.nn.ModuleList()
        
        # First layer
        self.convs.append(SAGEConv(in_channels, hidden_channels))
        
        # Additional layers
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv(hidden_channels, hidden_channels))
    
    def forward(self, x, edge_index):
        """
        Forward pass.
        
        Args:
            x: Node features [N, F]
            edge_index: Edge connectivity [2, E]
            
        Returns:
            Node embeddings [N, hidden_channels]
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            
            # Apply ReLU and dropout except for last layer
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        
        return x
    
    def encode(self, x, edge_index):
        """Alias for forward pass."""
        return self.forward(x, edge_index)


def dot_product_decode(z, edge_index):
    """
    Decode edge scores using dot product of node embeddings.
    
    Args:
        z: Node embeddings [N, D]
        edge_index: Edge indices [2, E]
        
    Returns:
        Edge scores [E]
    """
    # Get embeddings for source and target nodes
    z_src = z[edge_index[0]]  # [E, D]
    z_dst = z[edge_index[1]]  # [E, D]
    
    # Dot product and sigmoid
    scores = (z_src * z_dst).sum(dim=1)  # [E]
    
    return scores


# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, data, optimizer, device, batch_size=2048, epoch_num=1):
    """
    Train for one epoch using link prediction with mini-batching.
    
    Args:
        model: GraphSAGE model
        data: PyG Data object
        optimizer: Optimizer
        device: Device to use
        batch_size: Number of edges to sample per batch
        epoch_num: Current epoch number (for display)
        
    Returns:
        Average loss for the epoch
    """
    model.train()
    
    total_loss = 0
    num_batches = 0
    
    # Get total number of edges
    num_edges = data.edge_index.size(1)
    num_batches_total = (num_edges + batch_size - 1) // batch_size
    
    # Shuffle edge indices
    perm = torch.randperm(num_edges)
    
    # Create progress bar
    pbar = tqdm(range(num_batches_total), 
                desc=f"Epoch {epoch_num}",
                unit="batch",
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] Loss: {postfix}')
    
    for batch_idx in pbar:
        optimizer.zero_grad()
        
        # Get batch of edge indices
        start_idx = batch_idx * batch_size
        end_idx = min((batch_idx + 1) * batch_size, num_edges)
        batch_perm = perm[start_idx:end_idx]
        
        # Sample positive edges
        pos_edge_index = data.edge_index[:, batch_perm]
        
        # Get node embeddings for the entire graph (full-batch node embedding)
        z = model(data.x, data.edge_index)
        
        # Negative sampling
        neg_edge_index = negative_sampling(
            edge_index=data.edge_index,
            num_nodes=data.num_nodes,
            num_neg_samples=pos_edge_index.size(1)
        )
        
        # Compute scores for positive and negative edges
        pos_scores = dot_product_decode(z, pos_edge_index)
        neg_scores = dot_product_decode(z, neg_edge_index)
        
        # Labels (1 for positive, 0 for negative)
        pos_labels = torch.ones(pos_scores.size(0), device=device)
        neg_labels = torch.zeros(neg_scores.size(0), device=device)
        
        # Combine scores and labels
        scores = torch.cat([pos_scores, neg_scores])
        labels = torch.cat([pos_labels, neg_labels])
        
        # Binary cross-entropy loss
        loss = F.binary_cross_entropy_with_logits(scores, labels)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        # Update progress bar with current loss
        pbar.set_postfix_str(f"{loss.item():.4f}")
    
    return total_loss / num_batches


def train_model(model, data, device, num_epochs=5):
    """
    Train GraphSAGE model using link prediction.
    
    Args:
        model: GraphSAGE model
        data: PyG Data object
        device: Device to use
        num_epochs: Number of training epochs
        
    Returns:
        Trained model
    """
    print("\n" + "="*80)
    print("TRAINING GRAPHSAGE MODEL")
    print("="*80)
    
    # Move data to device
    data = data.to(device)
    model = model.to(device)
    
    print(f"\nUsing full-batch training (graph fits in memory)")
    print(f"  Nodes: {data.num_nodes:,}")
    print(f"  Edges: {data.num_edges:,}")
    
    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    
    # Training loop
    print(f"\nTraining for {num_epochs} epochs...")
    print(f"Device: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    print()  # Empty line before progress bars
    
    epoch_times = []
    
    for epoch in range(1, num_epochs + 1):
        epoch_start_time = time.time()
        
        epoch_loss = train_epoch(model, data, optimizer, device, 
                                batch_size=BATCH_SIZE, epoch_num=epoch)
        
        epoch_time = time.time() - epoch_start_time
        epoch_times.append(epoch_time)
        
        # Print epoch summary
        print(f"  Epoch {epoch}/{num_epochs} complete - "
              f"Avg Loss: {epoch_loss:.4f}, "
              f"Time: {epoch_time:.1f}s")
        
        if torch.cuda.is_available():
            memory_allocated = torch.cuda.memory_allocated(0) / 1e9
            memory_reserved = torch.cuda.memory_reserved(0) / 1e9
            print(f"  GPU Memory: {memory_allocated:.2f} GB allocated, "
                  f"{memory_reserved:.2f} GB reserved")
        
        # Estimate remaining time
        if epoch < num_epochs:
            avg_epoch_time = sum(epoch_times) / len(epoch_times)
            remaining_epochs = num_epochs - epoch
            estimated_time = avg_epoch_time * remaining_epochs
            print(f"  Estimated time remaining: {estimated_time:.1f}s "
                  f"({estimated_time/60:.1f} minutes)")
        
        print()  # Empty line between epochs
    
    total_training_time = sum(epoch_times)
    print(f"Total training time: {total_training_time:.1f}s ({total_training_time/60:.1f} minutes)")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    
    return model


# ============================================================================
# EMBEDDING GENERATION
# ============================================================================

@torch.no_grad()
def embed_all_nodes(model, data, device):
    """
    Generate embeddings for all nodes.
    
    Args:
        model: Trained GraphSAGE model
        data: PyG Data object
        device: Device to use
        
    Returns:
        Node embeddings [N, hidden_dim]
    """
    print("\n" + "="*80)
    print("GENERATING NODE EMBEDDINGS")
    print("="*80)
    
    model.eval()
    
    # Move data to device
    data = data.to(device)
    
    print(f"\nGenerating embeddings for {data.num_nodes:,} nodes...")
    
    # Get embeddings for all nodes (full-batch inference)
    embeddings = model(data.x, data.edge_index)
    
    # Move to CPU for saving
    embeddings = embeddings.cpu()
    
    print(f"\n✓ Generated embeddings for {embeddings.shape[0]:,} nodes")
    print(f"  Embedding dimension: {embeddings.shape[1]}")
    print(f"  Embedding dtype: {embeddings.dtype}")
    
    return embeddings


# ============================================================================
# SANITY CHECK
# ============================================================================

def sanity_check_embeddings(embeddings, metadata, k=5, num_samples=3):
    """
    Sanity check embeddings by finding nearest neighbors.
    
    Args:
        embeddings: Node embeddings [N, D]
        metadata: DataFrame with node metadata
        k: Number of nearest neighbors to find
        num_samples: Number of random nodes to sample
    """
    print("\n" + "="*80)
    print("SANITY CHECK: NEAREST NEIGHBORS")
    print("="*80)
    
    # Normalize embeddings for cosine similarity
    embeddings_norm = F.normalize(embeddings, p=2, dim=1)
    
    # Sample random nodes
    num_nodes = embeddings.shape[0]
    sample_indices = np.random.choice(num_nodes, size=num_samples, replace=False)
    
    print(f"\nFinding {k} nearest neighbors for {num_samples} random nodes...\n")
    
    for sample_idx in sample_indices:
        # Get embedding for sample node
        query_emb = embeddings_norm[sample_idx:sample_idx+1]  # [1, D]
        
        # Compute cosine similarity with all nodes
        similarities = torch.mm(query_emb, embeddings_norm.t()).squeeze()  # [N]
        
        # Get top-k neighbors (including self)
        top_k_values, top_k_indices = torch.topk(similarities, k=k+1)
        
        # Print results
        query_info = metadata.iloc[sample_idx]
        print(f"Query Node {sample_idx}:")
        print(f"  Case ID: {query_info['case_id']}")
        print(f"  Country: {query_info['country']}")
        print(f"  Crime Type: {query_info['crime_type']}")
        print(f"  Weapon: {query_info['weapon_class']}")
        
        print(f"\n  Top {k} Nearest Neighbors:")
        for rank, (idx, sim) in enumerate(zip(top_k_indices[1:k+1], top_k_values[1:k+1]), 1):
            neighbor_info = metadata.iloc[idx.item()]
            print(f"    {rank}. Node {idx.item()} (similarity: {sim.item():.4f})")
            print(f"       Case ID: {neighbor_info['case_id']}")
            print(f"       Country: {neighbor_info['country']}")
            print(f"       Crime Type: {neighbor_info['crime_type']}")
            print(f"       Weapon: {neighbor_info['weapon_class']}")
        
        print()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print(f"\nGraphSAGE training - Device: {DEVICE}, Seed: {SEED}")
    
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS_DIR.mkdir(parents=True, exist_ok=True)
    
    data, metadata = load_data()
    
    model = GraphSAGE(
        in_channels=data.num_node_features,
        hidden_channels=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    )
    
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {num_params:,} parameters")
    
    model = train_model(model, data, DEVICE, num_epochs=NUM_EPOCHS)
    
    print("\nSaving model...")
    torch.save({
        'model_state_dict': model.state_dict(),
        'hidden_dim': HIDDEN_DIM,
        'num_layers': NUM_LAYERS,
        'dropout': DROPOUT,
        'in_channels': data.num_node_features,
    }, OUTPUT_MODEL)
    
    embeddings = embed_all_nodes(model, data, DEVICE)
    
    print("Saving embeddings...")
    torch.save(embeddings, OUTPUT_EMBEDDINGS_PT)
    np.save(OUTPUT_EMBEDDINGS_NPY, embeddings.numpy())
    
    sanity_check_embeddings(embeddings, metadata, k=5, num_samples=3)
    print("\nTraining complete\n")


if __name__ == "__main__":
    main()
