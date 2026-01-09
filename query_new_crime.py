"""
Interactive query tool for analyzing new crime cases.
Usage: python query_new_crime.py
"""

import numpy as np
import pandas as pd
import torch
import faiss
import json
import sys
from pathlib import Path
from analyze_new_crime import (
    MLPProjection, load_or_train_mlp, analyze_new_case
)

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
GRAPH_DIR = DATA_DIR / "graph"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
FAISS_DIR = DATA_DIR / "faiss"
TOPSIS_DIR = DATA_DIR / "topsis"

NODE_FEATURES_PATH = GRAPH_DIR / "node_features.pt"
NODE_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "node_embeddings.pt"
MAPPINGS_PATH = GRAPH_DIR / "mappings.json"
METADATA_PATH = GRAPH_DIR / "node_metadata.parquet"
FAISS_INDEX_PATH = FAISS_DIR / "index.bin"
WEIGHTS_PATH = TOPSIS_DIR / "learned_weights.json"

_RESOURCES = None


def load_resources():
    global _RESOURCES
    
    if _RESOURCES is not None:
        return _RESOURCES
    
    print("Loading resources...")
    
    node_features = torch.load(NODE_FEATURES_PATH).numpy()
    embeddings = torch.load(NODE_EMBEDDINGS_PATH).numpy()
    
    with open(MAPPINGS_PATH, 'r') as f:
        mappings = json.load(f)
    
    metadata = pd.read_parquet(METADATA_PATH)
    faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))
    
    with open(WEIGHTS_PATH, 'r') as f:
        weights = json.load(f)
    
    # Normalize embeddings
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings_norm = embeddings / (norms + 1e-8)
    
    # Load MLP
    mlp_model = load_or_train_mlp(node_features, embeddings)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mlp_model = mlp_model.to(device)
    
    print(f"Loaded {len(embeddings)} cases, MLP ready\n")
    
    _RESOURCES = {
        'mlp_model': mlp_model,
        'mappings': mappings,
        'faiss_index': faiss_index,
        'embeddings_norm': embeddings_norm,
        'metadata': metadata,
        'weights': weights
    }
    
    return _RESOURCES


def query_interactive():
    resources = load_resources()
    
    print("=" * 80)
    print("CRIME CASE ANALYSIS - INTERACTIVE MODE")
    print("=" * 80)
    print("\nEnter crime description and country to find similar cases.")
    print("Type 'quit' to exit.\n")
    
    while True:
        print("-" * 80)
        description = input("Crime description: ").strip()
        
        if description.lower() in ['quit', 'exit', 'q']:
            break
        
        if not description:
            continue
        
        country = input("Country: ").strip()
        if not country:
            country = "USA"
        
        top_k = input("Number of results (default 10): ").strip()
        top_k = int(top_k) if top_k.isdigit() else 10
        
        print("\nAnalyzing...\n")
        
        result = analyze_new_case(
            description, country,
            resources['mlp_model'],
            resources['mappings'],
            resources['faiss_index'],
            resources['embeddings_norm'],
            resources['metadata'],
            resources['weights'],
            top_k=top_k
        )
        
        print("=" * 80)
        print("ANALYSIS RESULTS")
        print("=" * 80)
        
        print("\n--- Extracted Fields ---")
        for key, value in result['query_structured'].items():
            if key != 'source_dataset':
                print(f"  {key}: {value}")
        
        print("\n--- Evidence Summary ---")
        print(result['evidence_summary'])
        
        print(f"\n--- Top {top_k} Similar Cases ---")
        for case in result['top_k_cases']:
            print(f"\nRank {int(case['rank'])}: {case['case_id']}")
            print(f"  {case['country']} | {case['crime_type']} | {case['weapon_class']}", end="")
            if pd.notna(case['year']):
                print(f" | {int(case['year'])}")
            else:
                print()
            print(f"  TOPSIS: {case['topsis_score']:.4f} | Cosine: {case['cosine_similarity']:.4f}")
            print(f"  Matches: Crime={int(case['C3_crime_type'])}, "
                  f"Weapon={int(case['C2_weapon'])}, "
                  f"Country={int(case['C5_country'])}, "
                  f"Year={case['C6_year_proximity']:.2f}")
        
        print("\n")


def query_single(description, country, top_k=10):
    resources = load_resources()
    
    print("=" * 80)
    print("QUERY")
    print("=" * 80)
    print(f"Description: {description}")
    print(f"Country: {country}")
    print()
    
    result = analyze_new_case(
        description, country,
        resources['mlp_model'],
        resources['mappings'],
        resources['faiss_index'],
        resources['embeddings_norm'],
        resources['metadata'],
        resources['weights'],
        top_k=top_k
    )
    
    print("--- Extracted Fields ---")
    for key, value in result['query_structured'].items():
        if key != 'source_dataset':
            print(f"  {key}: {value}")
    
    print("\n" + result['evidence_summary'])
    
    print(f"\n--- Top {top_k} Similar Cases ---")
    for case in result['top_k_cases']:
        print(f"\n{int(case['rank'])}. {case['case_id']} (TOPSIS: {case['topsis_score']:.4f})")
        print(f"   {case['country']} | {case['crime_type']} | {case['weapon_class']}", end="")
        if pd.notna(case['year']):
            print(f" | {int(case['year'])}")
        else:
            print()


if __name__ == "__main__":
    if len(sys.argv) > 2:
        # Command-line mode
        description = sys.argv[1]
        country = sys.argv[2]
        top_k = int(sys.argv[3]) if len(sys.argv) > 3 else 10
        query_single(description, country, top_k)
    else:
        # Interactive mode
        query_interactive()
