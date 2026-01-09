import numpy as np
import pandas as pd
import faiss
import json
import sys
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_PATH = DATA_DIR / "embeddings" / "node_embeddings.npy"
METADATA_PATH = DATA_DIR / "graph" / "node_metadata.parquet"
FAISS_INDEX_PATH = DATA_DIR / "faiss" / "index.bin"
LEARNED_WEIGHTS_PATH = DATA_DIR / "topsis" / "learned_weights.json"

# Load resources
print("Loading resources...")
embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)
metadata = pd.read_parquet(METADATA_PATH)
index = faiss.read_index(str(FAISS_INDEX_PATH))

# L2 normalize embeddings
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings_norm = embeddings / (norms + 1e-8)

# Load learned weights
with open(LEARNED_WEIGHTS_PATH, 'r') as f:
    weights = json.load(f)

print(f"Loaded {len(embeddings)} cases with learned TOPSIS weights\n")


def compute_criteria(query_row, candidate_rows, query_emb, candidate_embs):
    n = len(candidate_rows)
    criteria = np.zeros((n, 6))
    
    for i, (idx, cand_row) in enumerate(candidate_rows.iterrows()):
        criteria[i, 0] = float(np.dot(query_emb, candidate_embs[i]))
        
        criteria[i, 1] = 1.0 if query_row['weapon_class'] == cand_row['weapon_class'] else 0.0
        
        criteria[i, 2] = 1.0 if query_row['crime_type'] == cand_row['crime_type'] else 0.0
        
        criteria[i, 3] = 1.0 if query_row['location_type'] == cand_row['location_type'] else 0.0
        
        criteria[i, 4] = 1.0 if query_row['country'] == cand_row['country'] else 0.0
        
        query_year = query_row['year'] if pd.notna(query_row['year']) else None
        cand_year = cand_row['year'] if pd.notna(cand_row['year']) else None
        
        if query_year is not None and cand_year is not None:
            year_diff = abs(query_year - cand_year)
            criteria[i, 5] = 1.0 / (1.0 + year_diff)
        else:
            criteria[i, 5] = 0.0
    
    return criteria


def topsis_rank(decision_matrix, weights_dict):
    weights_array = np.array([
        weights_dict['C1_cosine'],
        weights_dict['C2_weapon'],
        weights_dict['C3_crime_type'],
        weights_dict['C4_location'],
        weights_dict['C5_country'],
        weights_dict['C6_year_proximity']
    ])
    
    norms = np.sqrt(np.sum(decision_matrix ** 2, axis=0))
    norms = np.where(norms == 0, 1, norms)
    normalized = decision_matrix / norms
    
    weighted = normalized * weights_array
    
    ideal_best = np.max(weighted, axis=0)
    ideal_worst = np.min(weighted, axis=0)
    
    dist_best = np.sqrt(np.sum((weighted - ideal_best) ** 2, axis=1))
    dist_worst = np.sqrt(np.sum((weighted - ideal_worst) ** 2, axis=1))
    
    closeness = dist_worst / (dist_best + dist_worst + 1e-8)
    
    return closeness


def query_case(case_id, top_k=10):
    query_matches = metadata[metadata['case_id'] == case_id]
    if len(query_matches) == 0:
        print(f"Case ID '{case_id}' not found!")
        return None
    
    query_idx = query_matches.index[0]
    query_row = metadata.iloc[query_idx]
    query_emb = embeddings_norm[query_idx]
    
    print("=" * 80)
    print(f"QUERY CASE: {case_id}")
    print("=" * 80)
    print(f"Country: {query_row['country']}")
    print(f"Crime Type: {query_row['crime_type']}")
    print(f"Weapon: {query_row['weapon_class']}")
    print(f"Location: {query_row['location_type']}")
    print(f"Year: {query_row['year']}")
    print(f"Source: {query_row['source_dataset']}")
    print()
    
    # FAISS search
    query_emb_reshaped = query_emb.reshape(1, -1)
    distances, indices = index.search(query_emb_reshaped, top_k * 5)
    
    # Remove query itself
    mask = indices[0] != query_idx
    candidate_indices = indices[0][mask][:top_k * 3]
    cosine_sims = distances[0][mask][:top_k * 3]
    
    # Get candidates
    candidate_rows = metadata.iloc[candidate_indices]
    candidate_embs = embeddings_norm[candidate_indices]
    
    # Compute criteria
    criteria_matrix = compute_criteria(query_row, candidate_rows, query_emb, candidate_embs)
    
    # TOPSIS ranking
    topsis_scores = topsis_rank(criteria_matrix, weights)
    
    # Build results
    results = pd.DataFrame({
        'case_id': candidate_rows['case_id'].values,
        'country': candidate_rows['country'].values,
        'crime_type': candidate_rows['crime_type'].values,
        'weapon_class': candidate_rows['weapon_class'].values,
        'year': candidate_rows['year'].values,
        'cosine_similarity': cosine_sims,
        'C1_cosine': criteria_matrix[:, 0],
        'C2_weapon': criteria_matrix[:, 1],
        'C3_crime_type': criteria_matrix[:, 2],
        'C4_location': criteria_matrix[:, 3],
        'C5_country': criteria_matrix[:, 4],
        'C6_year_proximity': criteria_matrix[:, 5],
        'topsis_score': topsis_scores
    })
    
    # Sort and return top K
    results = results.sort_values('topsis_score', ascending=False).head(top_k)
    results['rank'] = np.arange(1, len(results) + 1)
    
    # Display results
    print(f"TOP {top_k} SIMILAR CASES (TOPSIS Re-ranked)")
    print("=" * 80)
    print("\nLearned Weights Used:")
    for criterion, weight in weights.items():
        print(f"  {criterion}: {weight:.4f}")
    print()
    
    for _, row in results.iterrows():
        print(f"Rank {int(row['rank'])}: {row['case_id']}")
        print(f"  Country: {row['country']}, Crime: {row['crime_type']}, Weapon: {row['weapon_class']}")
        if pd.notna(row['year']):
            print(f"  Year: {int(row['year'])}")
        print(f"  TOPSIS Score: {row['topsis_score']:.4f}, Cosine Sim: {row['cosine_similarity']:.4f}")
        print(f"  Criteria: C1={row['C1_cosine']:.3f}, C2={int(row['C2_weapon'])}, "
              f"C3={int(row['C3_crime_type'])}, C4={int(row['C4_location'])}, "
              f"C5={int(row['C5_country'])}, C6={row['C6_year_proximity']:.3f}")
        print()
    
    return results


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python query_similar_cases.py <case_id> [--top_k N]")
        print("\nExample case IDs:")
        sample_cases = metadata.sample(5, random_state=42)
        for _, row in sample_cases.iterrows():
            print(f"  {row['case_id']} ({row['country']}, {row['crime_type']})")
        sys.exit(1)
    
    case_id = sys.argv[1]
    top_k = 10
    
    if '--top_k' in sys.argv:
        top_k_idx = sys.argv.index('--top_k')
        top_k = int(sys.argv[top_k_idx + 1])
    
    query_case(case_id, top_k)
