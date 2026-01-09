import numpy as np
import pandas as pd
import faiss
import json
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

# Paths
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
EMBEDDINGS_PATH = DATA_DIR / "embeddings" / "node_embeddings.npy"
METADATA_PATH = DATA_DIR / "graph" / "node_metadata.parquet"
FAISS_DIR = DATA_DIR / "faiss"
TOPSIS_DIR = DATA_DIR / "topsis"

# Create output directories
FAISS_DIR.mkdir(parents=True, exist_ok=True)
TOPSIS_DIR.mkdir(parents=True, exist_ok=True)

# Output paths
FAISS_INDEX_PATH = FAISS_DIR / "index.bin"
FAISS_ID_MAP_PATH = FAISS_DIR / "id_map.parquet"
LEARNED_WEIGHTS_PATH = TOPSIS_DIR / "learned_weights.json"
WEIGHT_REPORT_PATH = TOPSIS_DIR / "weight_learning_report.txt"


def load_embeddings():
    print("\nLoading embeddings and metadata...")
    
    embeddings = np.load(EMBEDDINGS_PATH).astype(np.float32)
    metadata = pd.read_parquet(METADATA_PATH)
    
    print(f"Embeddings: {embeddings.shape}")
    print(f"Metadata: {metadata.shape}")
    
    return embeddings, metadata


def build_faiss_index(embeddings, metadata):
    print("\nBuilding FAISS index...")
    
    embeddings_norm = embeddings.copy()
    norms = np.linalg.norm(embeddings_norm, axis=1, keepdims=True)
    embeddings_norm = embeddings_norm / (norms + 1e-8)
    
    dimension = embeddings_norm.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_norm)
    
    print(f"FAISS index built: {index.ntotal} vectors, dimension {dimension}")
    
    faiss.write_index(index, str(FAISS_INDEX_PATH))
    print(f"Saved FAISS index to {FAISS_INDEX_PATH}")
    
    id_map = pd.DataFrame({
        'faiss_id': np.arange(len(metadata)),
        'row_idx': np.arange(len(metadata)),
        'case_id': metadata['case_id'].values
    })
    id_map.to_parquet(FAISS_ID_MAP_PATH, index=False)
    print(f"Saved ID map to {FAISS_ID_MAP_PATH}")
    
    return index, embeddings_norm, id_map


def generate_weak_pairs(metadata, embeddings_norm, n_positive=50000, n_negative=50000):

    print("\nGenerating weak supervision pairs...")
    
    pairs = []
    labels = []
    
    # Positive pairs: same crime_type AND same weapon_class
    print("Generating positive pairs...")
    for _ in range(n_positive):
        # Sample a random crime_type and weapon_class
        crime_type = metadata['crime_type'].sample(1, random_state=SEED + _).iloc[0]
        weapon = metadata['weapon_class'].sample(1, random_state=SEED + _ + 1).iloc[0]
        
        # Find all cases with this combination
        candidates = metadata[
            (metadata['crime_type'] == crime_type) & 
            (metadata['weapon_class'] == weapon)
        ]
        
        if len(candidates) >= 2:
            # Sample 2 cases
            sampled = candidates.sample(2, random_state=SEED + _)
            idx1, idx2 = sampled.index[0], sampled.index[1]
            pairs.append((idx1, idx2))
            labels.append(1)
    
    # Negative pairs: random pairs OR same country but different crime_type
    print("Generating negative pairs...")
    half_neg = n_negative // 2
    
    # Half: completely random
    for _ in range(half_neg):
        idx1, idx2 = np.random.choice(len(metadata), 2, replace=False)
        pairs.append((idx1, idx2))
        labels.append(0)
    
    # Half: same country but different crime_type
    for _ in range(n_negative - half_neg):
        country = metadata['country'].sample(1, random_state=SEED + _ + 1000000).iloc[0]
        candidates = metadata[metadata['country'] == country]
        
        if len(candidates) >= 2:
            sampled = candidates.sample(2, random_state=SEED + _)
            row1, row2 = sampled.iloc[0], sampled.iloc[1]
            
            # Only use if different crime types
            if row1['crime_type'] != row2['crime_type']:
                pairs.append((sampled.index[0], sampled.index[1]))
                labels.append(0)
    
    print(f"Generated {len(pairs)} pairs ({sum(labels)} positive, {len(labels) - sum(labels)} negative)")
    
    # Compute features C1-C6 for each pair
    print("Computing similarity features...")
    features = []
    
    for idx1, idx2 in pairs:
        row1 = metadata.iloc[idx1]
        row2 = metadata.iloc[idx2]
        emb1 = embeddings_norm[idx1]
        emb2 = embeddings_norm[idx2]
        
        # C1: cosine similarity
        c1 = float(np.dot(emb1, emb2))
        
        # C2: weapon match
        c2 = 1.0 if row1['weapon_class'] == row2['weapon_class'] else 0.0
        
        # C3: crime_type match
        c3 = 1.0 if row1['crime_type'] == row2['crime_type'] else 0.0
        
        # C4: location_type match
        c4 = 1.0 if row1['location_type'] == row2['location_type'] else 0.0
        
        # C5: same country
        c5 = 1.0 if row1['country'] == row2['country'] else 0.0
        
        # C6: year proximity
        year1 = row1['year'] if pd.notna(row1['year']) else None
        year2 = row2['year'] if pd.notna(row2['year']) else None
        
        if year1 is not None and year2 is not None:
            year_diff = abs(year1 - year2)
            c6 = 1.0 / (1.0 + year_diff)
        else:
            c6 = 0.0
        
        features.append([c1, c2, c3, c4, c5, c6])
    
    X = np.array(features)
    y = np.array(labels)
    
    print(f"Feature matrix: {X.shape}")
    print(f"Labels: {y.shape} (positive: {sum(y)}, negative: {len(y) - sum(y)})")
    
    return X, y


def learn_topsis_weights(X, y):
    print("\nLearning TOPSIS weights...")
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y
    )
    
    print(f"Train: {X_train.shape}, Val: {X_val.shape}")
    
    # Train logistic regression with L2 regularization
    model = LogisticRegression(
        penalty='l2',
        C=1.0,
        random_state=SEED,
        max_iter=1000,
        solver='lbfgs'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    train_score = model.score(X_train, y_train)
    val_score = model.score(X_val, y_val)
    
    print(f"Train accuracy: {train_score:.4f}")
    print(f"Val accuracy: {val_score:.4f}")
    
    # Get predictions for report
    y_pred = model.predict(X_val)
    report = classification_report(y_val, y_pred, target_names=['Dissimilar', 'Similar'])
    
    # Extract coefficients
    coefficients = model.coef_[0]
    criterion_names = ['C1_cosine', 'C2_weapon', 'C3_crime_type', 'C4_location', 'C5_country', 'C6_year_proximity']
    
    print("\nLearned coefficients:")
    for name, coef in zip(criterion_names, coefficients):
        print(f"  {name}: {coef:.4f}")
    
    # Convert to TOPSIS weights (absolute value + normalize)
    weights_raw = np.abs(coefficients)
    weights_normalized = weights_raw / weights_raw.sum()
    
    print("\nNormalized TOPSIS weights:")
    for name, weight in zip(criterion_names, weights_normalized):
        print(f"  {name}: {weight:.4f}")
    
    # Save weights
    weights_dict = {name: float(weight) for name, weight in zip(criterion_names, weights_normalized)}
    with open(LEARNED_WEIGHTS_PATH, 'w') as f:
        json.dump(weights_dict, f, indent=2)
    print(f"\nSaved learned weights to {LEARNED_WEIGHTS_PATH}")
    
    # Save report
    with open(WEIGHT_REPORT_PATH, 'w') as f:
        f.write("TOPSIS Weight Learning Report\n")
        f.write("=" * 80 + "\n\n")
        f.write("Model: Logistic Regression with L2 regularization\n")
        f.write(f"Train accuracy: {train_score:.4f}\n")
        f.write(f"Validation accuracy: {val_score:.4f}\n\n")
        
        f.write("Classification Report (Validation Set):\n")
        f.write(report + "\n\n")
        
        f.write("Learned Coefficients:\n")
        for name, coef in zip(criterion_names, coefficients):
            f.write(f"  {name}: {coef:.6f}\n")
        
        f.write("\nNormalized TOPSIS Weights:\n")
        for name, weight in zip(criterion_names, weights_normalized):
            f.write(f"  {name}: {weight:.6f}\n")
        
        f.write("\nInterpretation:\n")
        f.write("- Weights are derived from absolute values of learned coefficients\n")
        f.write("- Higher weight = more important for determining case similarity\n")
        f.write("- Weights sum to 1.0\n")
    
    print(f"Saved report to {WEIGHT_REPORT_PATH}")
    
    return weights_dict


def compute_criteria(query_row, candidate_rows, query_emb, candidate_embs):
    n = len(candidate_rows)
    criteria = np.zeros((n, 6))
    
    for i, (idx, cand_row) in enumerate(candidate_rows.iterrows()):
        criteria[i, 0] = float(np.dot(query_emb, candidate_embs[i]))
        
        criteria[i, 1] = 1.0 if query_row['weapon_class'] == cand_row['weapon_class'] else 0.0
        
        criteria[i, 2] = 1.0 if query_row['crime_type'] == cand_row['crime_type'] else 0.0
        
        criteria[i, 3] = 1.0 if query_row['location_type'] == cand_row['location_type'] else 0.0
        
        criteria[i, 4] = 1.0 if query_row['country'] == cand_row['country'] else 0.0
        
        # C6: year proximity
        query_year = query_row['year'] if pd.notna(query_row['year']) else None
        cand_year = cand_row['year'] if pd.notna(cand_row['year']) else None
        
        if query_year is not None and cand_year is not None:
            year_diff = abs(query_year - cand_year)
            criteria[i, 5] = 1.0 / (1.0 + year_diff)
        else:
            criteria[i, 5] = 0.0
    
    return criteria


def topsis_rank(decision_matrix, weights):
    """
    Apply TOPSIS ranking.
    
    Args:
        decision_matrix: numpy array of shape (n_alternatives, n_criteria)
        weights: array of weights (must sum to 1)
    
    Returns:
        closeness coefficients (higher = better)
    """
    # Step 1: Vector normalization
    norms = np.sqrt(np.sum(decision_matrix ** 2, axis=0))
    norms = np.where(norms == 0, 1, norms)  # Avoid division by zero
    normalized = decision_matrix / norms
    
    # Step 2: Weighted normalized matrix
    weighted = normalized * weights
    
    # Step 3: Ideal best and worst
    ideal_best = np.max(weighted, axis=0)
    ideal_worst = np.min(weighted, axis=0)
    
    # Step 4: Distances
    dist_best = np.sqrt(np.sum((weighted - ideal_best) ** 2, axis=1))
    dist_worst = np.sqrt(np.sum((weighted - ideal_worst) ** 2, axis=1))
    
    # Step 5: Closeness coefficient
    closeness = dist_worst / (dist_best + dist_worst + 1e-8)
    
    return closeness


def retrieve_similar(case_id, index, embeddings_norm, metadata, id_map, weights, top_n=50, top_k=10):
    """
    Retrieve similar cases using FAISS + TOPSIS re-ranking.
    
    Args:
        case_id: Query case ID
        index: FAISS index
        embeddings_norm: Normalized embeddings
        metadata: Metadata DataFrame
        id_map: ID mapping DataFrame
        weights: TOPSIS weights dictionary
        top_n: Number of candidates to retrieve from FAISS
        top_k: Number of final results to return
    
    Returns:
        DataFrame with ranked results
    """
    # Find query case
    query_idx = metadata[metadata['case_id'] == case_id].index[0]
    query_row = metadata.iloc[query_idx]
    query_emb = embeddings_norm[query_idx]
    
    # Search FAISS
    query_emb_reshaped = query_emb.reshape(1, -1)
    distances, indices = index.search(query_emb_reshaped, top_n + 1)  # +1 to exclude self
    
    # Remove query case itself
    mask = indices[0] != query_idx
    candidate_indices = indices[0][mask][:top_n]
    cosine_sims = distances[0][mask][:top_n]
    
    # Get candidate metadata
    candidate_rows = metadata.iloc[candidate_indices]
    candidate_embs = embeddings_norm[candidate_indices]
    
    # Compute criteria C1-C6
    criteria_matrix = compute_criteria(query_row, candidate_rows, query_emb, candidate_embs)
    
    # Apply TOPSIS
    weights_array = np.array([
        weights['C1_cosine'],
        weights['C2_weapon'],
        weights['C3_crime_type'],
        weights['C4_location'],
        weights['C5_country'],
        weights['C6_year_proximity']
    ])
    
    topsis_scores = topsis_rank(criteria_matrix, weights_array)
    
    # Create results DataFrame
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
    
    # Sort by TOPSIS score
    results = results.sort_values('topsis_score', ascending=False).reset_index(drop=True)
    results['final_rank'] = np.arange(1, len(results) + 1)
    
    # Return top K
    return results.head(top_k)


def demo_retrieval(index, embeddings_norm, metadata, id_map, weights, n_demos=3):
    print("\n" + "=" * 80)
    print("DEMO: RETRIEVAL WITH LEARNED TOPSIS WEIGHTS")
    print("=" * 80)
    
    print("\nLearned TOPSIS Weights:")
    for criterion, weight in weights.items():
        print(f"  {criterion}: {weight:.4f}")
    
    demo_cases = metadata.sample(n_demos, random_state=SEED)
    
    for i, (idx, query_row) in enumerate(demo_cases.iterrows(), 1):
        print("\n" + "=" * 80)
        print(f"Query {i}: {query_row['case_id']}")
        print("=" * 80)
        print(f"Country: {query_row['country']}")
        print(f"Crime Type: {query_row['crime_type']}")
        print(f"Weapon: {query_row['weapon_class']}")
        print(f"Year: {query_row['year']}")
        
        results = retrieve_similar(
            query_row['case_id'],
            index, embeddings_norm, metadata, id_map, weights,
            top_n=50, top_k=10
        )
        
        print(f"\nTop 10 Similar Cases (TOPSIS Re-ranked):")
        print("-" * 80)
        
        for _, row in results.iterrows():
            print(f"\nRank {int(row['final_rank'])}: {row['case_id']}")
            print(f"  Country: {row['country']}, Crime: {row['crime_type']}, Weapon: {row['weapon_class']}")
            print(f"  TOPSIS Score: {row['topsis_score']:.4f}, Cosine Sim: {row['cosine_similarity']:.4f}")
            print(f"  Criteria: C1={row['C1_cosine']:.3f}, C2={row['C2_weapon']:.0f}, "
                  f"C3={row['C3_crime_type']:.0f}, C4={row['C4_location']:.0f}, "
                  f"C5={row['C5_country']:.0f}, C6={row['C6_year_proximity']:.3f}")


def main():
    print("\n" + "=" * 80)
    print("FAISS + LEARNED TOPSIS RETRIEVAL SYSTEM")
    print("="* 80)
    
    embeddings, metadata = load_embeddings()
    
    index, embeddings_norm, id_map = build_faiss_index(embeddings, metadata)
    
    X, y = generate_weak_pairs(metadata, embeddings_norm, n_positive=50000, n_negative=50000)
    
    weights = learn_topsis_weights(X, y)
    
    demo_retrieval(index, embeddings_norm, metadata, id_map, weights, n_demos=3)
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE")
    print("=" * 80)
    print(f"\nSaved artifacts:")
    print(f"  - FAISS index: {FAISS_INDEX_PATH}")
    print(f"  - ID mapping: {FAISS_ID_MAP_PATH}")
    print(f"  - Learned weights: {LEARNED_WEIGHTS_PATH}")
    print(f"  - Weight report: {WEIGHT_REPORT_PATH}")
    print()


if __name__ == "__main__":
    main()
