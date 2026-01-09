import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import faiss
import json
import re
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
GRAPH_DIR = DATA_DIR / "graph"
MODELS_DIR = DATA_DIR / "models"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
FAISS_DIR = DATA_DIR / "faiss"
TOPSIS_DIR = DATA_DIR / "topsis"

NODE_FEATURES_PATH = GRAPH_DIR / "node_features.pt"
NODE_EMBEDDINGS_PATH = EMBEDDINGS_DIR / "node_embeddings.pt"
MAPPINGS_PATH = GRAPH_DIR / "mappings.json"
METADATA_PATH = GRAPH_DIR / "node_metadata.parquet"
FAISS_INDEX_PATH = FAISS_DIR / "index.bin"
WEIGHTS_PATH = TOPSIS_DIR / "learned_weights.json"

MLP_MODEL_PATH = MODELS_DIR / "mlp_projection.pt"


class MLPProjection(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, output_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x


def train_mlp_projection(node_features, embeddings, epochs=10, batch_size=512):
    print("\nTraining MLP projection model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    input_dim = node_features.shape[1]
    output_dim = embeddings.shape[1]
    
    model = MLPProjection(input_dim, hidden_dim=256, output_dim=output_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Prepare data
    X = torch.FloatTensor(node_features).to(device)
    y = torch.FloatTensor(embeddings).to(device)
    
    n_samples = X.shape[0]
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        
        # Shuffle indices
        indices = torch.randperm(n_samples)
        
        for i in range(0, n_samples, batch_size):
            batch_indices = indices[i:i+batch_size]
            X_batch = X[batch_indices]
            y_batch = y[batch_indices]
            
            # Forward pass
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        print(f"Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    # Save model
    torch.save({
        'model_state_dict': model.state_dict(),
        'input_dim': input_dim,
        'output_dim': output_dim
    }, MLP_MODEL_PATH)
    print(f"Saved MLP model to {MLP_MODEL_PATH}")
    
    return model


def load_or_train_mlp(node_features, embeddings):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if MLP_MODEL_PATH.exists():
        print("\nLoading existing MLP projection model...")
        checkpoint = torch.load(MLP_MODEL_PATH, map_location=device)
        
        model = MLPProjection(
            checkpoint['input_dim'],
            hidden_dim=256,
            output_dim=checkpoint['output_dim']
        ).to(device)
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        print(f"Loaded model from {MLP_MODEL_PATH}")
        
        return model
    else:
        model = train_mlp_projection(node_features, embeddings, epochs=10)
        model.eval()
        return model


def extract_structured_fields(text, country):
    text_lower = text.lower()
    
    weapon_class = "unknown"
    if any(w in text_lower for w in ['gun', 'pistol', 'rifle', 'shot', 'firearm', 'shoot']):
        weapon_class = "firearm"
    elif any(w in text_lower for w in ['knife', 'blade', 'stab', 'cut', 'sword']):
        weapon_class = "sharp"
    elif any(w in text_lower for w in ['bat', 'rod', 'hammer', 'club', 'beaten', 'bludgeon']):
        weapon_class = "blunt"
    elif any(w in text_lower for w in ['strangle', 'strangl', 'chok', 'suffocate']):
        weapon_class = "strangulation"
    
    location_type = "unknown"
    if any(w in text_lower for w in ['home', 'house', 'apartment', 'residence', 'indoor']):
        location_type = "indoor"
    elif any(w in text_lower for w in ['street', 'park', 'road', 'sidewalk', 'public', 'outdoor']):
        location_type = "public"
    elif any(w in text_lower for w in ['car', 'vehicle', 'bus', 'truck', 'van']):
        location_type = "vehicle"
    
    crime_type = "unknown"
    if any(w in text_lower for w in ['murder', 'homicide', 'kill', 'death', 'fatal']):
        crime_type = "homicide"
    elif any(w in text_lower for w in ['assault', 'attack', 'beat', 'violence and sexual']):
        crime_type = "violence and sexual offences"
    elif any(w in text_lower for w in ['robbery', 'rob', 'holdup']):
        crime_type = "robbery"
    elif any(w in text_lower for w in ['rape', 'sexual assault', 'sexual']):
        crime_type = "sexual"
    elif any(w in text_lower for w in ['theft', 'steal', 'burglar', 'larceny']):
        crime_type = "theft"
    elif any(w in text_lower for w in ['violence', 'violent']):
        crime_type = "violence and sexual offences"
    
    year = None
    month = None
    
    year_match = re.search(r'\b(19|20)\d{2}\b', text)
    if year_match:
        year = int(year_match.group())
    
    months = {
        'january': 1, 'february': 2, 'march': 3, 'april': 4,
        'may': 5, 'june': 6, 'july': 7, 'august': 8,
        'september': 9, 'october': 10, 'november': 11, 'december': 12,
        'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'jun': 6,
        'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12
    }
    for month_name, month_num in months.items():
        if month_name in text_lower:
            month = month_num
            break
    
    return {
        'country': country,
        'crime_type': crime_type,
        'weapon_class': weapon_class,
        'location_type': location_type,
        'year': year,
        'month': month,
        'source_dataset': 'user_query'
    }


def build_query_vector(structured_fields, mappings):
    encoders = mappings['encoders']
    feature_names = mappings['feature_names']
    
    features = []
    
    for col in ['country', 'crime_type', 'weapon_class', 'location_type', 'source_dataset']:
        value = structured_fields.get(col, 'unknown')
        
        if col in encoders:
            encoder = encoders[col]
            
            if value in encoder:
                encoded_id = encoder[value]
            elif 'MISSING' in encoder:
                encoded_id = encoder['MISSING']
            elif 'unknown' in encoder:
                encoded_id = encoder['unknown']
            else:
                encoded_id = 0
            
            features.append(encoded_id)
        else:
            features.append(0)
    
    year = structured_fields.get('year')
    if year is not None:
        year_scaled = (year - 1960) / (2025 - 1960)
        year_scaled = np.clip(year_scaled, 0, 1)
        has_year = 1.0
    else:
        year_scaled = -1.0
        has_year = 0.0
    
    features.append(year_scaled)
    features.append(has_year)
    
    month = structured_fields.get('month')
    if month is not None:
        month_scaled = (month - 1) / 11.0
        has_month = 1.0
    else:
        month_scaled = -1.0
        has_month = 0.0
    
    features.append(month_scaled)
    features.append(has_month)
    
    features.extend([0.0, 0.0, 0.0])
    
    return np.array(features, dtype=np.float32)


def compute_criteria_for_new(query_fields, candidate_rows, query_emb, candidate_embs):
    n = len(candidate_rows)
    criteria = np.zeros((n, 6))
    
    for i, (idx, cand_row) in enumerate(candidate_rows.iterrows()):
        criteria[i, 0] = float(np.dot(query_emb, candidate_embs[i]))
        
        criteria[i, 1] = 1.0 if query_fields['weapon_class'] == cand_row['weapon_class'] else 0.0
        
        criteria[i, 2] = 1.0 if query_fields['crime_type'] == cand_row['crime_type'] else 0.0
        
        criteria[i, 3] = 1.0 if query_fields['location_type'] == cand_row['location_type'] else 0.0
        
        criteria[i, 4] = 1.0 if query_fields['country'] == cand_row['country'] else 0.0
        
        query_year = query_fields.get('year')
        cand_year = cand_row['year'] if pd.notna(cand_row['year']) else None
        
        if query_year is not None and cand_year is not None:
            year_diff = abs(query_year - cand_year)
            criteria[i, 5] = 1.0 / (1.0 + year_diff)
        else:
            criteria[i, 5] = 0.0
    
    return criteria


def topsis_rank(decision_matrix, weights_dict):
    weights = np.array([
        weights_dict['C1_cosine'],
        weights_dict['C2_weapon'],
        weights_dict['C3_crime_type'],
        weights_dict['C4_location'],
        weights_dict['C5_country'],
        weights_dict['C6_year_proximity']
    ])
    
    # Step 1: Vector normalization
    norms = np.sqrt(np.sum(decision_matrix ** 2, axis=0))
    norms = np.where(norms == 0, 1, norms)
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


def retrieve_and_rank(query_emb, query_fields, faiss_index, embeddings_norm, metadata, weights, top_n=50, top_k=10):
    """
    Retrieve and rank similar cases.
    
    Args:
        query_emb: Query embedding (normalized)
        query_fields: Structured fields dict
        faiss_index: FAISS index
        embeddings_norm: Normalized embeddings
        metadata: Metadata DataFrame
        weights: TOPSIS weights dict
        top_n: Number of candidates to retrieve
        top_k: Number of final results
    
    Returns:
        DataFrame with ranked results
    """
    # FAISS search
    query_emb_reshaped = query_emb.reshape(1, -1)
    distances, indices = faiss_index.search(query_emb_reshaped, top_n)
    
    candidate_indices = indices[0]
    cosine_sims = distances[0]
    
    # Get candidate metadata
    candidate_rows = metadata.iloc[candidate_indices]
    candidate_embs = embeddings_norm[candidate_indices]
    
    # Compute criteria
    criteria_matrix = compute_criteria_for_new(query_fields, candidate_rows, query_emb, candidate_embs)
    
    # Apply TOPSIS
    topsis_scores = topsis_rank(criteria_matrix, weights)
    
    # Build results
    results = pd.DataFrame({
        'case_id': candidate_rows['case_id'].values,
        'country': candidate_rows['country'].values,
        'crime_type': candidate_rows['crime_type'].values,
        'weapon_class': candidate_rows['weapon_class'].values,
        'location_type': candidate_rows['location_type'].values,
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
    results = results.sort_values('topsis_score', ascending=False).head(top_k)
    results['rank'] = np.arange(1, len(results) + 1)
    
    return results


def generate_evidence_summary(query_fields, results, weights):
    summary_parts = []
    
    # Query description
    summary_parts.append(f"Query: {query_fields['crime_type']} case in {query_fields['country']}")
    if query_fields['weapon_class'] != 'unknown':
        summary_parts.append(f"with {query_fields['weapon_class']} weapon")
    if query_fields['year'] is not None:
        summary_parts.append(f"from {query_fields['year']}")
    
    summary_parts.append("\n\nMatching Strategy (Learned Weights):")
    summary_parts.append(f"- Crime Type Match: {weights['C3_crime_type']:.1%} (highest priority)")
    summary_parts.append(f"- Weapon Match: {weights['C2_weapon']:.1%}")
    summary_parts.append(f"- Country Match: {weights['C5_country']:.1%}")
    summary_parts.append(f"- Year Proximity: {weights['C6_year_proximity']:.1%}")
    
    summary_parts.append(f"\n\nTop Match Evidence:")
    top_case = results.iloc[0]
    summary_parts.append(f"Case: {top_case['case_id']}")
    summary_parts.append(f"TOPSIS Score: {top_case['topsis_score']:.4f}")
    
    summary_parts.append("\nCriteria Breakdown:")
    if top_case['C3_crime_type'] == 1.0:
        summary_parts.append("✓ Exact crime type match")
    if top_case['C2_weapon'] == 1.0:
        summary_parts.append("✓ Same weapon class")
    if top_case['C5_country'] == 1.0:
        summary_parts.append("✓ Same country")
    if top_case['C6_year_proximity'] > 0.5:
        summary_parts.append(f"✓ Close temporal proximity ({top_case['C6_year_proximity']:.2f})")
    
    # Overall pattern
    exact_crime_matches = (results['C3_crime_type'] == 1.0).sum()
    exact_weapon_matches = (results['C2_weapon'] == 1.0).sum()
    summary_parts.append(f"\n\nPattern: {exact_crime_matches}/{len(results)} cases have exact crime type match")
    summary_parts.append(f"{exact_weapon_matches}/{len(results)} cases have exact weapon match")
    
    return "\n".join(summary_parts)


def analyze_new_case(description, country, mlp_model, mappings, faiss_index, embeddings_norm, metadata, weights, top_k=10):
    """
    Complete pipeline for analyzing a new crime case.
    
    Args:
        description: Crime description text
        country: Country name
        mlp_model: Trained MLP projection model
        mappings: Loaded mappings
        faiss_index: FAISS index
        embeddings_norm: Normalized embeddings
        metadata: Metadata DataFrame
        weights: TOPSIS weights
        top_k: Number of results to return
    
    Returns:
        dict with results
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Step 1: Extract structured fields
    query_fields = extract_structured_fields(description, country)
    
    # Step 2: Build query vector
    query_vector = build_query_vector(query_fields, mappings)
    
    # Step 3: Project to embedding space
    with torch.no_grad():
        query_tensor = torch.FloatTensor(query_vector).unsqueeze(0).to(device)
        query_emb = mlp_model(query_tensor).cpu().numpy()[0]
    
    # Step 4: Normalize for cosine similarity
    query_emb_norm = query_emb / (np.linalg.norm(query_emb) + 1e-8)
    
    # Step 5: Retrieve and rank
    results = retrieve_and_rank(
        query_emb_norm, query_fields, faiss_index,
        embeddings_norm, metadata, weights, top_n=50, top_k=top_k
    )
    
    # Step 6: Generate evidence summary
    evidence = generate_evidence_summary(query_fields, results, weights)
    
    # Build output structure
    output = {
        'query_structured': query_fields,
        'query_embedding_norm': float(np.linalg.norm(query_emb)),
        'top_k_cases': results.to_dict('records'),
        'evidence_summary': evidence
    }
    
    return output


def main():

    print("=" * 80)
    print("NEW CRIME CASE INFERENCE SYSTEM")
    print("=" * 80)
    
    print("\nLoading resources...")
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
    
    print(f"Loaded {len(embeddings)} cases")
    print(f"Feature dimension: {node_features.shape[1]}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    
    # Load or train MLP
    mlp_model = load_or_train_mlp(node_features, embeddings)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    mlp_model = mlp_model.to(device)
    
    # Example queries
    examples = [
        {
            'description': 'Armed robbery at a convenience store in Chicago. Suspect used a handgun and fled with cash. Incident occurred in July 2023 on a public street.',
            'country': 'USA'
        },
        {
            'description': 'Knife attack in London home. Victim was stabbed multiple times during a domestic dispute in November 2024.',
            'country': 'UK'
        },
        {
            'description': 'Fatal shooting in Sydney. Victim was shot with a firearm near a park. Case from 2022.',
            'country': 'Australia'
        }
    ]
    
    for i, example in enumerate(examples, 1):
        print("\n" + "=" * 80)
        print(f"EXAMPLE {i}")
        print("=" * 80)
        print(f"\nDescription: {example['description']}")
        print(f"Country: {example['country']}")
        
        result = analyze_new_case(
            example['description'],
            example['country'],
            mlp_model,
            mappings,
            faiss_index,
            embeddings_norm,
            metadata,
            weights,
            top_k=5
        )
        
        print("\n--- Extracted Structured Fields ---")
        for key, value in result['query_structured'].items():
            print(f"  {key}: {value}")
        
        print("\n--- Evidence Summary ---")
        print(result['evidence_summary'])
        
        print("\n--- Top 5 Similar Cases ---")
        for case in result['top_k_cases']:
            print(f"\nRank {int(case['rank'])}: {case['case_id']}")
            print(f"  Country: {case['country']}, Crime: {case['crime_type']}, Weapon: {case['weapon_class']}")
            if pd.notna(case['year']):
                print(f"  Year: {int(case['year'])}")
            print(f"  TOPSIS Score: {case['topsis_score']:.4f}, Cosine: {case['cosine_similarity']:.4f}")
            print(f"  Criteria: C1={case['C1_cosine']:.3f}, C2={int(case['C2_weapon'])}, "
                  f"C3={int(case['C3_crime_type'])}, C4={int(case['C4_location'])}, "
                  f"C5={int(case['C5_country'])}, C6={case['C6_year_proximity']:.3f}")
    
    print("\n" + "=" * 80)
    print("INFERENCE SYSTEM READY")
    print("=" * 80)
    print("\nUsage:")
    print("  result = analyze_new_case(description, country, mlp_model, ...)")
    print("  Returns: {'query_structured', 'top_k_cases', 'evidence_summary'}")
    print()


if __name__ == "__main__":
    main()
