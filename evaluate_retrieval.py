import torch
import faiss
import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

class MLPProjection(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, output_dim=128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(0.2)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

def topsis_rank(candidates_df: pd.DataFrame, weights: Dict[str, float]) -> pd.DataFrame:
    criteria = ['C1_cosine', 'C2_weapon', 'C3_crime_type', 'C4_location', 'C5_country', 'C6_year_proximity']
    decision_matrix = candidates_df[criteria].values
    
    norms = np.linalg.norm(decision_matrix, axis=0)
    norms[norms == 0] = 1e-10
    norm_matrix = decision_matrix / norms
    
    weight_vector = np.array([weights.get(c, 0.0) for c in criteria])
    weighted_matrix = norm_matrix * weight_vector
    
    ideal_best = weighted_matrix.max(axis=0)
    ideal_worst = weighted_matrix.min(axis=0)
    
    dist_best = np.sqrt(((weighted_matrix - ideal_best) ** 2).sum(axis=1))
    dist_worst = np.sqrt(((weighted_matrix - ideal_worst) ** 2).sum(axis=1))
    
    closeness = dist_worst / (dist_best + dist_worst + 1e-10)
    
    result = candidates_df.copy()
    result['topsis_score'] = closeness
    result = result.sort_values('topsis_score', ascending=False).reset_index(drop=True)
    return result

def compute_criteria(query_case: pd.Series, candidates_df: pd.DataFrame, embeddings_norm: np.ndarray) -> pd.DataFrame:
    result = candidates_df.copy()
    
    result['C1_cosine'] = result['cosine_similarity']
    result['C2_weapon'] = (result['weapon_class'] == query_case['weapon_class']).astype(float)
    result['C3_crime_type'] = (result['crime_type'] == query_case['crime_type']).astype(float)
    result['C4_location'] = (result['location_type'] == query_case['location_type']).astype(float)
    result['C5_country'] = (result['country'] == query_case['country']).astype(float)
    
    query_year = query_case.get('year', 2023)
    if pd.isna(query_year):
        query_year = 2023
    else:
        query_year = int(query_year)
    
    year_diff = np.abs(result['year'].fillna(2023).astype(int) - query_year)
    result['C6_year_proximity'] = 1.0 / (1.0 + year_diff)
    
    return result

def retrieve_faiss_only(query_idx: int, embeddings_norm: np.ndarray, metadata: pd.DataFrame, 
                        faiss_index: faiss.Index, top_k: int = 50) -> pd.DataFrame:
    query_emb = embeddings_norm[query_idx:query_idx+1]
    distances, indices = faiss_index.search(query_emb, top_k + 1)
    
    indices = indices[0]
    distances = distances[0]
    
    mask = indices != query_idx
    indices = indices[mask][:top_k]
    distances = distances[mask][:top_k]
    
    results = []
    for rank, (idx, dist) in enumerate(zip(indices, distances), 1):
        case_data = metadata.iloc[idx].to_dict()
        case_data['rank'] = rank
        case_data['cosine_similarity'] = float(dist)
        case_data['node_idx'] = int(idx)
        results.append(case_data)
    
    return pd.DataFrame(results)

def retrieve_with_topsis(query_idx: int, embeddings_norm: np.ndarray, metadata: pd.DataFrame,
                         faiss_index: faiss.Index, weights: Dict[str, float], top_k: int = 50) -> pd.DataFrame:
    candidates = retrieve_faiss_only(query_idx, embeddings_norm, metadata, faiss_index, top_k=50)
    query_case = metadata.iloc[query_idx]
    
    candidates = compute_criteria(query_case, candidates, embeddings_norm)
    ranked = topsis_rank(candidates, weights)
    return ranked.head(top_k)

def compute_relevance(query_case: pd.Series, candidate_cases: pd.DataFrame, 
                     strict_country: bool = False, strict_year: bool = False) -> np.ndarray:
    relevance = (
        (candidate_cases['crime_type'] == query_case['crime_type']) &
        (candidate_cases['weapon_class'] == query_case['weapon_class'])
    )
    
    if strict_country:
        relevance = relevance & (candidate_cases['country'] == query_case['country'])
    
    if strict_year:
        query_year = query_case.get('year', 2023)
        if pd.isna(query_year):
            query_year = 2023
        else:
            query_year = int(query_year)
        
        year_diff = np.abs(
            candidate_cases['year'].fillna(2023).astype(int) - query_year
        )
        relevance = relevance & (year_diff <= 2)
    
    return relevance.astype(int).values

def compute_graded_relevance(query_case: pd.Series, candidate_cases: pd.DataFrame) -> np.ndarray:
    scores = np.zeros(len(candidate_cases))
    
    scores += (candidate_cases['crime_type'] == query_case['crime_type']).astype(int) * 3
    scores += (candidate_cases['weapon_class'] == query_case['weapon_class']).astype(int) * 2
    scores += (candidate_cases['country'] == query_case['country']).astype(int) * 1
    
    query_year = query_case.get('year', 2023)
    if pd.isna(query_year):
        query_year = 2023
    else:
        query_year = int(query_year)
    
    year_diff = np.abs(
        candidate_cases['year'].fillna(2023).astype(int) - query_year
    )
    scores += (year_diff <= 2).astype(int) * 1
    
    return scores

def compute_metrics(relevance: np.ndarray, k_values: List[int] = [5, 10]) -> Dict[str, float]:
    metrics = {}
    
    for k in k_values:
        rel_k = relevance[:k]
        
        precision = rel_k.sum() / k if k > 0 else 0.0
        metrics[f'Precision@{k}'] = precision
        
        total_relevant = relevance.sum()
        recall = rel_k.sum() / total_relevant if total_relevant > 0 else 0.0
        metrics[f'Recall@{k}'] = recall
        
        hit = 1.0 if rel_k.sum() > 0 else 0.0
        metrics[f'Hit@{k}'] = hit
    
    first_relevant = np.where(relevance == 1)[0]
    if len(first_relevant) > 0:
        mrr = 1.0 / (first_relevant[0] + 1)
    else:
        mrr = 0.0
    metrics['MRR'] = mrr
    
    return metrics

def compute_ndcg(relevance: np.ndarray, k_values: List[int] = [5, 10]) -> Dict[str, float]:
    metrics = {}
    
    for k in k_values:
        rel_k = relevance[:k]
        
        dcg = rel_k[0] + np.sum(rel_k[1:] / np.log2(np.arange(2, len(rel_k) + 1)))
        
        ideal_rel = np.sort(relevance)[::-1][:k]
        idcg = ideal_rel[0] + np.sum(ideal_rel[1:] / np.log2(np.arange(2, len(ideal_rel) + 1)))
        
        ndcg = dcg / idcg if idcg > 0 else 0.0
        metrics[f'NDCG@{k}'] = ndcg
    
    return metrics

def evaluate_retrieval_method(method_name: str, retrieve_fn, query_indices: List[int],
                               embeddings_norm: np.ndarray, metadata: pd.DataFrame,
                               faiss_index: faiss.Index, k_values: List[int] = [5, 10],
                               strict_country: bool = False, strict_year: bool = False) -> Dict:
    print(f"\nEvaluating {method_name}...")
    
    all_metrics = []
    
    for i, query_idx in enumerate(query_indices):
        if (i + 1) % 20 == 0:
            print(f"  Processed {i+1}/{len(query_indices)} queries")
        
        query_case = metadata.iloc[query_idx]
        results = retrieve_fn(query_idx)
        
        binary_relevance = compute_relevance(query_case, results, strict_country, strict_year)
        graded_relevance = compute_graded_relevance(query_case, results)
        
        metrics = compute_metrics(binary_relevance, k_values)
        ndcg_binary = compute_ndcg(binary_relevance, k_values)
        ndcg_graded = compute_ndcg(graded_relevance, k_values)
        
        metrics.update(ndcg_binary)
        for k in k_values:
            metrics[f'NDCG_graded@{k}'] = ndcg_graded[f'NDCG@{k}']
        
        all_metrics.append(metrics)
    
    avg_metrics = {}
    if all_metrics:
        df = pd.DataFrame(all_metrics)
        for col in df.columns:
            avg_metrics[col] = df[col].mean()
    
    return {
        'method': method_name,
        'metrics': avg_metrics,
        'per_query': all_metrics
    }

def evaluate_mlp_projection(node_features: np.ndarray, embeddings: np.ndarray, 
                            test_size: float = 0.2, random_state: int = 42) -> Dict:
    print("\n" + "="*80)
    print("MLP Projection Quality Evaluation")
    print("="*80)
    
    X_train, X_test, y_train, y_test = train_test_split(
        node_features, embeddings, test_size=test_size, random_state=random_state
    )
    
    print(f"\nTrain size: {len(X_train)}, Test size: {len(X_test)}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    input_dim = node_features.shape[1]
    output_dim = embeddings.shape[1]
    
    model = MLPProjection(input_dim, hidden_dim=256, output_dim=output_dim).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    X_train_t = torch.FloatTensor(X_train).to(device)
    y_train_t = torch.FloatTensor(y_train).to(device)
    X_test_t = torch.FloatTensor(X_test).to(device)
    y_test_t = torch.FloatTensor(y_test).to(device)
    
    batch_size = 512
    epochs = 10
    
    print("\nTraining MLP...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        n_batches = 0
        
        for i in range(0, len(X_train_t), batch_size):
            batch_X = X_train_t[i:i+batch_size]
            batch_y = y_train_t[i:i+batch_size]
            
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        avg_loss = total_loss / n_batches
        if (epoch + 1) % 2 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.6f}")
    
    print("\nEvaluating on test set...")
    model.eval()
    with torch.no_grad():
        y_pred = model(X_test_t).cpu().numpy()
        y_true = y_test
        
        mse = mean_squared_error(y_true, y_pred)
        
        y_pred_norm = y_pred / (np.linalg.norm(y_pred, axis=1, keepdims=True) + 1e-8)
        y_true_norm = y_true / (np.linalg.norm(y_true, axis=1, keepdims=True) + 1e-8)
        
        cosine_sims = (y_pred_norm * y_true_norm).sum(axis=1)
        avg_cosine = cosine_sims.mean()
        
        percentiles = [10, 25, 50, 75, 90]
        cosine_percentiles = {f'p{p}': np.percentile(cosine_sims, p) for p in percentiles}
    
    print(f"\nResults:")
    print(f"  MSE: {mse:.6f}")
    print(f"  Avg Cosine Similarity: {avg_cosine:.4f}")
    print(f"  Cosine Percentiles:")
    for p, val in cosine_percentiles.items():
        print(f"    {p}: {val:.4f}")
    
    return {
        'mse': mse,
        'avg_cosine': avg_cosine,
        'cosine_percentiles': cosine_percentiles,
        'cosine_distribution': cosine_sims
    }

def main():
    print("="*80)
    print("Crime Case RAG Retrieval System Evaluation")
    print("="*80)
    
    print("\nLoading data...")
    node_features = torch.load("data/graph/node_features.pt").numpy()
    embeddings = torch.load("data/embeddings/node_embeddings.pt").numpy()
    metadata = pd.read_parquet("data/graph/node_metadata.parquet")
    
    embeddings_norm = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    
    faiss_index = faiss.read_index("data/faiss/index.bin")
    
    with open("data/topsis/learned_weights.json", "r") as f:
        learned_weights = json.load(f)
    
    fixed_weights = {
        'C1_cosine': 0.20,
        'C2_weapon': 0.25,
        'C3_crime_type': 0.30,
        'C4_location': 0.10,
        'C5_country': 0.10,
        'C6_year_proximity': 0.05
    }
    
    print(f"\nDataset: {len(metadata)} cases")
    print(f"Embedding dim: {embeddings.shape[1]}")
    print(f"Feature dim: {node_features.shape[1]}")
    
    print("\n" + "="*80)
    print("Part 1: MLP Projection Quality")
    print("="*80)
    mlp_results = evaluate_mlp_projection(node_features, embeddings, test_size=0.2)
    
    print("\n" + "="*80)
    print("Part 2: Retrieval Method Comparison")
    print("="*80)
    
    np.random.seed(42)
    n_queries = 100
    query_indices = np.random.choice(len(metadata), size=n_queries, replace=False).tolist()
    
    print(f"\nEvaluation setup:")
    print(f"  Number of queries: {n_queries}")
    print(f"  Relevance definition: crime_type AND weapon_class match")
    print(f"  Metrics: Precision, Recall, Hit, MRR, NDCG (binary & graded)")
    
    k_values = [5, 10]
    
    retrieve_faiss = lambda idx: retrieve_faiss_only(idx, embeddings_norm, metadata, faiss_index, top_k=50)
    retrieve_fixed = lambda idx: retrieve_with_topsis(idx, embeddings_norm, metadata, faiss_index, fixed_weights, top_k=50)
    retrieve_learned = lambda idx: retrieve_with_topsis(idx, embeddings_norm, metadata, faiss_index, learned_weights, top_k=50)
    
    results = []
    
    result1 = evaluate_retrieval_method(
        "FAISS Cosine Only",
        retrieve_faiss,
        query_indices,
        embeddings_norm,
        metadata,
        faiss_index,
        k_values
    )
    results.append(result1)
    
    result2 = evaluate_retrieval_method(
        "TOPSIS Fixed Weights",
        retrieve_fixed,
        query_indices,
        embeddings_norm,
        metadata,
        faiss_index,
        k_values
    )
    results.append(result2)
    
    result3 = evaluate_retrieval_method(
        "TOPSIS Learned Weights",
        retrieve_learned,
        query_indices,
        embeddings_norm,
        metadata,
        faiss_index,
        k_values
    )
    results.append(result3)
    
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    print("\n" + "-"*80)
    print("MLP Projection Quality")
    print("-"*80)
    print(f"MSE: {mlp_results['mse']:.6f}")
    print(f"Avg Cosine Similarity: {mlp_results['avg_cosine']:.4f}")
    print(f"Cosine Distribution:")
    for p, val in mlp_results['cosine_percentiles'].items():
        print(f"  {p}: {val:.4f}")
    
    print("\n" + "-"*80)
    print("Retrieval Method Comparison")
    print("-"*80)
    
    metrics_to_show = ['Precision@5', 'Precision@10', 'Recall@5', 'Recall@10', 
                       'Hit@5', 'Hit@10', 'MRR', 'NDCG@5', 'NDCG@10', 
                       'NDCG_graded@5', 'NDCG_graded@10']
    
    comparison_df = pd.DataFrame([
        {
            'Method': r['method'],
            **{m: r['metrics'].get(m, 0.0) for m in metrics_to_show}
        }
        for r in results
    ])
    
    print("\n" + comparison_df.to_string(index=False))
    
    Path("results").mkdir(exist_ok=True)
    
    output_rows = []
    
    for method_result in results:
        method_name = method_result['method']
        for metric, value in method_result['metrics'].items():
            output_rows.append({
                'method': method_name,
                'metric': metric,
                'value': value
            })
    
    output_rows.append({
        'method': 'MLP Projection',
        'metric': 'MSE',
        'value': mlp_results['mse']
    })
    output_rows.append({
        'method': 'MLP Projection',
        'metric': 'Avg_Cosine',
        'value': mlp_results['avg_cosine']
    })
    
    output_df = pd.DataFrame(output_rows)
    output_df.to_csv("results/eval_metrics.csv", index=False)
    print(f"\nResults saved to results/eval_metrics.csv")
    
    comparison_df.to_csv("results/method_comparison.csv", index=False)
    print(f"Method comparison saved to results/method_comparison.csv")
    
    print("\n" + "="*80)
    print("Key Insights")
    print("="*80)
    
    best_p5 = comparison_df.loc[comparison_df['Precision@5'].idxmax()]
    best_mrr = comparison_df.loc[comparison_df['MRR'].idxmax()]
    best_ndcg10 = comparison_df.loc[comparison_df['NDCG@10'].idxmax()]
    
    print(f"\nBest Precision@5: {best_p5['Method']} ({best_p5['Precision@5']:.4f})")
    print(f"Best MRR: {best_mrr['Method']} ({best_mrr['MRR']:.4f})")
    print(f"Best NDCG@10: {best_ndcg10['Method']} ({best_ndcg10['NDCG@10']:.4f})")
    
    learned_vs_faiss = (
        (comparison_df[comparison_df['Method'] == 'TOPSIS Learned Weights']['Precision@5'].values[0] /
         comparison_df[comparison_df['Method'] == 'FAISS Cosine Only']['Precision@5'].values[0] - 1) * 100
    )
    print(f"\nLearned TOPSIS vs FAISS improvement: {learned_vs_faiss:+.1f}%")
    
    if mlp_results['avg_cosine'] > 0.8:
        print(f"\nMLP Quality: GOOD (cosine={mlp_results['avg_cosine']:.4f})")
    elif mlp_results['avg_cosine'] > 0.6:
        print(f"\nMLP Quality: MODERATE (cosine={mlp_results['avg_cosine']:.4f})")
    else:
        print(f"\nMLP Quality: NEEDS IMPROVEMENT (cosine={mlp_results['avg_cosine']:.4f})")
    
    print("\n" + "="*80)
    print("Evaluation Complete")
    print("="*80)

if __name__ == "__main__":
    main()
