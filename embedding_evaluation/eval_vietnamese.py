import os
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from embedding_evaluation.evaluate import Evaluation
from embedding_evaluation.load_embedding import load_embedding_textfile
from embedding_evaluation.evaluate_vietnamese import VietnameseEvaluation


def calculate_embedding_similarity(word1, word2, embeddings):
    if word1 not in embeddings or word2 not in embeddings:
        return None
    
    vec1 = embeddings[word1].reshape(1, -1)
    vec2 = embeddings[word2].reshape(1, -1)
    
    similarity = cosine_similarity(vec1, vec2)[0][0]
    return similarity


def scale_benchmark_to_cosine_range(score, max_score=6.0):
    normalized = score / max_score  # 0-6 → 0-1
    scaled = normalized * 2 - 1     # 0-1 → -1 to 1
    return scaled


def export_simple_comparison_csv(embedding_path, vietnamese_benchmark_path, output_csv_path=None):
    
    print("Loading embeddings...")
    embeddings = load_embedding_textfile(embedding_path)
    print(f"Loaded {len(embeddings)} word embeddings")
    
    print("Loading Vietnamese benchmark...")
    benchmark_df = pd.read_csv(vietnamese_benchmark_path, header=None, names=['word1', 'word2', 'similarity'])
    print(f"Loaded {len(benchmark_df)} benchmark pairs")
    
    comparison_data = []
    
    for idx, row in benchmark_df.iterrows():
        word1 = str(row['word1']).strip()
        word2 = str(row['word2']).strip()
        benchmark_similarity_original = float(row['similarity'])
        
        # Scale benchmark from 0-6 to -1 to 1 range
        benchmark_similarity_scaled = scale_benchmark_to_cosine_range(benchmark_similarity_original)
        
        # Calculate embedding similarity (already in -1 to 1 range)
        embedding_similarity = calculate_embedding_similarity(word1, word2, embeddings)
        
        comparison_data.append({
            'word1': word1,
            'word2': word2,
            'benchmark_similarity': benchmark_similarity_scaled,  
            'embedding_similarity': embedding_similarity
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    
    if output_csv_path is None:
        output_csv_path = "vietnamese_similarity_scaled_comparison.csv"
    
    print(f"📊 Exporting scaled comparison to: {output_csv_path}")
    comparison_df.to_csv(output_csv_path, index=False, encoding='utf-8')

    print(f"\n📝 Preview of comparison data:")
    print(comparison_df.head(10).to_string(index=False, float_format='{:.4f}'.format))
    
    valid_pairs = comparison_df[comparison_df['embedding_similarity'].notna()]
    print(f"\n Summary:")
    print(f"   Total pairs: {len(comparison_df)}")
    if len(valid_pairs) > 0:
        print(f"\n Similarity ranges (both in [-1, 1]):")
        print(f"   Benchmark (scaled): {valid_pairs['benchmark_similarity'].min():.4f} to {valid_pairs['benchmark_similarity'].max():.4f}")
        print(f"   Embedding: {valid_pairs['embedding_similarity'].min():.4f} to {valid_pairs['embedding_similarity'].max():.4f}")
    
    # Calculate correlation for valid pairs using scaled benchmark
    if len(valid_pairs) >= 3:
        from scipy.stats import spearmanr, pearsonr
        
        benchmark_scores = valid_pairs['benchmark_similarity'].values  # Use scaled scores
        embedding_scores = valid_pairs['embedding_similarity'].values
        
        spearman_corr, spearman_p = spearmanr(benchmark_scores, embedding_scores)
        pearson_corr, pearson_p = pearsonr(benchmark_scores, embedding_scores)
        
        # Calculate mean absolute error
        absolute_errors = np.abs(benchmark_scores - embedding_scores)
        mean_abs_error = np.mean(absolute_errors)
        
        print(f"\n Correlation (both in [-1, 1] range):")
        print(f"   Spearman correlation: {spearman_corr:.4f} (p={spearman_p:.4f})")
        print(f"   Pearson correlation: {pearson_corr:.4f} (p={pearson_p:.4f})")
        print(f"   Mean Absolute Error: {mean_abs_error:.4f}")
    
    print(f"\n CSV file saved: {output_csv_path}")
    
    return comparison_df


def evaluate_with_vietnamese_benchmark(embedding_path, vietnamese_benchmark_path):
    print("Loading embeddings...")
    embeddings = load_embedding_textfile(embedding_path)
    print(f"Loaded {len(embeddings)} word embeddings")
    
    print("\nEvaluating with Vietnamese benchmark...")
    vn_eval = VietnameseEvaluation(vietnamese_benchmark_path)
    vn_results = vn_eval.evaluate(embeddings)
    
    vn_data = vn_results['vietnamese_benchmark']
    print("="*50)
    print("VIETNAMESE BENCHMARK RESULTS")
    print("="*50)
    print(f"Total pairs: {vn_data['total_pairs']}")
    print(f"Used pairs: {vn_data['used_pairs']}")
    print(f"Coverage: {vn_data['coverage']*100:.1f}%")
    print(f"Spearman correlation: {vn_data['spearman']:.4f}")
    print(f"Pearson correlation: {vn_data['pearson']:.4f}")
    
    return vn_results


if __name__ == "__main__":
    embedding_file = r"F:\embedding_eval\visim400_word_embeddings.csv"
    vietnamese_benchmark_file = r"F:\embedding_eval\visim400_benchmark.csv" 
    output_csv = r"F:\embedding_eval\similarity_comparison_pretrained.csv"
    
    print("🔄 Scaling benchmark from 0-6 to [-1,1] range")
    print("📏 Embedding similarity in [-1,1] range")
    
    comparison_df = export_simple_comparison_csv(
        embedding_file, 
        vietnamese_benchmark_file,
        output_csv
    )
    
    print(f"\n" + "="*60)
    print("ORIGINAL DETAILED EVALUATION")
    print("="*60)
    
    results = evaluate_with_vietnamese_benchmark(embedding_file, vietnamese_benchmark_file)