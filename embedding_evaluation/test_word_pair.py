import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from embedding_evaluation.load_embedding import load_embedding_textfile

def test_word_pair(word1, word2):
    embedding_file = r"F:\embedding_eval\visim400_word_embeddings.csv"
    
    # Load embeddings
    embeddings = load_embedding_textfile(embedding_file)
    
    print(f"Testing word pair: '{word1}' - '{word2}'")
    print("="*50)
    if word1 not in embeddings:
        print(f" '{word1}' not found in embeddings")
        return
    if word2 not in embeddings:
        print(f" '{word2}' not found in embeddings")
        return
    
    print(f"✓ Both words found in embeddings")
    
    vec1 = embeddings[word1]
    vec2 = embeddings[word2]
    
    print(f"Vector dimensions: {len(vec1)} and {len(vec2)}")
    
    vec1_reshaped = vec1.reshape(1, -1)
    vec2_reshaped = vec2.reshape(1, -1)
    cos_sim = cosine_similarity(vec1_reshaped, vec2_reshaped)[0][0]
    
    # Scale cosine similarity from [-1, 1] to [0, 6]
    scaled_sim = (cos_sim + 1) * 3
    
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    print(f"\nSimilarity Results:")
    print(f"Cosine similarity: {cos_sim:.6f}")
    print(f"Scaled similarity (0-6): {scaled_sim:.6f}")
    
    import pandas as pd
    benchmark_file = r"F:\embedding_eval\visim400_bench_no_header.csv"
    df = pd.read_csv(benchmark_file, header=None, names=['word1', 'word2', 'similarity'], encoding='utf-8')
    
    benchmark_sim = None
    for _, row in df.iterrows():
        if (row['word1'] == word1 and row['word2'] == word2) or (row['word1'] == word2 and row['word2'] == word1):
            benchmark_sim = row['similarity']
            break
    
    print(f"\nFrom benchmark:")
    if benchmark_sim is not None:
        print(f"Expected similarity (from benchmark): {benchmark_sim}")
        print(f"Embedding similarity (cosine): {cos_sim:.6f}")
        print(f"Embedding similarity (scaled 0-6): {scaled_sim:.6f}")
        print(f"Difference (vs benchmark): {abs(benchmark_sim - scaled_sim):.6f}")
    else:
        print(f"Word pair '{word1}' - '{word2}' not found in benchmark file")
    
    # Interpretation
    print(f"\nInterpretation:")
    if scaled_sim > 4.5:
        print("High similarity (4.5-6.0) - words are considered very similar")
    elif scaled_sim > 3.5:
        print("Moderate-high similarity (3.5-4.5) - words have strong semantic relationship")
    elif scaled_sim > 2.5:
        print("Moderate similarity (2.5-3.5) - words have some semantic relationship")
    elif scaled_sim > 1.5:
        print("Low-moderate similarity (1.5-2.5) - words are somewhat related")
    else:
        print("Low similarity (0-1.5) - words are weakly related or opposite")

if __name__ == "__main__":
    test_word_pair("cha", "bố")
