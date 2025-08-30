import os
import pandas as pd
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics.pairwise import cosine_similarity

class VietnameseEvaluation:
    
    def __init__(self, benchmark_path):
        self.benchmark_path = benchmark_path
        self.benchmark_data = self._load_benchmark()
    
    def _load_benchmark(self):
        try:
            df = pd.read_csv(self.benchmark_path, header=None, names=['word1', 'word2', 'similarity'], encoding='utf-8')
        except UnicodeDecodeError:
            try:
                df = pd.read_csv(self.benchmark_path, header=None, names=['word1', 'word2', 'similarity'], encoding='cp1252')
            except UnicodeDecodeError:
                df = pd.read_csv(self.benchmark_path, header=None, names=['word1', 'word2', 'similarity'], encoding='utf-8-sig')
        return df
    
    def evaluate(self, embeddings):
        predicted_scores = []
        gold_scores = []
        valid_pairs = []
        
        for idx, row in self.benchmark_data.iterrows():
            word1 = str(row['word1']).strip()
            word2 = str(row['word2']).strip()
            gold_score = float(row['similarity'])
            
            if word1 in embeddings and word2 in embeddings:
                vec1 = embeddings[word1].reshape(1, -1)
                vec2 = embeddings[word2].reshape(1, -1)
                cosine_score = cosine_similarity(vec1, vec2)[0][0]
                pred_score = cosine_score * 6
                
                predicted_scores.append(pred_score)
                gold_scores.append(gold_score)
                valid_pairs.append((word1, word2))
        
        if len(predicted_scores) > 1:
            spearman_corr, spearman_p = spearmanr(gold_scores, predicted_scores)
            pearson_corr, pearson_p = pearsonr(gold_scores, predicted_scores)
        else:
            spearman_corr = spearman_p = pearson_corr = pearson_p = 0
        
        return {
            'vietnamese_benchmark': {
                'spearman': spearman_corr,
                'pearson': pearson_corr,
                'total_pairs': len(self.benchmark_data),
                'used_pairs': len(valid_pairs),
                'coverage': len(valid_pairs) / len(self.benchmark_data),
                'gold_list': gold_scores,
                'target_list': predicted_scores,
                'final_word_pair_list': valid_pairs
            }
        }
