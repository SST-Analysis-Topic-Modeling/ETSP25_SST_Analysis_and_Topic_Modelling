"""Recalculate topic stability from existing evaluation results."""

import json
import numpy as np
from pathlib import Path
import sys

def topic_word_jaccard(topic1_words, topic2_words):
    """Calculate Jaccard similarity between two topics."""
    set1 = set(topic1_words)
    set2 = set(topic2_words)
    intersection = len(set1 & set2)
    union = len(set1 | set2)
    return intersection / union if union > 0 else 0.0

def recalculate_stability(all_runs):
    """Recalculate stability from run data."""
    if len(all_runs) < 2:
        return {
            "avg_jaccard_similarity": 0.0,
            "avg_cosine_distance": 0.0,
            "jaccard_std": 0.0,
            "cosine_std": 0.0,
            "num_comparisons": 0
        }
    
    jaccard_scores = []
    
    # Compare consecutive runs
    for i in range(len(all_runs) - 1):
        topics_data1 = all_runs[i].get("topics", {})
        topics_data2 = all_runs[i + 1].get("topics", {})
        
        # Get inner topics dict
        if isinstance(topics_data1, dict) and "topics" in topics_data1:
            topics_dict1 = topics_data1["topics"]
        else:
            topics_dict1 = topics_data1
        
        if isinstance(topics_data2, dict) and "topics" in topics_data2:
            topics_dict2 = topics_data2["topics"]
        else:
            topics_dict2 = topics_data2
        
        if not topics_dict1 or not topics_dict2:
            continue
        
        # Extract topic IDs (excluding -1 which is outlier topic)
        topic_ids1 = [tid for tid in topics_dict1.keys() if tid != "-1"]
        topic_ids2 = [tid for tid in topics_dict2.keys() if tid != "-1"]
        
        if not topic_ids1 or not topic_ids2:
            continue
        
        # Compare topics by finding best matching pairs (not by ID)
        for topic_id1 in topic_ids1:
            # Each topic is a list of [word, probability] pairs
            topic1_words = [word_prob[0] for word_prob in topics_dict1[topic_id1][:10]]
            
            # Find best matching topic in run 2
            best_jaccard = 0.0
            for topic_id2 in topic_ids2:
                topic2_words = [word_prob[0] for word_prob in topics_dict2[topic_id2][:10]]
                jaccard = topic_word_jaccard(topic1_words, topic2_words)
                best_jaccard = max(best_jaccard, jaccard)
            
            jaccard_scores.append(best_jaccard)
    
    return {
        "avg_jaccard_similarity": float(np.mean(jaccard_scores)) if jaccard_scores else 0.0,
        "avg_cosine_distance": float(1.0 - np.mean(jaccard_scores)) if jaccard_scores else 0.0,
        "jaccard_std": float(np.std(jaccard_scores)) if jaccard_scores else 0.0,
        "cosine_std": float(np.std(jaccard_scores)) if jaccard_scores else 0.0,
        "num_comparisons": len(jaccard_scores)
    }

def main(file_path):
    """Recalculate stability for a result file."""
    print(f"Loading: {file_path}")
    
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Check if this is the new format (stt_model -> topic_model -> data)
    # or the old single-model format
    if 'metadata' in data and 'librispeech' in data:
        # Old single-model format
        datasets_to_process = {'librispeech': data['librispeech'], 'tedtalks': data['tedtalks']}
        updated = False
        
        for dataset_name, dataset_data in datasets_to_process.items():
            all_runs = dataset_data.get('all_runs', [])
            if len(all_runs) >= 2:
                print(f"\nRecalculating {dataset_name} stability from {len(all_runs)} runs...")
                new_stability = recalculate_stability(all_runs)
                print(f"  Old Jaccard: {dataset_data.get('topic_stability', {}).get('avg_jaccard_similarity', 0):.4f}")
                print(f"  New Jaccard: {new_stability['avg_jaccard_similarity']:.4f}")
                print(f"  Comparisons: {new_stability['num_comparisons']}")
                
                dataset_data['topic_stability'] = new_stability
                updated = True
            else:
                print(f"\n{dataset_name}: Only {len(all_runs)} run(s), need at least 2 for stability")
        
        if updated:
            # Save updated file
            output_path = file_path.replace('.json', '_fixed.json')
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"\nSaved updated results to: {output_path}")
        else:
            print("\nNo stability data to recalculate")
    
    elif any(isinstance(data.get(key), dict) and any(tm in data[key] for tm in ['bertopic', 'lda']) 
             for key in data.keys()):
        # New multi-model format
        print("Multi-model format detected")
        updated = False
        
        for stt_model, topic_models in data.items():
            if not isinstance(topic_models, dict):
                continue
            
            for topic_model, model_data in topic_models.items():
                if topic_model not in ['bertopic', 'lda']:
                    continue
                
                print(f"\nProcessing {stt_model}_{topic_model}:")
                
                for dataset_name in ['librispeech', 'tedtalks']:
                    if dataset_name not in model_data:
                        continue
                    
                    dataset_data = model_data[dataset_name]
                    all_runs = dataset_data.get('all_runs', [])
                    
                    if len(all_runs) >= 2:
                        print(f"  {dataset_name}: Recalculating from {len(all_runs)} runs...")
                        new_stability = recalculate_stability(all_runs)
                        print(f"    Old Jaccard: {dataset_data.get('topic_stability', {}).get('avg_jaccard_similarity', 0):.4f}")
                        print(f"    New Jaccard: {new_stability['avg_jaccard_similarity']:.4f}")
                        
                        dataset_data['topic_stability'] = new_stability
                        updated = True
                    else:
                        print(f"  {dataset_name}: Only {len(all_runs)} run(s)")
        
        if updated:
            output_path = file_path.replace('.json', '_fixed.json')
            with open(output_path, 'w') as f:
                json.dump(data, f, indent=2)
            print(f"\nSaved updated results to: {output_path}")
    else:
        print("Unknown format or no data to process")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python recalculate_stability.py <evaluation_results_file.json>")
        print("\nLooking for latest comprehensive_evaluation file...")
        from glob import glob
        files = glob('evaluation_results/comprehensive_evaluation_*.json')
        if files:
            latest = sorted(files, key=lambda x: Path(x).stat().st_mtime, reverse=True)[0]
            print(f"Using: {latest}")
            main(latest)
        else:
            print("No evaluation results found")
            sys.exit(1)
    else:
        main(sys.argv[1])
