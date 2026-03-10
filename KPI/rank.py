import json
import os
import re
import argparse
from collections import defaultdict, deque
import glob

def calculate_feature_scores(results_dir):
    feature_scores = defaultdict(int)
    
    feature_results = {}
    
    pattern = os.path.join(results_dir, "inter_layer_*_feature_*_across_layers.json")
    result_files = glob.glob(pattern)
    
    print(f"Found {len(result_files)} result files")

    pattern = r"inter_layer_(\d+)_feature_(\d+)_across_layers\.json"
    
    for file_path in result_files:
        match = re.search(pattern, os.path.basename(file_path))
        if not match:
            print(f"Skipping unparsable file: {file_path}")
            continue
            
        source_layer = int(match.group(1))
        source_feature = int(match.group(2))
        source_key = (source_layer, source_feature)
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            feature_results[source_key] = {}
            
            for target_layer_str, layer_data in data.items():
                target_layer = int(target_layer_str)

                if 'top_activation_diff' in layer_data:
                    affected_features = []
                    for feature_record in layer_data['top_activation_diff']:
                        affected_feature_id = feature_record['feature_index']
                        affected_features.append(affected_feature_id)
                    
                    feature_results[source_key][target_layer] = affected_features
                    
        except Exception as e:
            print(f"Error processing file {file_path}: {e}")
            continue
    
    print(f"Successfully read results for {len(feature_results)} features")
    
    all_features = list(feature_results.keys())
    
    for i, source_feature in enumerate(all_features):
    
        for other_feature, results in feature_results.items():
            if other_feature == source_feature:
                continue
                
            for target_layer, affected_features in results.items():
                if target_layer != source_feature[0]:
                        continue
                if source_feature[1] in affected_features:
                    feature_scores[source_feature] += 1
                    break
    
    return feature_scores, feature_results

def cluster_related_features(sorted_features, feature_results, top_n=50):
    # Take top N features
    top_features = [((f['layer'], f['feature_id']), f) for f in sorted_features[:top_n]]
    top_feature_set = set(f[0] for f in top_features)
    
    print(f"\nStarting clustering for top {top_n} features...")
    print(f"Total features: {len(top_feature_set)}")
    
    # Build adjacency list: record mutual influence relationships between features
    adjacency = defaultdict(set)
    
    # Iterate through all top feature pairs to check mutual influence relationships
    for feature_a, feature_data_a in top_features:
        layer_a, feature_id_a = feature_a
        
        for feature_b, feature_data_b in top_features:
            if feature_a == feature_b:
                continue
                
            layer_b, feature_id_b = feature_b
            
            # Check bidirectional influence relationships
            a_influences_b = False
            b_influences_a = False
            
            # Check if A influences B
            if feature_a in feature_results:
                for target_layer, affected_features in feature_results[feature_a].items():
                    if target_layer == layer_b and feature_id_b in affected_features:
                        a_influences_b = True
                        break
            
            # Check if B influences A
            if feature_b in feature_results:
                for target_layer, affected_features in feature_results[feature_b].items():
                    if target_layer == layer_a and feature_id_a in affected_features:
                        b_influences_a = True
                        break
            
            # Add edge if mutual influence relationship exists
            if a_influences_b or b_influences_a:
                adjacency[feature_a].add(feature_b)
                adjacency[feature_b].add(feature_a)
    
    # Use BFS for connected component detection (clustering)
    visited = set()
    clusters = []
    
    for feature in top_feature_set:
        if feature not in visited:
            # New connected component
            cluster = set()
            queue = deque([feature])
            visited.add(feature)
            
            while queue:
                current = queue.popleft()
                cluster.add(current)
                
                # Add all unvisited neighbors
                for neighbor in adjacency[current]:
                    if neighbor not in visited and neighbor in top_feature_set:
                        visited.add(neighbor)
                        queue.append(neighbor)
            
            if len(cluster) > 1:  # Only keep clusters with mutual influences
                clusters.append(cluster)
    
    # Handle isolated features separately (features without mutual influence)
    isolated_features = top_feature_set - visited
    for feature in isolated_features:
        clusters.append({feature})
    
    # Sort clusters by size
    clusters.sort(key=len, reverse=True)
    
    return clusters

def save_clusters_to_file(clusters, sorted_features, output_file):
    """
    Save clustering results to file
    """
    # Create mapping from features to detailed information
    feature_detail_map = {}
    for feature in sorted_features:
        feature_key = (feature['layer'], feature['feature_id'])
        feature_detail_map[feature_key] = feature
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write("Feature Cluster Analysis Results\n")
        f.write("=" * 60 + "\n\n")
        
        for i, cluster in enumerate(clusters, 1):
            f.write(f"Cluster #{i} (contains {len(cluster)} features):\n")
            f.write("-" * 40 + "\n")
            
            # Sort features in cluster by original ranking
            cluster_features = []
            for feature_key in cluster:
                if feature_key in feature_detail_map:
                    cluster_features.append(feature_detail_map[feature_key])
            
            # Sort by original score
            cluster_features.sort(key=lambda x: x['score'], reverse=True)
            
            for feature in cluster_features:
                f.write(f"  Layer {feature['layer']} - Feature {feature['feature_id']} - Score: {feature['score']}\n")
            
            f.write("\n")
    
    print(f"Clustering results saved to: {output_file}")

def save_results_with_details(feature_scores, output_file):
    """Save results to file with detailed information"""
    
    # Convert to list and sort
    sorted_features = []
    for (layer, feature_id), score in feature_scores.items():
        sorted_features.append({
            'layer': layer,
            'feature_id': feature_id,
            'score': score
        })
    
    # Sort by score in descending order
    sorted_features.sort(key=lambda x: x['score'], reverse=True)
    
    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        # Write header
        f.write("Rank\tLayer\tFeature ID\tScore\n")
        f.write("-" * 50 + "\n")
        
        # Write information for each feature
        for i, feature in enumerate(sorted_features, 1):
            f.write(f"{i}\t{feature['layer']}\t{feature['feature_id']}\t{feature['score']}\n")
    
    print(f"Results saved to: {output_file}")
    return sorted_features

def print_top_features(sorted_features, top_n=50):
    """Print top N features"""
    print(f"\n{'Rank':<4} {'Layer':<6} {'Feature ID':<10} {'Score':<6}")
    print("-" * 35)
    
    for i, feature in enumerate(sorted_features[:top_n], 1):
        print(f"{i:<4} {feature['layer']:<6} {feature['feature_id']:<10} {feature['score']:<6}")

def print_clusters(clusters, sorted_features, filter_layer):
    feature_detail_map = {}
    for feature in sorted_features:
        feature_key = (feature['layer'], feature['feature_id'])
        feature_detail_map[feature_key] = feature
    
    print(f"\nClustering Filter Analysis Results")
    print("=" * 60)
    
    multi_feature_clusters = [c for c in clusters if len(c) > 1]
    
    steer_list = []
    if multi_feature_clusters:
        for i, cluster in enumerate(multi_feature_clusters, 1):
            
            # Sort features in cluster by original ranking
            cluster_features = []
            for feature_key in cluster:
                if feature_key in feature_detail_map:
                    cluster_features.append(feature_detail_map[feature_key])
            
            # Sort by original score
            cluster_features.sort(key=lambda x: x['score'], reverse=True)
            
            for feature in cluster_features:
                if feature['layer'] > filter_layer:
                    continue
                print(f"[{feature['layer']},{feature['feature_id']}],")
                steer_list.append([feature['layer'],feature['feature_id']])
    
    with open("steer_list.json", 'w', encoding='utf-8') as f:
        json.dump(steer_list, f, indent=4)

def main():
    # Create command line argument parser
    parser = argparse.ArgumentParser(description='Feature Scoring and Clustering Analysis Tool')
    parser.add_argument('--filter-layer', type=int, default=28, 
                       help='Filter layer threshold (only analyze features with layer number ≤ this value), default: 28')
    parser.add_argument('--top-n-for-clustering', type=int, default=50,
                       help='Number of top features for clustering analysis, default: 50')
    
    args = parser.parse_args()
    
    results_directory = "sae_feature_intervention_analysis"
    ranking_output_file = "feature_scores_ranking.txt"
    cluster_output_file = "feature_clusters_analysis.txt"
    
    # Use command line arguments
    filter_layer = args.filter_layer
    top_n_for_clustering = args.top_n_for_clustering
    
    print(f"Using parameters: filter_layer={filter_layer}, top_n_for_clustering={top_n_for_clustering}")
    
    if not os.path.exists(results_directory):
        print(f"Error: Directory {results_directory} does not exist")
        return
    
    # Calculate feature scores
    print("Starting feature score calculation...")
    feature_scores, feature_results = calculate_feature_scores(results_directory)
    
    if not feature_scores:
        print("No valid result files found")
        return
    
    print(f"\nAnalyzed {len(feature_scores)} features in total")
    
    # Save and get sorted results
    sorted_features = save_results_with_details(feature_scores, ranking_output_file)
    
    # Print top N features
    print_top_features(sorted_features, top_n=top_n_for_clustering)
    
    # Clustering analysis
    clusters = cluster_related_features(sorted_features, feature_results, top_n=top_n_for_clustering)
    
    # Print clustering filter results
    print_clusters(clusters[:1], sorted_features, filter_layer)
    
    # Save clustering results to file
    save_clusters_to_file(clusters[:1], sorted_features, cluster_output_file)

if __name__ == "__main__":
    main()