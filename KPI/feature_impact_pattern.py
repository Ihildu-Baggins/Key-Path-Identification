# -*- coding: utf-8 -*-
import os
import argparse
import json
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
device = 'cuda'
import gc

# %%
from sae_lens import SAE, HookedSAETransformer
import torch
import numpy as np
import pandas as pd

import json
import http.client

headers = { 'Content-Type': "application/json",'Connection':'close'}

def get_act_value(feature_id,layer=3):
    try_time = 0
    while True:
        try:
            conn = http.client.HTTPSConnection("www.neuronpedia.org")
            payload = "{\"modelId\": \"gemma-2-9b\",\n  \"source\": \"" + str(layer) + "-gemmascope-res-131k\",\n  \"index\": \"" +str(feature_id) + "\"}"
            conn.request("POST", "/api/activation/get", payload, headers)
            res = conn.getresponse()
            data = res.read()
            #print(data)
            res = json.loads(data.decode("utf-8"))
            return res[0]['maxValue']
        except:
            try_time+=1
            print('bad request',feature_id)
            if try_time==10:
                return 2.0

# %%
from functools import partial
def last_token_steering(activations, hook, steering_vector, strength=2.0):
    batch_size, seq_len, hidden_size = activations.shape
    
    # Create intervention mask - only for the last token
    intervention_mask = torch.zeros(batch_size, seq_len, 1, device=activations.device)
    intervention_mask[:, -1, :] = 1.0  # Only the last position is 1
    
    # Apply intervention
    intervention = strength * intervention_mask * (steering_vector.unsqueeze(0).to(activations.device))
    return activations + intervention

# %%
def load_feature_list(layer_num, top_k=10):
    """
    Load the feature list for the specified layer, return the top K feature IDs.
    """
    # Load feature ranking from JSON file
    ranking_file = "feature_list/mutual_list.json"

    try:
        # Load simplified version
        with open(ranking_file, 'r', encoding='utf-8') as f:
            simple_data = json.load(f)
        
        layer_str = str(layer_num)
        if layer_str in simple_data:
            top_features = [int(feat) for feat in simple_data[layer_str][:top_k]]
            print(f"Layer {layer_num} top {top_k} features: {top_features}")
            return top_features
        else:
            print(f"Error: Layer {layer_num} not found in data.")
            return []
    except FileNotFoundError:
        print(f"Error: File {ranking_file} does not exist.")
        return []

def precompute_baseline_activations(model, test_dataset, target_layers):
    """
    Precompute baseline activation values (without intervention) for all samples across all target layers.
    """
    print("Precomputing baseline activations (no intervention)...")
    
    # Storage structure: {layer_idx: {sample_idx: activation_vector}}
    baseline_activations = {layer: {} for layer in target_layers}
    
    # Create activation cache
    activation_cache = {}   

    def create_activation_cache_hook(layer_idx):
        def cache_activation_hook(activation, hook):
            activation_cache[f'layer_{layer_idx}_activation'] = activation.detach().clone()
        return cache_activation_hook

    # Set hooks for all target layers
    baseline_hooks = []
    for layer_idx in target_layers:
        capture_hook = create_activation_cache_hook(layer_idx)
        baseline_hooks.append(('blocks.' + str(layer_idx) + '.hook_resid_post', capture_hook))

    # Compute baseline activations for all samples in one pass
    for sample_idx in range(len(test_dataset)):
        activation_cache.clear()
        
        input_text = test_dataset[sample_idx]['question']
        tokens = model.to_tokens(input_text)
        batch_size, seq_len = tokens.shape
        query_pos = seq_len - 1
        
        with torch.no_grad():
            with model.hooks(fwd_hooks=baseline_hooks):
                _ = model(tokens)
        
        # Collect activation values for all target layers
        for layer_idx in target_layers:
            cache_key = f'layer_{layer_idx}_activation'
            if cache_key in activation_cache:
                activation = activation_cache[cache_key]
                # Fix: Convert BFloat16 to Float32 before converting to NumPy
                query_activation = activation[0, query_pos, :].cpu().float().numpy()
                baseline_activations[layer_idx][sample_idx] = query_activation
    
    print(f"Baseline activation computation completed. Total samples: {len(test_dataset)}")
    return baseline_activations

def analyze_single_feature(inter_layer, inter_feature, model, test_dataset, baseline_activations, 
                          sae_inter, target_layers, top_k_features=10):
    """
    Analyze the intervention effect of a single feature using precomputed baseline activations.
    """
    print(f"\n{'='*60}")
    print(f"Analyzing Intervention: Layer {inter_layer}, Feature {inter_feature}")
    print(f"{'='*60}")
    
    # Set intervention hook (using pre-loaded intervention layer SAE)
    steer_vector = sae_inter.W_dec[inter_feature] * get_act_value(inter_feature, layer=inter_layer)
    steering_hook = partial(last_token_steering, steering_vector=steer_vector)
    steer_hook = [('blocks.' + str(inter_layer) + '.hook_resid_post', steering_hook)]

    # Create activation cache
    activation_cache = {}   

    def create_activation_cache_hook(layer_idx):
        def cache_activation_hook(activation, hook):
            activation_cache[f'layer_{layer_idx}_activation'] = activation.detach().clone()
        return cache_activation_hook

    # Helper function: Convert data to JSON-serializable format
    def convert_to_serializable(obj):
        if isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, torch.Tensor):
            return obj.cpu().numpy().tolist()
        elif isinstance(obj, dict):
            return {key: convert_to_serializable(value) for key, value in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [convert_to_serializable(item) for item in obj]
        elif isinstance(obj, (int, float, str, bool)) or obj is None:
            return obj
        else:
            return str(obj)

    final_results = {}
    
    # Process each target layer sequentially to avoid GPU memory issues from loading multiple SAEs simultaneously.
    for target_layer in target_layers:
        print(f"Analyzing target layer {target_layer}...")
        
        # Dynamically load the SAE for the current target layer
        try:
            sae_target =  SAE.from_pretrained(
        release="gemma-scope-9b-pt-res-canonical",
        sae_id=f"layer_{target_layer}/width_131k/canonical",
        device="cuda"
    )
        except Exception as e:
            print(f"Failed to load SAE for layer {target_layer}: {e}")
            continue
        
        # Set hooks (only capture post-intervention activations)
        capture_hook = create_activation_cache_hook(target_layer)
        intervention_hooks = steer_hook + [('blocks.' + str(target_layer) + '.hook_resid_post', capture_hook)]
        
        # Initialize statistics
        num_features = sae_target.W_dec.shape[0]
        after_stats = {
            'sum_activations': np.zeros(num_features),
            'count_positive': np.zeros(num_features),
            'sample_count': 0
        }
        
        # Forward propagation with intervention (comparing against precomputed baseline activations)
        for sample_idx in range(len(test_dataset)):
            # Check if baseline activation exists for this sample
            if sample_idx not in baseline_activations[target_layer]:
                continue
                
            activation_cache.clear()
            
            input_text = test_dataset[sample_idx]['question']
            tokens = model.to_tokens(input_text)
            batch_size, seq_len = tokens.shape
            query_pos = seq_len - 1
            
            with torch.no_grad():
                with model.hooks(fwd_hooks=intervention_hooks):
                    _ = model(tokens)
            
            cache_key = f'layer_{target_layer}_activation'
            if cache_key not in activation_cache:
                continue
            
            activation = activation_cache[cache_key]
            query_activation = activation[0, query_pos, :]
            
            with torch.no_grad():
                feature_activations = sae_target.encode(query_activation.unsqueeze(0))
            
            # Fix: Convert BFloat16 to Float32 before converting to NumPy
            feature_activations_np = feature_activations[0].cpu().float().numpy()
            after_stats['sum_activations'] += feature_activations_np
            after_stats['count_positive'] += (feature_activations_np > 0).astype(float)
            after_stats['sample_count'] += 1
        
        # Calculate statistical results
        sample_count = after_stats['sample_count']
        if sample_count == 0:
            print(f"Layer {target_layer} has no valid samples, skipping.")
            # Clean up SAE for the current layer
            del sae_target
            torch.cuda.empty_cache()
            gc.collect()
            continue
        
        # Compare with precomputed baseline activations
        # Calculate statistics for baseline activations
        baseline_feature_activations = []
        for sample_idx in baseline_activations[target_layer]:
            activation_vector = torch.tensor(baseline_activations[target_layer][sample_idx]).to(device)
            
            with torch.no_grad():
                feature_act = sae_target.encode(activation_vector.unsqueeze(0))
            
            # Fix: Convert BFloat16 to Float32 before converting to NumPy
            baseline_feature_activations.append(feature_act[0].cpu().float().numpy())
        
        baseline_activations_array = np.array(baseline_feature_activations)
        avg_activation_before = np.mean(baseline_activations_array, axis=0)
        frequency_before = np.mean(baseline_activations_array > 0, axis=0)
        
        # Calculate post-intervention statistics
        avg_activation_after = after_stats['sum_activations'] / sample_count
        frequency_after = after_stats['count_positive'] / sample_count
        
        activation_diff = avg_activation_after - avg_activation_before
        frequency_diff = frequency_after - frequency_before
        
        # Create feature change list
        feature_changes = []
        for feature_idx in range(len(avg_activation_before)):
            feature_changes.append({
                'feature_index': feature_idx,
                'avg_activation_before': avg_activation_before[feature_idx],
                'avg_activation_after': avg_activation_after[feature_idx],
                'activation_diff': activation_diff[feature_idx],
                'frequency_before': frequency_before[feature_idx],
                'frequency_after': frequency_after[feature_idx],
                'frequency_diff': frequency_diff[feature_idx],
                'activation_diff_positive': max(0, activation_diff[feature_idx]),  # Keep only positive impact
                'frequency_diff_positive': max(0, frequency_diff[feature_idx])     # Keep only positive impact
            })
        
        # Convert to DataFrame for sorting
        df_changes = pd.DataFrame(feature_changes)
        
        # Modification: Only count positive impacts, sorted by positive difference.
        top_activation_diff = df_changes.nlargest(top_k_features, 'activation_diff_positive')
        top_frequency_diff = df_changes.nlargest(top_k_features, 'frequency_diff_positive')
        
        # Filter out features with positive impact equal to 0 (i.e., no positive impact)
        top_activation_diff = top_activation_diff[top_activation_diff['activation_diff_positive'] > 0]
        top_frequency_diff = top_frequency_diff[top_frequency_diff['frequency_diff_positive'] > 0]
        
        final_results[target_layer] = {
            'sample_count': sample_count,
            'top_activation_diff': top_activation_diff.to_dict('records'),
            'top_frequency_diff': top_frequency_diff.to_dict('records'),
            'summary_stats': {
                'max_positive_activation_diff': float(np.max(activation_diff[activation_diff > 0])) if np.any(activation_diff > 0) else 0.0,
                'mean_positive_activation_diff': float(np.mean(activation_diff[activation_diff > 0])) if np.any(activation_diff > 0) else 0.0,
                'num_positive_activation_features': int(np.sum(activation_diff > 0)),
                'max_positive_frequency_diff': float(np.max(frequency_diff[frequency_diff > 0])) if np.any(frequency_diff > 0) else 0.0,
                'mean_positive_frequency_diff': float(np.mean(frequency_diff[frequency_diff > 0])) if np.any(frequency_diff > 0) else 0.0,
                'num_positive_frequency_features': int(np.sum(frequency_diff > 0)),
                'total_features': len(activation_diff)
            }
        }
        
        # Clean up SAE for the current layer
        del sae_target
        torch.cuda.empty_cache()
        gc.collect()

    return final_results

def main(inter_layer, top_k_features=10):
    """
    Main function: Batch process the top K features of the specified layer.
    """
    # Configuration parameters
    model_layers = 36  # end analysis at this layer (inclusive)
    analysis_top_k = 5  # Top N features to analyze per layer

    print(f"Starting batch analysis of top {top_k_features} features for layer {inter_layer}")

    # Load feature list
    feature_list = load_feature_list(inter_layer, top_k_features)
    if not feature_list:
        print(f"Error: Unable to load feature list for layer {inter_layer}")
        return

    # Load test data
    from datasets import load_dataset
    def load_qa_data(path):
        dataset = load_dataset("json", data_files=path, split='train')
        return [data for data in dataset]
    
    test_dataset = load_qa_data('pos_neg/choose/neg.jsonl')[:10]
    print(f"Loaded {len(test_dataset)} test samples.")

    # Load model (load once, reuse)
    print("Loading model...")
    model = HookedSAETransformer.from_pretrained_no_processing("google/gemma-2-9b", dtype=torch.bfloat16, device=device)
    
    # Pre-load intervention layer SAE (load once)
    print("Loading intervention layer SAE...")
    sae_inter = SAE.from_pretrained(
        release="gemma-scope-9b-pt-res-canonical",
        sae_id=f"layer_{inter_layer}/width_131k/canonical",
        device="cuda"
    )
    
    # Define target layer range
    target_layers = list(range(inter_layer, model_layers+1))
    print(f"Target layer range: {target_layers}")
    
    # Precompute baseline activations without intervention (compute once)
    baseline_activations = precompute_baseline_activations(model, test_dataset, target_layers)
    
    # Batch analyze each feature
    for i, feature_id in enumerate(feature_list):
        print(f"\nProgress: {i+1}/{len(feature_list)} - Feature {feature_id}")
        
        try:
            # Analyze a single feature (using pre-loaded intervention SAE and baseline activations)
            feature_results = analyze_single_feature(
                inter_layer, feature_id, model, test_dataset, 
                baseline_activations, sae_inter, target_layers,
                analysis_top_k
            )
            
            # Save intermediate results (each feature saved separately)
            os.makedirs('sae_feature_intervention_analysis', exist_ok=True)
            output_file = f"sae_feature_intervention_analysis/inter_layer_{inter_layer}_feature_{feature_id}_across_layers.json"
            
            def convert_to_serializable(obj):
                if isinstance(obj, (np.float32, np.float64)):
                    return float(obj)
                elif isinstance(obj, (np.int32, np.int64)):
                    return int(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                elif isinstance(obj, torch.Tensor):
                    return obj.cpu().numpy().tolist()
                elif isinstance(obj, dict):
                    return {key: convert_to_serializable(value) for key, value in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [convert_to_serializable(item) for item in obj]
                elif isinstance(obj, (int, float, str, bool)) or obj is None:
                    return obj
                else:
                    return str(obj)
            
            serializable_results = convert_to_serializable(feature_results)
            with open(output_file, 'w', encoding='utf-8') as fp:
                json.dump(serializable_results, fp, ensure_ascii=False, indent=2)
            print(f"Results for feature {feature_id} saved.")
            
        except Exception as e:
            print(f"Error analyzing feature {feature_id}: {e}")
        
        # Force clean GPU memory (but keep the pre-loaded intervention SAE and model)
        torch.cuda.empty_cache()
        gc.collect()
    
    
    # Clean up pre-loaded SAE and model
    del sae_inter
    del model
    torch.cuda.empty_cache()
    gc.collect()
    
    print("\nBatch analysis completed!")
    
    return 1

# %%
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='SAE Feature Batch Intervention Analysis')
    parser.add_argument('--layer', type=int, required=True, help='Layer number to intervene on.')
    parser.add_argument('--top_k', type=int, default=5, help='Number of top K features to analyze.')
    
    args = parser.parse_args()
    
    main(args.layer, args.top_k)

# Usage example:
# nohup python -u feature_impact_pattern.py --layer 27 --top_k 5 >> feature_impact_pattern.out 2>&1 &