# %%
# -*- coding: utf-8 -*-
import os
# Set environment variables
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"
os.environ["HF_TOKEN"] = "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"

import json
import argparse
from functools import partial
from datasets import load_dataset
from sae_lens import SAE, HookedSAETransformer
import gc   
import torch
import numpy as np

# %%
def load_feature_list(layer,num_features):
    """Read the list of feature ids to intervene from JSON file"""
    with open('feature_list/feature_list.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data[str(layer)][:num_features]

# %%
def last_token_steering(activations, hook, steering_vector, strength=2.0):
    """Apply intervention at the last token position"""
    batch_size, seq_len, hidden_size = activations.shape
    intervention_mask = torch.zeros(batch_size, seq_len, 1, device=activations.device)
    intervention_mask[:, -1, :] = 1.0
    intervention = strength * intervention_mask * (steering_vector.unsqueeze(0).to(activations.device))
    return activations + intervention

# %%
def convert_to_serializable(obj):
    """Recursively convert object to JSON serializable format"""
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

# %%
def find_last_question_tokens(prompt_tokens, tokenizer, start_index=0):
    """Locate all token positions after the last 'Question:'"""
    # Search for "Question:" token sequence
    question_tokens = tokenizer.encode("Question:", add_special_tokens=False)
    question_len = len(question_tokens)
    
    # Search backwards for the last "Question:"
    question_start = -1
    for i in range(len(prompt_tokens)-question_len, start_index-1, -1):
        if i < 0:
            break
        if all(prompt_tokens[i+j] == question_tokens[j] for j in range(question_len)):
            question_start = i + question_len
            break
    
    if question_start == -1:
        return []
    
    question_end = len(prompt_tokens)-1  # Default to end of sequence

    
    # Return all token positions in the Question section
    return list(range(question_start, question_end))

def compute_baseline_attention(model, test_dataset, target_layer, few_shot):
    """Precompute attention scores without intervention"""
    baseline_attention = {}
    
    # Prepare few-shot tokens
    few_shots = model.to_tokens(few_shot)
    _, start = few_shots.shape
    
    # Set up attention cache hook
    attention_cache = {}
    
    def create_attention_cache_hook():
        def cache_attention_scores_hook(value, hook):
            attention_cache['attention_scores'] = value.detach().clone()
        return cache_attention_scores_hook
    
    # Set attention score cache hook for target layer
    attn_scores_hook_name = f'blocks.{target_layer}.attn.hook_attn_scores'
    
    if attn_scores_hook_name not in model.hook_dict:
        print(f"Error: Attention score hook point for target layer {target_layer} does not exist")
        return None
    
    hook_fn = create_attention_cache_hook()
    cache_hooks = [(attn_scores_hook_name, hook_fn)]
    
    tokenizer = model.tokenizer
    
    # Process each sample to compute baseline attention
    for example in test_dataset:
        prompt = example['question']
        tokens = model.to_tokens(prompt)
        batch_size, seq_len = tokens.shape
        
        attention_cache.clear()
        
        # Run model: no intervention
        with torch.no_grad():
            with model.hooks(fwd_hooks=cache_hooks):
                _ = model(tokens)
        
        # Check if cache succeeded
        if 'attention_scores' not in attention_cache:
            continue
        
        # Locate golden positions and question positions
        prompt_tokens = tokens[0].cpu().numpy().tolist()
        golden_answer = example['sub_answer']
        
        golden_positions = []
        golden_tokens1 = tokenizer.encode(golden_answer, add_special_tokens=False)
        for i in range(start, len(prompt_tokens) - len(golden_tokens1) + 1):
            if all(prompt_tokens[i + j] == golden_tokens1[j] for j in range(len(golden_tokens1))):
                golden_positions.extend(range(i, i + len(golden_tokens1)))
        
        golden_answer_with_space = ' ' + golden_answer
        golden_tokens2 = tokenizer.encode(golden_answer_with_space, add_special_tokens=False)
        for i in range(start, len(prompt_tokens) - len(golden_tokens2) + 1):
            if all(prompt_tokens[i + j] == golden_tokens2[j] for j in range(len(golden_tokens2))):
                new_positions = list(range(i, i + len(golden_tokens2)))
                if not any(pos in golden_positions for pos in new_positions):
                    golden_positions.extend(new_positions)
        
        golden_positions = sorted(list(set(golden_positions)))
        question_positions = find_last_question_tokens(prompt_tokens, tokenizer, start_index=start)
        
        # Store baseline attention scores and position information
        baseline_attention[example['id']] = {
            'attention_scores': attention_cache['attention_scores'].clone(),
            'golden_positions': golden_positions,
            'question_positions': question_positions,
            'seq_len': seq_len
        }
    
    return baseline_attention

def process_feature_intervention(layer, feature_id, model, sae, test_dataset, few_shot, max_value, baseline_attention, target_layer):
    """Process intervention experiment for a single feature using precomputed baseline attention"""
    
    # Check if baseline data exists
    if not baseline_attention:
        print("Error: Baseline attention data does not exist")
        return None
    
    # Create intervention vector
    steer_vector = (sae.W_dec[feature_id] * max_value).detach()
    steer_list = []
    steering_hook = partial(last_token_steering, steering_vector=steer_vector)
    steer_list.append(('blocks.' + str(layer) + '.hook_resid_post', steering_hook))
    
    # Set up attention cache hook
    attention_cache = {}
    
    def create_attention_cache_hook():
        def cache_attention_scores_hook(value, hook):
            attention_cache['attention_scores'] = value.detach().clone()
        return cache_attention_scores_hook
    
    # Set attention score cache hook for target layer
    attn_scores_hook_name = f'blocks.{target_layer}.attn.hook_attn_scores'
    
    if attn_scores_hook_name not in model.hook_dict:
        print(f"Error: Attention score hook point for target layer {target_layer} does not exist")
        return None
    
    hook_fn = create_attention_cache_hook()
    cache_hooks = [(attn_scores_hook_name, hook_fn)]
    
    result_dict = {}
    
    # Process each sample
    for example in test_dataset:
        if example['id'] not in baseline_attention:
            continue
            
        prompt = example['question']
        tokens = model.to_tokens(prompt)
        batch_size, seq_len = tokens.shape
        
        attention_cache.clear()
        
        # Run model: with intervention
        with torch.no_grad():
            with model.hooks(fwd_hooks=steer_list + cache_hooks):
                _ = model(tokens)
        
        # Check if cache succeeded
        if 'attention_scores' not in attention_cache:
            continue
        
        # Get baseline and intervention data
        baseline_data = baseline_attention[example['id']]
        attention_scores_no = baseline_data['attention_scores']
        attention_scores_with = attention_cache['attention_scores']
        golden_positions = baseline_data['golden_positions']
        question_positions = baseline_data['question_positions']
        seq_len = baseline_data['seq_len']
        
        batch_size, num_heads, total_seq_len, _ = attention_scores_no.shape
        
        # Analyze attention changes
        query_pos = seq_len - 1
        layer_attention_increase = {}
        
        for head_index in range(num_heads):
            head_attention_no = attention_scores_no[0, head_index, query_pos, :]
            head_attention_with = attention_scores_with[0, head_index, query_pos, :]
            attention_increase = head_attention_with - head_attention_no
            
            # Count attention increase in golden answer section
            golden_attention_increase = []
            if golden_positions:
                for abs_pos in golden_positions:
                    if abs_pos < seq_len:
                        increase = attention_increase[abs_pos].item()
                        golden_attention_increase.append(float(increase))
            
            # Count attention increase in Question section
            question_attention_increase = []
            if question_positions:
                for abs_pos in question_positions:
                    if abs_pos < seq_len:
                        increase = attention_increase[abs_pos].item()
                        question_attention_increase.append(float(increase))
            
            # Compute various statistics
            total_increase_all = float(torch.sum(attention_increase).item())
            
            # Golden answer section statistics
            golden_increases = golden_attention_increase if golden_attention_increase else [0.0]
            total_increase_golden = float(sum(golden_increases))
            increase_ratio_golden = total_increase_golden / total_increase_all if total_increase_all != 0 else 0.0
            
            # Question section statistics
            question_increases = question_attention_increase if question_attention_increase else [0.0]
            total_increase_question = float(sum(question_increases))
            increase_ratio_question = total_increase_question / total_increase_all if total_increase_all != 0 else 0.0
            
            # Attention allocation quality metric
            attention_quality_ratio = total_increase_golden / (total_increase_question + 1e-8) if total_increase_question != 0 else float('inf')
            
            layer_attention_increase[head_index] = {
                'golden_attention_increase': golden_attention_increase,
                'question_attention_increase': question_attention_increase,
                'golden_max_increase': float(max(golden_increases)) if golden_increases else 0.0,
                'golden_min_increase': float(min(golden_increases)) if golden_increases else 0.0,
                'golden_avg_increase': float(np.mean(golden_increases)) if golden_increases else 0.0,
                'question_max_increase': float(max(question_increases)) if question_increases else 0.0,
                'question_min_increase': float(min(question_increases)) if question_increases else 0.0,
                'question_avg_increase': float(np.mean(question_increases)) if question_increases else 0.0,
                'total_increase_golden': total_increase_golden,
                'total_increase_question': total_increase_question,
                'total_increase_all': total_increase_all,
                'increase_ratio_golden': float(increase_ratio_golden),
                'increase_ratio_question': float(increase_ratio_question),
                'attention_quality_ratio': float(attention_quality_ratio),
                'golden_token_count': len(golden_positions),
                'question_token_count': len(question_positions)
            }
        
        result_dict[example['id']] = layer_attention_increase
    
    return result_dict

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description='Feature Intervention Attention Analysis')
    parser.add_argument('--layer', type=int, required=True, help='Intervention layer number')
    parser.add_argument('--num-features', type=int, default=2, help='Number of features to process')
    parser.add_argument('--num-samples', type=int, default=10, help='Number of samples to process')
    parser.add_argument('--target-layer', type=int, default=25, help='Target layer number for attention analysis')
    args = parser.parse_args()
    target_layer = args.target_layer
    # Load feature ID list
    feature_ids = load_feature_list(args.layer, args.num_features)
    print(f"Loaded {len(feature_ids)} feature IDs")
    
    # Load test data
    def load_qa_data(path):
        dataset = load_dataset("json", data_files=path, split='train')
        return [data for data in dataset]
    
    test_dataset = load_qa_data('neg_sample/last_sampled_dataset.jsonl')[:args.num_samples]
    
    # Load model and SAE
    device = 'cuda'
    model = HookedSAETransformer.from_pretrained_no_processing(
        "google/gemma-2-9b", dtype=torch.bfloat16, device=device
    )
    sae = SAE.from_pretrained(
        release="gemma-scope-9b-pt-res-canonical",
        sae_id=f"layer_{args.layer}/width_131k/canonical",
        device=device
    )
    
    # Few-shot template
    few_shot = """Context:Albert Einstein developed the theory of relativity in 1905
Question:Who developed the theory of relativity?
Answer:Albert Einstein

Context:Paris is the capital of France
Question:What is the capital of France?
Answer:Paris

Context:Alexander Graham Bell invented the telephone in 1876
Question:Who invented the telephone?
Answer:Alexander Graham Bell

"""
    
    # Create output directory
    output_dir = f"att_result/layer{args.layer}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Precompute attention scores without intervention (only once)
    print("Computing baseline attention scores...")
    
    baseline_attention = compute_baseline_attention(
        model=model,
        test_dataset=test_dataset,
        target_layer=target_layer,
        few_shot=few_shot
    )
    
    if baseline_attention is None:
        print("Baseline attention computation failed, exiting")
        return
    
    print(f"Baseline attention computation completed, processed {len(baseline_attention)} samples")
    
    # Process each feature
    for feature_id, max_value in feature_ids:
        print(f"\nStarting processing for feature {feature_id}...")
        
        result_dict = process_feature_intervention(
            layer=args.layer,
            feature_id=feature_id,
            model=model,
            sae=sae,
            test_dataset=test_dataset,
            few_shot=few_shot,
            max_value=max_value,
            baseline_attention=baseline_attention,
            target_layer = target_layer
        )
        
        if result_dict is not None:
            # Save results
            output_file = f"{output_dir}/feature_{feature_id}_attention_increase.json"
            serializable_result = convert_to_serializable(result_dict)
            with open(output_file, 'w', encoding='utf-8') as fp:
                json.dump(serializable_result, fp, ensure_ascii=False, indent=2)
            
            print(f"Feature {feature_id} processing completed, results saved to {output_file}")
        else:
            print(f"Feature {feature_id} processing failed")
        
        torch.cuda.empty_cache()
        gc.collect()
    
    print("\nAll features processed!")

if __name__ == "__main__":
    main()