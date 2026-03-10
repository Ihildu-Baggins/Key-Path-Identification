# %%
# -*- coding: utf-8 -*-
import os
import argparse
import json

os.environ['CUDA_VISIBLE_DEVICES'] = '1'
device = 'cuda'
import gc

# %%
from sae_lens import HookedSAETransformer
from sparsify import Sae
import torch
# %%
from functools import partial
def last_token_steering(activations, hook, steering_vector, strength=3.00):
    batch_size, seq_len, hidden_size = activations.shape
    # Create intervention mask - only for the last token
    intervention_mask = torch.zeros(batch_size, seq_len, 1, device=activations.device)
    intervention_mask[:, -1, :] = 1.0  # Only the last position is 1
    
    # Apply intervention
    intervention = strength * intervention_mask * (steering_vector.unsqueeze(0).to(activations.device))
    return activations + intervention

# Global variables
sae = None
model = None
tokenizer = None

def load_models(layer):
    """Load model and SAE, only need to execute once"""
    global sae, model, tokenizer
    
    if sae is None:
        print(f"Loading SAE model for layer {layer}...")
        sae = Sae.load_from_hub("EleutherAI/sae-llama-3-8b-32x", hookpoint=f"layers.{layer}")
    
    if model is None:
        print("Loading main model...")
        model = HookedSAETransformer.from_pretrained_no_processing("meta-llama/Meta-Llama-3-8B",dtype=torch.bfloat16,device=device)
        tokenizer = model.tokenizer

def load_feature_list(layer):
    """Load feature list for corresponding layer"""
    with open('feature_list/mutual_list.json', 'r') as f:
        feature_dict = json.load(f)
    
    if str(layer) not in feature_dict:
        raise ValueError(f"Layer {layer} is not in the feature list")
    
    return feature_dict[str(layer)][:10]

def process_single_feature(layer, feature_id, max_value):
    """Process single feature"""
    max_value = float(max_value)
    
    # Create steering vector
    steer_vector = sae.W_dec[feature_id] * max_value
    steering_hook = partial(last_token_steering, steering_vector=steer_vector)
    steer_list = [('blocks.' + str(layer) + '.hook_resid_post', steering_hook)]
    
    print(f"Processing feature: layer {layer}, feature {feature_id}, max_value: {max_value}")
    
    # Load QA data
    from datasets import load_dataset
    def load_qa_data(path):
        dataset = load_dataset("json", data_files=path, split='train')
        data_list = []
        for data in dataset:
            data_list.append(data)
        return data_list
    
    test_dataset = load_qa_data('pos_neg/choose/neg.jsonl')[-200:]
    
    # Execute steering experiment
    from tqdm import tqdm
    for i in tqdm(range(len(test_dataset)), desc=f"Feature {feature_id}"):
        # Encode input text
        input_length = len(test_dataset[i]['question'])
        # Generate text and get logits
        with torch.no_grad():
            with model.hooks(fwd_hooks=steer_list):
                outputs = model.generate(
                    test_dataset[i]['question'],
                    max_new_tokens=16,
                    top_p=1.0,
                    do_sample=False, 
                    use_past_kv_cache=False, 
                    verbose=False
                )

        Q_idx = test_dataset[i]['question'].rindex('Question:')
        A_idx = test_dataset[i]['question'].rindex('Answer:')
        test_dataset[i]['question'] = test_dataset[i]['question'][Q_idx:A_idx-1]
        try:
            A_idx = outputs.rindex('Answer:')
            n_idx = outputs[A_idx:].index('\n\n')
            test_dataset[i]['steer'] = outputs[A_idx:][:n_idx]
            idx = test_dataset[i]['steer'].index(':')
            test_dataset[i]['steer'] = test_dataset[i]['steer'][idx+1:]
        except:
            A_idx = outputs.rindex('Answer:')
            test_dataset[i]['steer'] = outputs[A_idx:]
            idx = test_dataset[i]['steer'].index(':')
            test_dataset[i]['steer'] = test_dataset[i]['steer'][idx+1:]
    
    # Save results
    steer_name = ''
    os.makedirs('steer_result' + steer_name, exist_ok=True)
    
    with open('steer_result' + steer_name + '/steer_' + str(layer) + '_' + str(feature_id) + '_list.json', 'w', encoding='utf-8') as fp:
        json.dump(test_dataset, fp, ensure_ascii=False, indent=2)
    
    print(f"Feature {feature_id} completed! Results saved at: steer_result{steer_name}/steer_{layer}_{feature_id}_list.json")

def main():
    """Main function: process all features for a single layer"""
    parser = argparse.ArgumentParser(description='Execute neural network steering experiment')
    parser.add_argument('--layer', type=int, required=True, help='Layer number to intervene')
    args = parser.parse_args()
    
    # Load feature list for corresponding layer
    feature_list = load_feature_list(args.layer)
    print(f"Layer {args.layer} has {len(feature_list)} features to process")
    # Load model (only once)
    load_models(args.layer)
    
    print(f"Starting to process all features for layer {args.layer}")
    print("=" * 50)
    
    # Process each feature
    for i, (feature_id, max_value) in enumerate(feature_list, 1):
        print(f"\nProgress: {i}/{len(feature_list)}")
        process_single_feature(args.layer, feature_id, max_value)
        
        # Clean up GPU memory (optional, adjust based on memory situation)
        if i % 10 == 0:  # Clean up every 10 features
            torch.cuda.empty_cache()
            gc.collect()
    
    print(f"\nAll features for layer {args.layer} processed!")

if __name__ == "__main__":
    main()
    
# nohup python -u steer_para.py --layer 14 >> steer_para.out 2>&1 &