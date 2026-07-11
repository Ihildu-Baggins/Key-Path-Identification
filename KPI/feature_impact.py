# -*- coding: utf-8 -*-
"""
显存影响:
- Baseline 前向和编码阶段会增加峰值显存（与 batch_size 成正比）
- 干预阶段显存占用与原脚本相同（逐个样本）
- 干预后 SAE 编码阶段：需暂存所有干预后激活，峰值略增
- 若 OOM，请调低 --batch_size（如 16, 8, 4）
"""
import os
import argparse
import json
os.environ['CUDA_VISIBLE_DEVICES'] = '1'
os.environ['HF_ENDPOINT'] = "https://hf-mirror.com"
os.environ["HF_TOKEN"] = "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"
device = 'cuda'
import gc
import time
from functools import partial

from sae_lens import SAE, HookedSAETransformer
import torch
import numpy as np
import pandas as pd

all_time = 0.0


def convert_to_serializable(obj):
    """统一的数据序列化函数。"""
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


def load_feature_list_with_values(layer_num, top_k=10, values_file="feature_list/mutual_list_with_values.json"):
    """从预计算 JSON 加载特征列表及其 max activation values。"""
    try:
        with open(values_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        layer_str = str(layer_num)
        if layer_str not in data:
            print(f"Error: Layer {layer_num} not found in {values_file}")
            return []
        feature_entries = data[layer_str][:top_k]
        result = [(int(entry[0]), float(entry[1])) for entry in feature_entries]
        print(f"Layer {layer_num} top {top_k} features loaded from {values_file}")
        return result
    except FileNotFoundError:
        print(f"Error: File {values_file} does not exist.")
        return []
    except Exception as e:
        print(f"Error loading feature list: {e}")
        return []


def last_token_steering(activations, hook, steering_vector, strength=2.0):
    """单个样本的 last token steering。"""
    batch_size, seq_len, hidden_size = activations.shape
    intervention_mask = torch.zeros(batch_size, seq_len, 1, device=activations.device)
    intervention_mask[:, -1, :] = 1.0
    intervention = strength * intervention_mask * (steering_vector.unsqueeze(0).to(activations.device))
    return activations + intervention


def precompute_baseline_activations_batched(model, all_tokens, actual_lengths, target_layers, batch_size=32):
    """Batch 预计算 baseline 激活。"""
    print(f"Precomputing baseline activations (batch_size={batch_size})...")
    baseline_activations = {layer: {} for layer in target_layers}
    num_samples = all_tokens.shape[0]

    for start in range(0, num_samples, batch_size):
        end = min(start + batch_size, num_samples)
        batch_tokens = all_tokens[start:end]
        batch_lengths = actual_lengths[start:end]

        activation_cache = {}

        def create_activation_cache_hook(layer_idx, lengths):
            def cache_activation_hook(activation, hook):
                batch_size_curr = activation.shape[0]
                batch_indices = torch.arange(batch_size_curr, device=activation.device)
                activation_cache[f'layer_{layer_idx}_activation'] = activation[batch_indices, lengths, :].detach().clone()
            return cache_activation_hook

        baseline_hooks = []
        for layer_idx in target_layers:
            capture_hook = create_activation_cache_hook(layer_idx, batch_lengths)
            baseline_hooks.append(('blocks.' + str(layer_idx) + '.hook_resid_post', capture_hook))

        with torch.no_grad():
            with model.hooks(fwd_hooks=baseline_hooks):
                _ = model(batch_tokens)

        for layer_idx in target_layers:
            cache_key = f'layer_{layer_idx}_activation'
            if cache_key in activation_cache:
                cached = activation_cache[cache_key]
                cached_cpu = cached.cpu().float().numpy()
                for b in range(end - start):
                    sample_idx = start + b
                    baseline_activations[layer_idx][sample_idx] = cached_cpu[b]

        del activation_cache
        torch.cuda.empty_cache()

    print(f"Baseline activation computation completed. Total samples: {num_samples}")
    return baseline_activations


def analyze_single_feature(inter_layer, inter_feature, max_act_value, model, test_dataset,
                           baseline_activations, sae_inter, target_layers, top_k_features=10):
    """
    分析单个特征的干预效果。

    流程:
    1. 逐个样本进行干预前向传播（保证因果正确性）
    2. 收集所有干预后的激活向量
    3. 一次性 Batch SAE 编码所有干预后激活
    """
    steer_vector = sae_inter.W_dec[inter_feature] * max_act_value
    steering_hook = partial(last_token_steering, steering_vector=steer_vector)
    steer_hook = [('blocks.' + str(inter_layer) + '.hook_resid_post', steering_hook)]

    final_results = {}

    for target_layer in target_layers:
        try:
            sae_target = SAE.from_pretrained(
                release="gemma-scope-9b-pt-res-canonical",
                sae_id=f"layer_{target_layer}/width_131k/canonical",
                device="cuda"
            )
        except Exception as e:
            print(f"Failed to load SAE for layer {target_layer}: {e}")
            continue

        # ========== 阶段1: 逐个样本干预前向传播，收集激活 ==========
        after_activations = []  # 收集所有干预后的激活向量

        for sample_idx in range(len(test_dataset)):
            if sample_idx not in baseline_activations[target_layer]:
                continue

            input_text = test_dataset[sample_idx]['question']
            tokens = model.to_tokens(input_text)
            batch_size, seq_len = tokens.shape
            query_pos = seq_len - 1

            activation_cache = {}

            def create_activation_cache_hook(layer_idx):
                def cache_activation_hook(activation, hook):
                    activation_cache[f'layer_{layer_idx}_activation'] = activation.detach().clone()
                return cache_activation_hook

            capture_hook = create_activation_cache_hook(target_layer)
            intervention_hooks = steer_hook + [('blocks.' + str(target_layer) + '.hook_resid_post', capture_hook)]

            with torch.no_grad():
                with model.hooks(fwd_hooks=intervention_hooks):
                    _ = model(tokens)

            cache_key = f'layer_{target_layer}_activation'
            if cache_key not in activation_cache:
                continue

            activation = activation_cache[cache_key]
            query_activation = activation[0, query_pos, :]
            after_activations.append(query_activation)

        sample_count = len(after_activations)
        if sample_count == 0:
            del sae_target
            torch.cuda.empty_cache()
            gc.collect()
            continue

        # ========== 阶段2: Batch SAE 编码所有干预后激活（优化点）==========
        after_stack = torch.stack(after_activations)  # [sample_count, hidden_dim]

        with torch.no_grad():
            feature_activations = sae_target.encode(after_stack)  # [sample_count, num_features]

        feature_activations_np = feature_activations.cpu().float().numpy()
        after_stats = {
            'sum_activations': feature_activations_np.sum(axis=0),
            'count_positive': (feature_activations_np > 0).sum(axis=0),
            'sample_count': sample_count
        }

        # ========== 阶段3: Batch SAE 编码 Baseline 激活（优化点）==========
        baseline_indices = sorted(baseline_activations[target_layer].keys())
        baseline_stack = np.stack([baseline_activations[target_layer][idx] for idx in baseline_indices])
        baseline_tensor = torch.tensor(baseline_stack).to(device)

        with torch.no_grad():
            baseline_feature_activations = sae_target.encode(baseline_tensor)

        baseline_activations_array = baseline_feature_activations.cpu().float().numpy()
        avg_activation_before = baseline_activations_array.mean(axis=0)
        frequency_before = (baseline_activations_array > 0).mean(axis=0)

        # 计算 post-intervention 统计
        avg_activation_after = after_stats['sum_activations'] / sample_count
        frequency_after = after_stats['count_positive'] / sample_count

        activation_diff = avg_activation_after - avg_activation_before
        frequency_diff = frequency_after - frequency_before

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
                'activation_diff_positive': max(0, activation_diff[feature_idx]),
                'frequency_diff_positive': max(0, frequency_diff[feature_idx])
            })

        df_changes = pd.DataFrame(feature_changes)

        top_activation_diff = df_changes.nlargest(top_k_features, 'activation_diff_positive')
        top_frequency_diff = df_changes.nlargest(top_k_features, 'frequency_diff_positive')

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

        del sae_target
        torch.cuda.empty_cache()
        gc.collect()

    return final_results


def main(inter_layer, top_k_features=10, values_file="feature_list/mutual_list_with_values.json", batch_size=32):
    """主函数。"""
    model_layers = 36
    analysis_top_k = 5

    feature_list = load_feature_list_with_values(inter_layer, top_k_features, values_file)
    if not feature_list:
        return

    from datasets import load_dataset
    def load_qa_data(path):
        dataset = load_dataset("json", data_files=path, split='train')
        return [data for data in dataset]

    test_dataset = load_qa_data('pos_neg/choose/neg.jsonl')[:10]
    num_samples = len(test_dataset)
    print(f"Loaded {num_samples} test samples.")

    print("Loading model...")
    model = HookedSAETransformer.from_pretrained_no_processing(
        "google/gemma-2-9b", dtype=torch.bfloat16, device=device
    )

    print("Loading intervention layer SAE...")
    sae_inter = SAE.from_pretrained(
        release="gemma-scope-9b-pt-res-canonical",
        sae_id=f"layer_{inter_layer}/width_131k/canonical",
        device="cuda"
    )

    # 一次性 Tokenize 所有样本
    questions = [d['question'] for d in test_dataset]
    tokenized = model.tokenizer(questions, padding=True, truncation=True, return_tensors="pt")
    all_tokens = tokenized.input_ids.to(device)
    attention_mask = tokenized.attention_mask.to(device)
    actual_lengths = attention_mask.sum(dim=1) - 1

    target_layers = list(range(inter_layer, model_layers + 1))

    # Batch 预计算 baseline 激活
    baseline_activations = precompute_baseline_activations_batched(
        model, all_tokens, actual_lengths, target_layers, batch_size=batch_size
    )

    # 逐个特征分析
    for i, (feature_id, max_act_value) in enumerate(feature_list):
        print(f"\nProgress: {i+1}/{len(feature_list)} - Feature {feature_id} (max_act={max_act_value:.4f})")

        try:
            feature_results = analyze_single_feature(
                inter_layer, feature_id, max_act_value, model, test_dataset,
                baseline_activations, sae_inter, target_layers, analysis_top_k
            )

            os.makedirs('sae_feature_intervention_analysis', exist_ok=True)
            output_file = f"sae_feature_intervention_analysis/inter_layer_{inter_layer}_feature_{feature_id}_across_layers.json"

            serializable_results = convert_to_serializable(feature_results)
            with open(output_file, 'w', encoding='utf-8') as fp:
                json.dump(serializable_results, fp, ensure_ascii=False, indent=2)
            print(f"Results for feature {feature_id} saved.")

        except Exception as e:
            print(f"Error analyzing feature {feature_id}: {e}")
            import traceback
            traceback.print_exc()
            continue

        torch.cuda.empty_cache()
        gc.collect()

    del sae_inter
    del model
    torch.cuda.empty_cache()
    gc.collect()

    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='SAE Feature Batch Intervention Analysis v3 (Batch Baseline + Per-sample Intervention + Batch SAE Encode)')
    parser.add_argument('--layer', type=int, required=True, help='Layer number to intervene on.')
    parser.add_argument('--top_k', type=int, default=5, help='Number of top K features to analyze.')
    parser.add_argument('--values_file', type=str, default='feature_list/mutual_list_with_values.json',
                        help='Path to the JSON file containing precomputed max activation values.')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for baseline precomputation. Default: 32. Reduce to 16/8/4 if OOM.')

    args = parser.parse_args()
    start_time = time.time()
    main(args.layer, args.top_k, args.values_file, args.batch_size)
    end_time = time.time()
    print(f"Total time: {end_time - start_time:.2f}s")

# Usage example:
# nohup python -u feature_impact_v3.py --layer 27 --top_k 5 --batch_size 32 >> v3.out 2>&1 &
# 若显存不足: nohup python -u feature_impact_v3.py --layer 27 --top_k 5 --batch_size 8 >> v3.out 2>&1 &