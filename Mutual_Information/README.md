# Mutual information pipeline: how to run

## First Preparations
1.Here we show the process of Llama-3.1-8B model for Macnoise, which have no [memorized sets](https://github.com/yuzhaouoe/SAE-based-representation-engineering/tree/main/cache_data) from the SPARE Baseline.

2.Please modify the `JumpReLUSAE` class in the `sae-lens` source package to add a `pre_acts` method, in order to prevent the AttributeError. Use `Mutual_Information/jumprelu_sae.py` to replace `/Path_of_your_env/lib/python3.10/site-packages/sae_lens/saes/jumprelu_sae.py`.

3.Place the results of the last step (`pos.jsonl`, `neg.jsonl`, `mem.jsonl` and `filter_Macnoise.json`) in the `Mutual_Information/choose` floder.

Then run
```bash
python MAC_Clean_extraction.py
```
to get filtered results `Mutual_Information/choose/MAC_Clean.json`.




This folder contains an end-to-end pipeline:

1) `spare.group_prompts` → generate grouped prompts and record model behaviour
2) `spare.save_grouped_activations` → run the model and save hidden states per layer
3) `spare.mutual_information_and_expectation` → compute MI/expectation + save per-layer `positive_max`
4) `activations_map.py` → post-process into compact JSON mapping files

## 0) Working directory / cache root

All intermediate artifacts are written under:

`$PROJ_DIR/cache_data/<model_name>/...`

If you run from this directory, the default `PROJ_DIR=./` works. Otherwise:

```bash
export PROJ_DIR=/absolute/path/to/Mutual_Information
```

## 1) Run `spare.group_prompts`
run
```bash
python -m spare.group_prompts \
  --model_path meta-llama/Llama-3.1-8B \
  --save_dir_name grouped_prompts \
  --seeds_to_encode 42 43 44 \
  --k_shot 3\
  --data_name mac_clean \
  --dataset_path choose/MAC_Clean.json \
  --memorised_set_data_name llama_3_1_macnoise \
  --memorised_set_dataset_path choose/mem.jsonl
```

Outputs:

- `cache_data/Llama-3.1-8B/grouped_prompts/<k>shot-seed<seed>-results.json`

Notes:

- `--seeds_to_encode` takes multiple ints (e.g. `42 43 44`).
- alter the `--k_shot` and run multiple times to get more examples for mutual information calculation.

## 2) Run `spare.save_grouped_activations`

This encodes the grouped prompts and saves hidden states per layer.

```bash
python -m spare.save_grouped_activations \
  --data_name mac_clean \
  --dataset_path choose/MAC_Clean.json \
  --memorised_set_data_name llama_3_1_macnoise \
  --memorised_set_dataset_path choose/mem.jsonl \
  --model_path meta-llama/Llama-3.1-8B \
  --load_data_name grouped_prompts \
  --shots_to_encode 3 4 5 \
  --seeds_to_encode 42 43 44 \
  --save_hiddens_name grouped_activations
```

Outputs:

- `cache_data/Llama-3.1-8B/grouped_activations/layer<idx>-use-context.pt`
- `cache_data/Llama-3.1-8B/grouped_activations/layer<idx>-use-parameter.pt`
- `cache_data/Llama-3.1-8B/grouped_activations/load_files.json`

## 3) Run `spare.mutual_information_and_expectation`

Compute MI/expectation for a specific layer:

```bash
python -m spare.mutual_information_and_expectation \
  --num_proc 8 \
  --data_name mac_clean \
  --model_path meta-llama/Llama-3.1-8B \
  --load_hiddens_name grouped_activations \
  --layer_idx 23 \
  --mutual_information_save_name mutual_information \
  --minmax_normalisation
```

To run multiple layers, just repeat the command with different `--layer_idx` values (e.g. 13, 14, 15...).

Outputs per layer:

- `cache_data/Llama-3.1-8B/mutual_information/layer-<idx> mi_expectation.pt`
- `cache_data/Llama-3.1-8B/mutual_information/layer-<idx>_positive_max.pt`

## 4) Run `activations_map.py`

This reads the per-layer `mi_expectation.pt` + `*_positive_max.pt` and produces 3 JSON files:

```bash
python activations_map.py \
  --model-path meta-llama/Llama-3.1-8B \
  --layer-ids 23 \
  --select-topk-proportion 0.01
```

Outputs (default, relative to `PROJ_DIR`):

- `lid_use_context_indices.json` : only feature ids ranked by mutual information (feature list in the [attention](https://github.com/Ihildu-Baggins/Key-Path-Identification/tree/main/attention_enhancment/feature_list) and [KPI](https://github.com/Ihildu-Baggins/Key-Path-Identification/tree/main/KPI/feature_list) parts for Gemma-2-9B and Llama-3.1-8B. For their max activations can be acquired by API of [neuronpedia](https://github.com/Ihildu-Baggins/Key-Path-Identification/blob/main/single_steering/gemma/steer_para.py)).
- `positive_max_all_by_layer.json` : feature ids and corresponding max activations ranked by max activations.
- `mapped_layer_data.json` : feature ids and corresponding max activations ranked by mutual information (feature list for Llama-3-8B).

You can override output locations with:

- `--lid-use-context-indices-path ...`
- `--positive-max-all-by-layer-path ...`
- `--mapped-layer-data-path ...`

## Requirements / runtime

- These scripts assume a CUDA GPU is available (the model is moved to `.cuda()` in `spare.utils.init_frozen_language_model`).
- Dependencies include: `torch`, `transformers`, `datasets`, `scikit-learn`, `tqdm`.
