import os
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from spare.datasets.function_extraction_datasets import EncodeREODQADataset
from spare.patch_utils import InspectOutputContext
from spare.utils import PROJ_DIR, init_frozen_language_model
from spare.sae_repe_utils import load_dataset_and_memorised_set, load_grouped_prompts
import torch
import logging
import argparse
import json
import shutil

logging.basicConfig(
    format="%(asctime)s - %(levelname)s %(name)s %(lineno)s: %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
)
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)

def limit_dataset_examples(data, memorised_set, max_examples, preserve_idx=False):
    if max_examples is None:
        return data, memorised_set
    truncated = data[:max_examples]
    if isinstance(memorised_set, torch.Tensor):
        memorised_set = memorised_set.tolist()

    if preserve_idx:
        kept_ids = {item["idx"] for item in truncated}
        memorised_set = [idx for idx in memorised_set if idx in kept_ids]
        return truncated, memorised_set

    idx_mapping = {}
    for new_idx, item in enumerate(truncated):
        idx_mapping[item["idx"]] = new_idx
        item["idx"] = new_idx
    memorised_set = [idx_mapping[idx] for idx in memorised_set if idx in idx_mapping]
    return truncated, memorised_set

class PosNegPromptDataset(Dataset):
    """
    Build prompts directly from choose/pos.jsonl & choose/neg.jsonl where labels are pre-defined.
    """

    def __init__(self, tokenizer, data, max_examples_per_label=None):
        self.tokenizer = tokenizer
        self.samples = []
        context_idx = 0
        parameter_idx = 0
        label_counts = {"pos": 0, "neg": 0}
        for item in data:
            label = item.get("label")
            if label == "pos":
                if max_examples_per_label is not None and label_counts["pos"] >= max_examples_per_label:
                    continue
                label_key = "use_context_idx"
                label_idx = context_idx
                context_idx += 1
                label_counts["pos"] += 1
            elif label == "neg":
                if max_examples_per_label is not None and label_counts["neg"] >= max_examples_per_label:
                    continue
                label_key = "use_parameter_idx"
                label_idx = parameter_idx
                parameter_idx += 1
                label_counts["neg"] += 1
            else:
                continue

            prompt = self._build_prompt(item)
            self.samples.append({
                "prompt": prompt,
                "label_key": label_key,
                "label_idx": label_idx,
            })

    @staticmethod
    def _build_prompt(item):
        context = item.get("context") or item.get("sub_context") or item.get("org_context") or ""
        context = context.strip()
        question = item.get("question", "").strip()
        prompt_parts = []
        if context:
            prompt_parts.append(context)
        prompt_parts.append(f"Question: {question}")
        prompt_parts.append("Answer:")
        return "\n".join(prompt_parts)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        input_ids = self.tokenizer([sample["prompt"]], return_tensors="pt")["input_ids"]
        batch = {"input_ids": input_ids}
        batch[sample["label_key"]] = sample["label_idx"]
        return batch


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_name", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--dataset_path", type=str, default=None,
                        help="directory containing pos.jsonl/neg.jsonl when data_name=posneg")
    parser.add_argument("--memorised_set_data_name", type=str, default=None,
                        help="Optional dataset name to source memorised_set from (e.g., filter_macnoise)")
    parser.add_argument("--memorised_set_dataset_path", type=str, default=None,
                        help="Optional dataset_path for memorised_set source dataset")
    # load data from load_data_name
    parser.add_argument("--load_data_name", type=str, required=True)
    parser.add_argument("--shots_to_encode", type=int, nargs='+', default=None)
    parser.add_argument("--seeds_to_encode", type=int, nargs='+', default=None)
    parser.add_argument("--use_posneg_labels", action="store_true",
                        help="Directly use choose/pos.jsonl & choose/neg.jsonl labels instead of grouped prompts")
    parser.add_argument("--posneg_limit_per_label", type=int, default=2000,
                        help="Number of samples to keep per label when --use_posneg_labels is set")

    # encode data and save to save_hiddens_name
    parser.add_argument("--save_hiddens_name", type=str, required=True)

    return parser.parse_args()


@torch.inference_mode()
def save_grouped_hiddens(tokenizer, model, model_name, data_name, save_hiddens_name,
                         load_data_name, shots_to_encode, seeds_to_encode, dataset_path=None,
                         use_posneg_labels=False, posneg_limit_per_label=None,
                         memorised_set_data_name=None, memorised_set_dataset_path=None):
    num_layers = len(model.model.layers)
    inspect_modules = [f'model.layers.{layer_idx}' for layer_idx in range(num_layers)]

    data, memorised_set = load_dataset_and_memorised_set(data_name, model_name, dataset_path=dataset_path)
    if memorised_set_data_name is not None or memorised_set_dataset_path is not None:
        _src_data, memorised_set = load_dataset_and_memorised_set(
            memorised_set_data_name,
            model_name,
            dataset_path=memorised_set_dataset_path,
        )
    if isinstance(memorised_set, torch.Tensor):
        memorised_set = memorised_set.tolist()
    data_ids = {item["idx"] for item in data}
    if memorised_set:
        memorised_set_in_data = [idx for idx in memorised_set if idx in data_ids]
        logger.info(f"memorised_set in current data: {len(memorised_set_in_data)}/{len(memorised_set)}")
        memorised_set = memorised_set_in_data
    if not memorised_set:
        raise ValueError(
            "memorised_set is empty after loading/filtering. "
            "EncodeREODQADataset requires a non-empty memorised_set to sample demonstrations. "
            "If you provided an external memorised_set source, ensure it is in the same id-space as data."
        )
    data, memorised_set = limit_dataset_examples(data, memorised_set, None)
    print(f"Total data size: {len(data)}; memorised_set size: {len(memorised_set)}")
    if use_posneg_labels:
        if data_name not in ["posneg", "pos_neg", "posneg_local"]:
            raise ValueError("use_posneg_labels mode only supports pos/neg datasets")
        data_dir = dataset_path if dataset_path is not None else os.path.join(PROJ_DIR, "choose")
        posneg_dataset = PosNegPromptDataset(
            tokenizer,
            data,
            max_examples_per_label=posneg_limit_per_label
        )
        dataloader = DataLoader(posneg_dataset, batch_size=1, shuffle=False, collate_fn=lambda batch: batch[0])
        load_files = [
            str(os.path.join(data_dir, "pos.jsonl")),
            str(os.path.join(data_dir, "neg.jsonl")),
        ]
    else:
        if shots_to_encode is None or seeds_to_encode is None:
            raise ValueError("shots_to_encode and seeds_to_encode are required unless --use_posneg_labels is set")
        pred_sub_answer_data, pred_org_answer_data, load_files = load_grouped_prompts(
            model_name,
            load_data_name,
            shots_to_encode,
            seeds_to_encode
        )
        
        encode_re_odqa_dataset = EncodeREODQADataset(
            tokenizer=tokenizer,
            data=data,
            memorised_set=memorised_set,
            data_to_encode=pred_sub_answer_data + pred_org_answer_data,
            demonstration_pool_size=128
        )
        dataloader = encode_re_odqa_dataset.get_dataloader()

    save_dir = PROJ_DIR / "cache_data" / model_name / save_hiddens_name
    os.makedirs(save_dir, exist_ok=True)
    for module in inspect_modules:
        dir_context = save_dir / f"{module}-use-context"
        dir_parameter = save_dir / f"{module}-use-parameter"
        os.makedirs(dir_context, exist_ok=True)
        os.makedirs(dir_parameter, exist_ok=True)

    for batch in tqdm(dataloader, desc="forward and save hiddens"):
        assert len(batch["input_ids"]) == 1  # batch_size = 1
        with InspectOutputContext(model, inspect_modules, False, True) as inspect:
            model(input_ids=batch["input_ids"].cuda(), early_exit_at_layer_idx=num_layers)

            for module in inspect_modules:
                if "use_context_idx" in batch:
                    save_path = save_dir / f"{module}-use-context" / f"{batch['use_context_idx']}"
                else:
                    save_path = save_dir / f"{module}-use-parameter" / f"{batch['use_parameter_idx']}"
                cur_hidden = inspect.catcher[module]
                torch.save(cur_hidden.float().cpu(), save_path)

    for layer_idx in tqdm(range(num_layers), desc="combine hiddens"):
        for use_knowledge in ["use-context", "use-parameter"]:
            cur_paths = os.listdir(save_dir / f"model.layers.{layer_idx}-{use_knowledge}")
            cur_paths = sorted(cur_paths, key=lambda p: int(p))
            hiddens = [torch.load(save_dir / f"model.layers.{layer_idx}-{use_knowledge}" / p) for p in cur_paths]
            hiddens = torch.cat(hiddens)
            torch.save(hiddens, save_dir / f"layer{layer_idx}-{use_knowledge}.pt")
            shutil.rmtree(save_dir / f"model.layers.{layer_idx}-{use_knowledge}")

    json.dump([str(f) for f in load_files], open(save_dir / "load_files.json", "w"), indent=4)


def main():
    args = get_args()
    logger.info(f"\n{json.dumps(vars(args), indent=4)}")
    model_name = os.path.basename(args.model_path)
    model, tokenizer = init_frozen_language_model(args.model_path)

    save_grouped_hiddens(
        tokenizer=tokenizer,
        model=model,
        model_name=model_name,
        data_name=args.data_name,
        save_hiddens_name=args.save_hiddens_name,
        load_data_name=args.load_data_name,
        shots_to_encode=args.shots_to_encode,
        seeds_to_encode=args.seeds_to_encode,
        dataset_path=args.dataset_path,
        use_posneg_labels=args.use_posneg_labels,
        posneg_limit_per_label=args.posneg_limit_per_label,
        memorised_set_data_name=args.memorised_set_data_name,
        memorised_set_dataset_path=args.memorised_set_dataset_path,
    )


if __name__ == '__main__':
    main()


