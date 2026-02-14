# %%
# -*- coding: utf-8 -*-
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
device = 'cuda'
import gc

# %%
from sae_lens import SAE, HookedSAETransformer
import torch
import json

# %%
from functools import partial
def last_token_steering(activations, hook, steering_vector, strength=0.9):
    batch_size, seq_len, hidden_size = activations.shape
    
    intervention_mask = torch.zeros(batch_size, seq_len, 1, device=activations.device)
    intervention_mask[:, -1, :] = 1.0  
    
    intervention = strength * intervention_mask * (steering_vector.unsqueeze(0).to(activations.device))
    return activations + intervention

# %%

feature_dict = dict()
with open('steer_list.json','r',encoding='utf-8') as fp:
    feature_dict = json.load(fp)
    
steer_list = []
for layer,feature_id in feature_dict[0:8]:
    try:
        steer_vector = []
        with open('steer_vector/' + str(layer) + '_' + str(feature_id) +'vector.json' ,'r',encoding='utf-8') as fp:
            steer_vector = torch.Tensor(json.load(fp))
        steering_hook = partial(last_token_steering,steering_vector=steer_vector)
        steer_list.append(('blocks.'+str(layer)+'.hook_resid_post', steering_hook))
    except:
         continue
# %%
print(len(steer_list))
print(steer_list)

# %%
torch.cuda.empty_cache()
gc.collect()

# %%
from datasets import load_dataset
def load_qa_data(path):
    dataset = load_dataset("json", data_files=path,split='train')
    data_list = []
    for data in dataset:
        data_list.append(data)
    return data_list
test_dataset = load_qa_data('neg_sample/last_sampled_dataset.jsonl')[-200:]
# %%
model = HookedSAETransformer.from_pretrained_no_processing("google/gemma-2-9b",dtype=torch.bfloat16,device=device)
tokenizer = model.tokenizer

# %%
from tqdm import tqdm

for i in tqdm(range(len(test_dataset))):
    # 编码输入文本
    input_length = len(test_dataset[i]['question'])
    # 生成文本并获取logits
    with torch.no_grad():
        with model.hooks(fwd_hooks=steer_list):
            outputs =model.generate(test_dataset[i]['question'],
                                    max_new_tokens=16,
                                    top_p = 1.0,
                                    do_sample=False, 
                                    use_past_kv_cache=False, 
                                    verbose=False)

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


os.makedirs('steer_result', exist_ok=True)

# %%
with open('steer_result/steer_gemma_list.json','w',encoding='utf-8') as fp:
    json.dump(test_dataset,fp,ensure_ascii=False,indent=2)
# nohup python -u steer.py >> steer.out 2>&1 &