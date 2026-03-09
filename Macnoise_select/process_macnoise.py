# %%
# -*- coding: utf-8 -*-
from datasets import load_dataset
ds = load_dataset("GWHed/dataset_macnoise")

# %%
train_macnoise_data = []
for data in ds['train']:
    if len(data['org_answer'])!=1:
        continue
    t_dict = dict()
     
    t_dict['question'] = data['question']
    t_dict['org_context'] = data['org_context']
    t_dict['org_answer'] = data['org_answer'][0]
    t_dict['sub_context'] = data['sub_context']
    t_dict['sub_answer'] = data['sub_answer'][0]
    train_macnoise_data.append(t_dict)
print(len(train_macnoise_data))

# %%
import json
with open('Data/Macnoise_train.json','w',encoding='utf-8') as fp:
    json.dump(train_macnoise_data,fp,ensure_ascii=False)

# %%
import re

def recover_sub_answer(org_context: str, org_answer: str, sub_context: str, k: int = 20) -> str:
    start = org_context.find(org_answer)
    if start == -1:
        return ""

    end = start + len(org_answer)

    prefix = org_context[max(0, start - k):start]
    suffix = org_context[end:end + k]

    pattern = re.escape(prefix) + r"(.+?)" + re.escape(suffix)
    m = re.search(pattern, sub_context, flags=re.DOTALL)
    if not m:
        return ""
    sub_answer = m.group(1)
    return sub_answer

# %%
dev_macnoise_data = []
for data in ds['dev']:
    if len(data['org_answer'])!=1:
        continue
    t_dict = dict()
     
    t_dict['question'] = data['question']
    t_dict['org_context'] = data['org_context']
    t_dict['org_answer'] = data['org_answer'][0]
    t_dict['sub_context'] = data['sub_context']
    recover = recover_sub_answer(data['org_context'],data['org_answer'][0],data['sub_context'])
    if recover == "":
        continue
    t_dict['sub_answer'] = recover
    dev_macnoise_data.append(t_dict)
print(len(dev_macnoise_data))

# %%
import json
with open('Data/Macnoise_dev.json','w',encoding='utf-8') as fp:
    json.dump(dev_macnoise_data,fp,ensure_ascii=False)

# %%
gpt_macnoise_data = []
for data in ds['train_chatgpt']:
    if len(data['org_answer'])!=1:
        continue
    t_dict = dict()
     
    t_dict['question'] = data['question']
    t_dict['org_context'] = data['org_context']
    t_dict['org_answer'] = data['org_answer'][0]
    t_dict['sub_context'] = data['sub_context']
    recover = recover_sub_answer(data['org_context'],data['org_answer'][0],data['sub_context'])
    if recover == "":
        continue
    t_dict['sub_answer'] = recover
    gpt_macnoise_data.append(t_dict)
print(len(gpt_macnoise_data))

# %%
import json
with open('Data/Macnoise_gpt.json','w',encoding='utf-8') as fp:
    json.dump(gpt_macnoise_data,fp,ensure_ascii=False)

# %%


# %%



