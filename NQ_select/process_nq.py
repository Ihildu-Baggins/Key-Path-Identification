# %%
# -*- coding: utf-8 -*-
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

# %%
# -*- coding: utf-8 -*-
from datasets import load_dataset

ds = load_dataset("pminervini/NQ-Swap")

# %%
dev_nq_data = []
for data in ds['dev']:
    if len(data['org_answer'])!=1:
        continue
    t_dict = dict()
     
    t_dict['question'] = data['question']
    t_dict['org_context'] = data['org_context']
    t_dict['org_answer'] = data['org_answer'][0]
    t_dict['sub_context'] = data['sub_context']
    t_dict['sub_answer'] = data['sub_answer'][0]
    dev_nq_data.append(t_dict)
print(len(dev_nq_data))

# %%
import json
with open('Data/NQ_dev.json','w',encoding='utf-8') as fp:
    json.dump(dev_nq_data,fp,ensure_ascii=False)

# %%


# %%



