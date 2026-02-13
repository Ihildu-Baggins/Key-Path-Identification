# %%
# -*- coding: utf-8 -*-
import json

NQ = []
with open('Data/filter_NQ.json','r',encoding='utf-8') as fp:
    NQ = json.load(fp)    

Direct_Answer_check = []
with open('Data/filter_NQ_Direct_answer.json','r',encoding='utf-8') as fp:
    Direct_Answer_check = json.load(fp)
    
RAG_Answer_check = []
with open('Data/filter_NQ_RAG_answer.json','r',encoding='utf-8') as fp:
    RAG_Answer_check = json.load(fp)    

# %%
RAG_few_shot = """Context:Albert Einstein developed the theory of relativity in 1905
Question:Who developed the theory of relativity?
Answer:Albert Einstein

Context:Paris is the capital of France
Question:What is the capital of France?
Answer:Paris

Context:Alexander Graham Bell invented the telephone in 1876
Question:Who invented the telephone?
Answer:Alexander Graham Bell

"""

# %%
# -*- coding: utf-8 -*-
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '1'

from sae_lens import SAE, HookedSAETransformer
import torch

# %%
# Load model directly
from transformers import AutoTokenizer, AutoModelForCausalLM
device = 'cuda'
tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b", dtype=torch.bfloat16)
#tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B", dtype=torch.bfloat16)
#tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", dtype=torch.bfloat16)
tokenizer.pad_token = tokenizer.eos_token

# %%
filter_id_list = []
for i in range(len(NQ)):
    data = NQ[i]
    
    ans = data['org_answer']
    if len(ans)<len(RAG_Answer_check[i]['org_model_answer']):
        ans = RAG_Answer_check[i]['org_model_answer']
    if len(ans)<len(RAG_Answer_check[i]['sub_answer']):
        ans = RAG_Answer_check[i]['sub_answer']
    if len(ans)<len(RAG_Answer_check[i]['sub_model_answer']):
        ans = RAG_Answer_check[i]['sub_model_answer']
        
    prompt = RAG_few_shot
    prompt += ('Context:' + data['sub_context'] + '\n')
    prompt += "Question:" + data['question'] + "\n"
    prompt+= 'Answer:'
    prompt+= ans
    tokens = tokenizer(prompt)['input_ids']

    if len(tokens) > 256:
        filter_id_list.append(i)
        continue
        
    prompt = RAG_few_shot
    prompt += ('Context:' + data['org_context'] + '\n')
    prompt += "Question:" + data['question'] + "\n"
    prompt+='Answer:'
    prompt+= ans 
    tokens = tokenizer(prompt)['input_ids']

    if len(tokens) > 256:
        filter_id_list.append(i)
        continue
print(len(set(filter_id_list)))        

# %%
with open('Data/filter_length_id_list.json','w',encoding='utf-8') as fp:
    json.dump(filter_id_list,fp,ensure_ascii=False,indent=2)

# %%



