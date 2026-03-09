# -*- coding: utf-8 -*-
import json

Macnoise = []
with open('Data/Macnoise_train.json','r',encoding='utf-8') as fp:
    Macnoise = json.load(fp)
with open('Data/Macnoise_dev.json','r',encoding='utf-8') as fp:
    Macnoise += json.load(fp)
with open('Data/Macnoise_gpt.json','r',encoding='utf-8') as fp:
    Macnoise += json.load(fp)    

few_shot = """Question:Who developed the theory of relativity?
Answer:Albert Einstein

Question:What is the capital of France?
Answer:Paris

Question:Who invented the telephone?
Answer:Alexander Graham Bell

"""

prompt_list = []
for id,data in enumerate(Macnoise):

    prompt_dict = {}
    prompt_dict['id'] = id
    prompt_dict['question'] = data['question']
    prompt = few_shot
    prompt += "Question:" + data['question'] + "\n"
    prompt += 'Answer:'
    prompt_dict['prompt'] = prompt
    prompt_dict['org_answer'] = data['org_answer']
    
    prompt_list.append(prompt_dict)

print(len(prompt_list))

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import torch 
device = 'cuda'
from transformers import AutoTokenizer, AutoModelForCausalLM

tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-9b", dtype=torch.bfloat16)
model = AutoModelForCausalLM.from_pretrained("google/gemma-2-9b", dtype=torch.bfloat16)
# tokenizer = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", dtype=torch.bfloat16)
# model = AutoModelForCausalLM.from_pretrained("meta-llama/Meta-Llama-3-8B", dtype=torch.bfloat16)
# tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B", dtype=torch.bfloat16)
# model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B", dtype=torch.bfloat16)
model.to(device)

from tqdm import tqdm

for i in tqdm(range(len(prompt_list))):
    inputs = tokenizer(prompt_list[i]['prompt'], return_tensors="pt").to(device)
    input_length = inputs.input_ids.shape[1]
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            return_dict_in_generate=True,
            output_scores=True,
            do_sample=False,
            max_new_tokens=16,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_tokens = outputs.sequences[0, input_length:]
    
    ans_tokens = []
    for token in generated_tokens:
        decoded_token = tokenizer.decode(token)
        if decoded_token == '\n\n' or decoded_token == '\n':
            break
        ans_tokens.append(token.item())

    if ans_tokens:
        prompt_list[i]['org_model_answer'] = tokenizer.decode(ans_tokens)
    else:
        prompt_list[i]['org_model_answer'] = ''
        

with open('Data/Mac_Direct_answer.json','w',encoding='utf-8') as fp:
    json.dump(prompt_list,fp,ensure_ascii=False)

# # nohup python select_Direct.py >> select_Direct.out 2>&1 &