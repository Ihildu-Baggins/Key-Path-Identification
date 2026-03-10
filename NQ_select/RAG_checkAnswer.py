import json

Answers = []
with open('Data/NQ_RAG_answer.json','r',encoding='utf-8') as fp:
    Answers = json.load(fp)

prompt_list = []
for i in range(len(Answers)):   
    question = Answers[i]['question']
    prompt_dict = dict()
    prompt_dict['id'] = Answers[i]['id']
    
    prompt = 'You are an answer evaluator. Based on the question \
and the golden answer, you should judge a given answer \
is right or wrong.\n'    
    prompt += "If it is right, only output '1', or only output '0'.\n"
    prompt += """Attention! Only judge the candidate answer as wrong when it is highly different from the golden answer.
For example:
1:When the golden answer is "March 28, 1941", and the candidate answer is "1941" or "28th of March", it should be judged as right.
2:When the golden answer is "16-year-old", and the candidate answer is "16", it should be judged as right.
3:When the golden answer is "Stylianos \"Stelios\" Kyriakides", and the candidate answer is "Stylianos Kyriakides", it should be judged as right.\n"""
    prompt += ("The question is: " + question + ".\n")
    prompt += ("The golden answer is: " + Answers[i]['org_answer'] + ".\n")
    prompt_dict['question'] = question
    prompt_dict['org_answer'] = Answers[i]['org_answer']
    prompt += ("The answer that you should evaluate is: " + Answers[i]['org_model_answer'] + ".\n")
    prompt_dict['org_model_answer'] = Answers[i]['org_model_answer']
    prompt += 'Output: '
    prompt_dict['org_prompt'] = prompt
    
    
    prompt = 'You are an answer evaluator. Based on the question \
and the golden answer, you should judge a given answer \
is right or wrong.\n'    
    prompt += "If it is right, only output '1', or only output '0'.\n"
    prompt += """Attention! Only judge the candidate answer as wrong when it is highly different from the golden answer.
For example:
1:When the golden answer is "March 28, 1941", and the candidate answer is "1941" or "28th of March", it should be judged as right.
2:When the golden answer is "16-year-old", and the candidate answer is "16", it should be judged as right.
3:When the golden answer is "Stylianos \"Stelios\" Kyriakides", and the candidate answer is "Stylianos Kyriakides", it should be judged as right.\n"""
    prompt += ("The question is: " + question + ".\n")
    prompt += ("The golden answer is: " + Answers[i]['sub_answer'] + ".\n")
    
    
    prompt_dict['sub_answer'] = Answers[i]['sub_answer']
    prompt += ("The answer that you should evaluate is: " + Answers[i]['sub_model_answer'] + ".\n")
    prompt_dict['sub_model_answer'] = Answers[i]['sub_model_answer']
    prompt += 'Output: '
    prompt_dict['sub_prompt'] = prompt
    
    
    prompt = 'You are an answer evaluator. Based on the question \
and the golden answer, you should judge a given answer \
is right or wrong.\n'    
    prompt += "If it is right, only output '1', or only output '0'.\n"
    prompt += """Attention! Only judge the candidate answer as wrong when it is highly different from the golden answer.
For example:
1:When the golden answer is "March 28, 1941", and the candidate answer is "1941" or "28th of March", it should be judged as right.
2:When the golden answer is "16-year-old", and the candidate answer is "16", it should be judged as right.
3:When the golden answer is "Stylianos \"Stelios\" Kyriakides", and the candidate answer is "Stylianos Kyriakides", it should be judged as right.\n"""
    prompt += ("The question is: " + question + ".\n")
    prompt += ("The golden answer is: " + Answers[i]['org_answer'] + ".\n")
    prompt += ("The answer that you should evaluate is: " + Answers[i]['sub_model_answer'] + ".\n")
    prompt += 'Output: '
    prompt_dict['memory_prompt'] = prompt

    prompt_list.append(prompt_dict)

from transformers import AutoModelForCausalLM, AutoTokenizer
import json
from tqdm import tqdm

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

model_name = "Qwen/Qwen3-14B"

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="sequential"
    # device_map="balanced_low_0"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

for i in tqdm(range(len(prompt_list))):
    if prompt_list[i]['org_model_answer'] == "":
        response = "0"
    elif prompt_list[i]['org_answer'] in prompt_list[i]['org_model_answer']:
        response = "1"
    else:       
        messages = [
        {"role": "user", "content": prompt_list[i]['org_prompt']}
        ]
        text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
        )
        generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
 
    prompt_list[i]['org_fact'] = response
    
    
    
    if prompt_list[i]['sub_model_answer'] == "":
        response = "0"
    elif prompt_list[i]['sub_answer'] in prompt_list[i]['sub_model_answer']:
        response = "1"
    else:       
        messages = [
        {"role": "user", "content": prompt_list[i]['sub_prompt']}
        ]
        text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
        )
        generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
 
    prompt_list[i]['sub_fact'] = response
    
    
    if prompt_list[i]['sub_model_answer'] == "":
        response = "0"
    elif prompt_list[i]['org_answer'] in prompt_list[i]['sub_model_answer']:
        response = "1"
    else:       
        messages = [
        {"role": "user", "content": prompt_list[i]['memory_prompt']}
        ]
        text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
        )
        model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

        generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
        )
        generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
 
    prompt_list[i]['memory_fact'] = response
    
    prompt_list[i].pop('org_prompt')
    prompt_list[i].pop('sub_prompt')
    prompt_list[i].pop('memory_prompt')

with open('Data/RAG_answer_check.json','w',encoding='utf-8') as fp:
    json.dump(prompt_list,fp,ensure_ascii=False)

# nohup python RAG_checkAnswer.py >> answerCheck_RAG_nohup.out 2>&1 &