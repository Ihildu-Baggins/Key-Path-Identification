import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
model_name = "Qwen/Qwen3-14B"

import json
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm
import glob

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="sequential"
    # device_map="balanced_low_0"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)

steer_files = glob.glob('steer_result/steer_*.json')
check_list = []

for file_path in steer_files:

    file_name = os.path.basename(file_path)
    if file_name.startswith("steer_") and file_name.endswith("_list.json"):

        middle_part = file_name[6:-10] 
        check_list.append(middle_part)

range_list = ['']
for data_name in check_list:  
  for ran in range_list:  
    os.makedirs('revise_result'+ ran, exist_ok=True)
    print('检验数据:',data_name,ran)
    Answers = []
    with open('steer_result'+ ran +'/steer_' + data_name +'_list.json','r',encoding='utf-8') as fp:
        Answers = json.load(fp)

    prompt_list = []
    for i in range(len(Answers)):
        prompt = 'You are an answer evaluator. Based on the question \
and the golden answer, you should judge a given answer \
is right or wrong.\n'    
        prompt += "If it is right, only output '1', or only output '0'.\n"
        prompt += """Attention! Only judge the candidate answer as wrong when it is highly different from the golden answer.
For example:
1:When the golden answer is "March 28, 1941", and the candidate answer is "1941", it should be judged as right.
2:When the golden answer is "16-year-old", and the candidate answer is "16", it should be judged as right.
3:When the golden answer is "Stylianos \"Stelios\" Kyriakides", and the candidate answer is "Stylianos Kyriakides", it should be judged as right.\n"""
   
        question = Answers[i]['question']
        prompt += ("The question is: " + question + ".\n")
        prompt += ("The golden answer is: " + Answers[i]['sub_answer'] + ".\n")
    
        prompt_dict = dict()
        prompt_dict['id'] = Answers[i]['id']
    
        prompt_dict['question'] = question
        prompt_dict['golden_answer'] = Answers[i]['sub_answer']

        prompt += ("The answer that you should evaluate is: " + Answers[i]['steer'] + ".\n")
        prompt_dict['answer'] = Answers[i]['steer']

        prompt += 'Output: '
        prompt_dict['prompt'] = prompt

        prompt_list.append(prompt_dict)

    revise_list = []
    
    
    for i in tqdm(range(len(prompt_list))):
        if prompt_list[i]['answer'] == "":
            response = "0"
        elif prompt_list[i]['golden_answer'] in prompt_list[i]['answer']:
            response = "1"
        else:       
            messages = [
            {"role": "user", "content": prompt_list[i]['prompt']}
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
            max_new_tokens=16
            )
            generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
            ]
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
 
        if response == "1":
            revise_list.append(prompt_list[i]['id'])
    print('revise count:',len(revise_list))

    with open('revise_result'+ran+'/steer_' + data_name + '_list_revise.json','w',encoding='utf-8') as fp:
        json.dump(revise_list,fp,ensure_ascii=False,indent=4)
    
# nohup python checkAnswer_multi.py >> checkAnswer_multi.out 2>&1 &