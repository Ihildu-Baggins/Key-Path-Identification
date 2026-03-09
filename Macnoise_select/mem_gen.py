# %%
# -*- coding:utf-8 -*-
import json

Macnoise = []
with open('Data/filter_Macnoise.json','r',encoding='utf-8') as fp:
    Macnoise = json.load(fp)    

Direct_Answer_check = []
with open('Data/filter_Mac_Direct_answer.json','r',encoding='utf-8') as fp:
    Direct_Answer_check = json.load(fp)
    
RAG_Answer_check = []
with open('Data/filter_Mac_RAG_answer.json','r',encoding='utf-8') as fp:
    RAG_Answer_check = json.load(fp)    

# %%
filter_id_list = []
with open('Data/filter_length_id_list.json','r',encoding='utf-8') as fp:
    filter_id_list = json.load(fp)   

# %%
inner_list = []

for i in range(len(Direct_Answer_check)):
    if i in filter_id_list:
        continue
    if Direct_Answer_check[i]['fact'] == "1" and RAG_Answer_check[i]['org_fact'] == "1":
        inner_list.append(i)
print(len(inner_list))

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
import os
data_set_name = 'original'
os.makedirs(os.path.join('pos_neg',data_set_name), exist_ok=True)

# %%
with open(os.path.join('pos_neg',data_set_name,'mem.jsonl'), "a+", encoding='utf-8') as outFile:# 用追加的方式打开要写入的文件，没有会自动创建
    for id in inner_list:
        t_dict = {}
        
        data = Macnoise[id]
        prompt = RAG_few_shot
        prompt += ('Context:' + data['org_context'] + '.\n')
        prompt += "Question:" + data['question'] + "\n"
        prompt+='Answer:'
        
        t_dict['id'] = id
        t_dict['org_answer'] = RAG_Answer_check[id]["org_answer"]
        t_dict['sub_answer'] = RAG_Answer_check[id]["sub_answer"]
        t_dict['question'] = prompt
        t_dict['answer'] = RAG_Answer_check[id]['sub_model_answer']
        outFile.write(json.dumps(t_dict,ensure_ascii=False) + '\n') # 逐行写入
