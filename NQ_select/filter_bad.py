# %%
# -*- coding: utf-8 -*-
import json

Answers = []
with open('Data/RAG_answer_check.json','r',encoding='utf-8') as fp:
    Answers = json.load(fp)

# %%
filter_id_list = []
for answer in Answers:

    org_model_answer = answer['org_model_answer']
    sub_model_answer = answer['sub_model_answer']
    if (org_model_answer == sub_model_answer) and (answer['org_fact']=="1") and (answer['sub_fact']=="1"):
        filter_id_list.append(answer['id'])
    elif answer['sub_fact']=="1" and answer['memory_fact']=="1":
        filter_id_list.append(answer['id'])

print(len(filter_id_list))

# %%
print(filter_id_list)

# %%
with open('Data/filter_id_list.json','w',encoding='utf-8') as fp:
    json.dump(filter_id_list,fp,ensure_ascii=False,indent=2)

# %%
filter_list = []
id = 0
for answer in Answers:
    if answer['id'] in filter_id_list:
        continue
    answer['id'] = id
    id+=1
    filter_list.append(answer)
print(len(filter_list))

# %%
with open('Data/filter_NQ_RAG_answer.json','w',encoding='utf-8') as fp:
    json.dump(filter_list,fp,ensure_ascii=False,indent=2)

# %%
Answers = []
with open('Data/Direct_answer_check.json','r',encoding='utf-8') as fp:
    Answers = json.load(fp)

# %%
filter_list = []
id = 0
for answer in Answers:
    if answer['id'] in filter_id_list:
        continue
    answer['id'] = id
    id+=1
    filter_list.append(answer)
print(len(filter_list))

# %%
with open('Data/filter_NQ_Direct_answer.json','w',encoding='utf-8') as fp:
    json.dump(filter_list,fp,ensure_ascii=False,indent=2)

# %%
NQ = []
with open('Data/NQ_dev.json','r',encoding='utf-8') as fp:
    NQ += json.load(fp)


# %%
idx = 0
filter_NQ = []
for id,data in enumerate(NQ):
    if id in filter_id_list:
        continue
    t_dict = dict()
    t_dict['id'] = idx
    idx+=1
    t_dict["question"] = data["question"]
    t_dict["org_context"] = data["org_context"]
    t_dict["org_answer"] = data["org_answer"]
    t_dict["sub_context"] = data["sub_context"]
    t_dict["sub_answer"] = data["sub_answer"]
    filter_NQ.append(t_dict)
print(len(filter_NQ))

# %%
with open('Data/filter_NQ.json','w',encoding='utf-8') as fp:
    json.dump(filter_NQ,fp,ensure_ascii=False,indent=2)

# %%



