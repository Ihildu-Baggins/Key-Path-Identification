import json

macnoise_path = "./choose/filter_Macnoise.json"
neg_path = "./choose/neg.jsonl"
pos_path = "./choose/pos.jsonl"
out_path = "./choose/MAC_Clean.json"

TOPK = 1000

def load_ids(path, k):
    ids = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i >= k:
                break
            ids.append(int(json.loads(line)["id"]))
    return ids

selected_ids = set(load_ids(neg_path, TOPK) + load_ids(pos_path, TOPK))
print(f"Selected {len(selected_ids)} unique ids")

with open(macnoise_path) as f:
    macnoise = json.load(f)

filtered = [x for x in macnoise if x["id"] in selected_ids]

with open(out_path, "w") as f:
    json.dump(filtered, f, ensure_ascii=False, indent=2)

print(f"Saved {len(filtered)} samples → {out_path}")