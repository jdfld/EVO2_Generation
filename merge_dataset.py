from datasets import load_from_disk, concatenate_datasets
import os
import numpy as np

base_dir = "./opengenome_test_logits"

def decode_token(token):
    return str(chr(max(32,token)))

# Load all subfolders that are valid datasets
subdatasets = []
for subdir in sorted(os.listdir(base_dir)):
    path = os.path.join(base_dir, subdir)
    if os.path.isdir(path):
        #try:
        ds = load_from_disk(path)
        arr = np.array(ds['input_ids'])
        text = ["".join(list(map(decode_token,token_ids))) for token_ids in arr]
        ds = ds.add_column("text", text)
        print(ds)
        subdatasets.append(ds)
        #except Exception:
        #    pass  # skip non-dataset dirs

# Merge into one
full_ds = concatenate_datasets(subdatasets)

print(full_ds)
full_ds.save_to_disk(os.path.join(base_dir, "evo2_distilled"))
