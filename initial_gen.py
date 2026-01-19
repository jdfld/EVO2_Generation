import torch
from datasets import load_dataset
from evo2 import Evo2
from tqdm import tqdm
import numpy as np
import os

DATASET_NAME = "LongSafari/open-genome"
SPLIT = "train"
BATCH_SIZE = 32
MAX_CONTEXT_LEN = 8192      # <-- limit sequence length in tokens
MAX_SAMPLES = 100_000        # limit if you don’t want full dataset
start = 10_000
OUTPUT_DIR = "opengenome_logits"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

dataset = load_dataset(DATASET_NAME, SPLIT=SPLIT)

evo2_model = Evo2("evo2_7b")


with torch.no_grad():
    for i, batch in enumerate(tqdm(dataset.iter(BATCH_SIZE))):
        if start:
            i += start
        input_ids = [] 
        for seq in batch["text"]:
            input_id = np.frombuffer(seq[:MAX_CONTEXT_LEN].encode("utf-8"), dtype=np.uint8)
            input_ids.append(torch.tensor(input_id, dtype=torch.uint8))
            
        input_ids = torch.tensor(input_ids)
        input_ids = input_ids.to(DEVICE)

        # Forward pass
        outputs, _ = evo2_model(input_ids)
        logits = outputs[0].detach().cpu().float().numpy()  # (batch, length, vocab)

        # Save logits and sequences
        np.savez_compressed(os.path.join(OUTPUT_DIR, f"batch_{i:05d}.npz"), logits=logits)
        with open(os.path.join(OUTPUT_DIR, f"batch_{i:05d}_seqs.txt"), "w") as f:
            for seq in batch:
                f.write(seq + "\n")
