import torch
from datasets import Dataset, concatenate_datasets, load_dataset, load_from_disk
from evo2 import Evo2
from tqdm import tqdm
import numpy as np
import os
import time

DATASET_NAME = "/mnt/sod2-project/csb4/wgs/johan/nucleo/open-genome"
SPLIT = "train"
BATCH_SIZE = 32
MAX_CONTEXT_LEN = 8192
MAX_SAMPLES = 500
START = (0) // BATCH_SIZE
OUTPUT_DIR = "opengenome_test_logits"
SAVE_EVERY = 5000      
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

#dataset = load_dataset(DATASET_NAME, 'stage1',split=SPLIT, cache_dir="/mnt/sod2-project/csb4/wgs/johan/nucleo")
dataset = load_from_disk("/mnt/sod2-project/csb4/wgs/johan/nucleo/open-genome-built")

evo2_model = Evo2("evo2_7b_base")

# Token positions to save
selected_indices = [65, 67, 71, 84] # ACGT are the only logits we want to learn

# Temporary storage
buffer_logits = []
buffer_texts = []
save_idx = 12

diff = 0
evo2_model = torch.compile(evo2_model)
with torch.inference_mode():
    for i, batch in enumerate(tqdm(dataset.iter(BATCH_SIZE))):
        if START and i < START:
            continue
        if MAX_SAMPLES and (i * BATCH_SIZE) >= MAX_SAMPLES:
            break
        input_ids = []
        for seq in batch["text"]:
            input_id = np.frombuffer(seq[:MAX_CONTEXT_LEN].encode("utf-8"), dtype=np.uint8)
            if len(input_id) < MAX_CONTEXT_LEN:
                input_id = np.pad(input_id, (0, MAX_CONTEXT_LEN - len(input_id)), constant_values=0)
            input_ids.append(torch.tensor(input_id, dtype=torch.int))

        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True)
        input_ids = input_ids.to(DEVICE)        
        # Forward pass       
        outputs, _ = evo2_model(input_ids)
        logits = outputs[0]  # (batch, seq_len, vocab_size)
        # Select only the desired token logits
        selected_logits = logits[..., selected_indices]  # (batch, seq_len, 4)
        input_cpu = input_ids.detach().to("cpu", dtype=torch.float)

        # Move to CPU and convert to numpy for HF dataset
        #buffer_logits.extend(selected_logits.cpu().float().numpy())
        #buffer_texts.extend(input_cpu.numpy())

        del logits, outputs, input_ids
        torch.cuda.empty_cache()

        # ✅ Save checkpoint every N batches
        if (i + 1) % SAVE_EVERY == 0:
            hf_dataset = Dataset.from_dict({
                "input_ids": buffer_texts,
                "logits": buffer_logits
            })

            checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_{save_idx:05d}")
            hf_dataset.save_to_disk(checkpoint_path)
            print(f"Saved checkpoint {save_idx} to {checkpoint_path}")

            # Reset buffer
            buffer_logits.clear()
            buffer_texts.clear()
            save_idx += 1

print(diff / MAX_SAMPLES)

buffer_logits.clear()


# Save remaining data
if buffer_logits:
    hf_dataset = Dataset.from_dict({
        "input_ids": buffer_texts,
        "logits": buffer_logits
    })
    checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_{save_idx:05d}")
    hf_dataset.save_to_disk(checkpoint_path)
    print(f"Saved final checkpoint {save_idx} to {checkpoint_path}")

print(f"Done! HF checkpoints saved under: {OUTPUT_DIR}")
