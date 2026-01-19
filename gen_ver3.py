import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk
from evo2 import Evo2
from tqdm import tqdm
import numpy as np
import os
import time
import argparse


# Configuration
DATASET_PATH = "/mnt/sod2-project/csb4/wgs/johan/nucleo/open-genome-built"
BATCH_SIZE = 8
MAX_CONTEXT_LEN = 8192
OUTPUT_DIR = "opengenome_test_logits"
SAVE_EVERY = 2500
NUM_WORKERS = 2

os.makedirs(OUTPUT_DIR, exist_ok=True)

class GenomeDataset(Dataset):
    def __init__(self, hf_dataset, max_length=8192):
        self.dataset = hf_dataset
        self.max_length = max_length
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        text = self.dataset[idx]["text"]
        input_id = np.frombuffer(
            text[:self.max_length].encode("utf-8"), 
            dtype=np.uint8
        )
        if len(input_id) < self.max_length:
            input_id = np.pad(
                input_id, 
                (0, self.max_length - len(input_id)), 
                constant_values=1
            )
        return torch.tensor(input_id, dtype=torch.long)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, required=True, help='GPU ID to use (0 or 1)')
    parser.add_argument('--id', type=int, required=True, help='id for logging')
    parser.add_argument('--start_idx', type=int, required=True, help='Starting sample index')
    parser.add_argument('--end_idx', type=int, required=True, help='Ending sample index')
    args = parser.parse_args()
    
    # Set GPU
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    
    print(f"Using GPU {args.gpu}, processing samples {args.start_idx} to {args.end_idx}")
    
    # Load dataset
    print("Loading dataset...")
    hf_dataset = load_from_disk(DATASET_PATH)
    hf_dataset = hf_dataset.select(range(args.start_idx, args.end_idx))
    
    # Create DataLoader
    genome_dataset = GenomeDataset(hf_dataset, max_length=MAX_CONTEXT_LEN)
    dataloader = DataLoader(
        genome_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        collate_fn=lambda batch: torch.stack(batch),
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )
    
    # Load model
    print("Loading Evo2 model...")
    evo2_model = Evo2("evo2_7b_base")
    evo2_model = torch.compile(evo2_model)
    
    # Storage
    buffer_logits = []
    buffer_texts = []
    save_idx = args.id * 1000000 + 8
    selected_indices = [65, 67, 71, 84]
    
    print("Starting inference...")
    with torch.inference_mode():
        for batch_idx, input_ids in enumerate(tqdm(dataloader)):
            input_ids = input_ids.to(device, non_blocking=True)
            
            outputs, _ = evo2_model(input_ids)
            logits = outputs[0]
            selected_logits = logits[..., selected_indices]
            
            buffer_logits.extend(selected_logits.cpu().float().numpy())
            buffer_texts.extend(input_ids)
            
            del logits, outputs
            
            # Save checkpoint
            if (batch_idx + 1) % SAVE_EVERY == 0:
                from datasets import Dataset as HFDataset
                hf_save = HFDataset.from_dict({
                    "text": buffer_texts,
                    "logits": buffer_logits
                })
                checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_gpu{args.id}_{save_idx:05d}")
                hf_save.save_to_disk(checkpoint_path)
                print(f"Saved checkpoint to {checkpoint_path}")
                buffer_logits.clear()
                buffer_texts.clear()
                save_idx += 1
    
    # Save remaining
    if buffer_logits:
        from datasets import Dataset as HFDataset
        hf_save = HFDataset.from_dict({
            "input_ids": buffer_texts,
            "logits": buffer_logits
        })
        checkpoint_path = os.path.join(OUTPUT_DIR, f"checkpoint_gpu{args.id}_{save_idx:05d}")
        hf_save.save_to_disk(checkpoint_path)
        print(f"Saved final checkpoint to {checkpoint_path}")
    
    print("Done!")

if __name__ == "__main__":
    main()    