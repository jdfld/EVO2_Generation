import torch
import numpy as np
import matplotlib.pyplot as plt
from datasets import load_from_disk
from tqdm import tqdm

# ------------------------
# Configuration
# ------------------------
dataset_path = "evo2/opengenome_test_logits/evo2_distilled"
seq_len = 8192
smoothing_window = 64
output_path = "accuracy_by_position.png"
batch_size = 256

# ------------------------
# Load dataset
# ------------------------
ds = load_from_disk(dataset_path)
num_samples = len(ds)

# ------------------------
# Accumulator
# ------------------------
correct_by_pos = torch.zeros(seq_len - 1, dtype=torch.float64)
real_samples_by_pos = torch.zeros(seq_len-1, dtype=torch.float64)

# ------------------------
# Batched computation
# ------------------------
for start in tqdm(range(0, num_samples, batch_size)):
    batch = ds[start : start + batch_size]

    # Convert to tensors
    logits = torch.tensor(batch["logits"])       # [B, L, V]
    labels = torch.tensor(batch["input_ids"])    # [B, L]
    texts = batch["text"]

    B, L, _ = logits.shape

    # Determine true (unpadded) lengths
    lengths = torch.tensor([len(t) for t in texts])

    # Map ASCII → class index
    labels = labels.clone()
    positions = ((labels == 65) + (labels == 67) + (labels == 71) + (labels == 84))    
    labels[labels == 65] = 1
    labels[labels == 67] = 2
    labels[labels == 71] = 3
    labels[labels == 84] = 4

    # Next-token alignment
    preds = (logits.argmax(dim=-1)[:, :-1]  + 1) # [B, L-1]
    labels = labels[:, 1:]                  # [B, L-1]

    # Mask padded positions

    # Correct predictions
    correct = (preds == labels)

    # Accumulate per position
    correct_by_pos += correct.sum(dim=0).double()
    real_samples_by_pos += positions.sum(dim=0)[1:].double()

# Normalize
correct_by_pos /= real_samples_by_pos
acc = correct_by_pos.numpy()
percentage_real = real_samples_by_pos.numpy() / num_samples

# ------------------------
# Smoothing
# ------------------------
kernel = np.ones(smoothing_window) / smoothing_window
acc_smooth = np.convolve(acc, kernel, mode="valid")
percentage_real_smooth = np.convolve(percentage_real, kernel, mode="valid")

# ------------------------
# Quarter statistics
# ------------------------
quarter_len = (seq_len - 1) // 4
quarter_centers = [
    quarter_len // 2,
    quarter_len + quarter_len // 2,
    2 * quarter_len + quarter_len // 2,
    3 * quarter_len + quarter_len // 2,
]

quarter_scores = [
    acc[i * quarter_len:(i + 1) * quarter_len].mean()
    for i in range(4)
]

# ------------------------
# Plot
# ------------------------
plt.figure(figsize=(14, 5))

plt.plot(acc, label="Raw accuracy", alpha=0.3, linewidth=1)
plt.plot(percentage_real, label="Percentage Real Samples", alpha=0.3, linewidth=1)


plt.plot(
    np.arange(len(acc_smooth)) + smoothing_window // 2,
    acc_smooth,
    label=f"Smoothed Accuracy (window={smoothing_window})",
    linewidth=2
)



plt.plot(
    np.arange(len(percentage_real_smooth)) + smoothing_window // 2,
    percentage_real_smooth,
    label=f"Smoothed Real Sample Percentage (window={smoothing_window})",
    linewidth=2
)

plt.scatter(
    quarter_centers,
    quarter_scores,
    zorder=5,
    label="Quarter mean accuracy"
)

for q in [quarter_len, 2 * quarter_len, 3 * quarter_len]:
    plt.axvline(q, linestyle="--", alpha=0.3)

plt.xlabel("Sequence position")
plt.ylabel("Accuracy")
plt.title("Accuracy by Sequence Position")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

# ------------------------
# Save and show
# ------------------------
plt.savefig(output_path, dpi=200)
plt.show()

print(f"Saved plot to: {output_path}")
