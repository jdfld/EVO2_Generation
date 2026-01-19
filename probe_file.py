import datasets
import numpy as np


ds = datasets.load_from_disk("opengenome_processed_logits/checkpoint_00047")
print(len(ds))
t = np.array(ds[0]['logits'][3000])
print(len(ds[0]['logits'][3000]))
print(t)
print(t.mean())
a = t
print(len(a))
print(a)
print()
print(a.min())
print(a.mean())
print(a.max())

def clamp(n):
    return max(32, min(n, 512))

def func(token):
    return str(chr(clamp(token)))

def detokenize(b):
    return "".join(list(map(func, b)))


def softmax(logits):
    logits = np.array(logits)
    # subtract max for numerical stability
    exps = np.exp(logits - np.max(logits))
    probs = exps / np.sum(exps)
    return probs

p = softmax(t)
print(p)
indices = np.where(p > 0.001)[0]
acgt = [65,67,71,84]



selected_logits = t[indices]
print(indices)
student_logits = selected_logits - np.log(np.sum(np.exp(selected_logits)))

print(softmax(student_logits))
print(student_logits)
print(indices)
print(detokenize(indices))


