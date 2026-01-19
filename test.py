import torch
from evo2 import Evo2

evo2_model = Evo2('evo2_7b')

sequence = 'ACGTTTACGTACGTACGT'
input_ids = torch.tensor(
    evo2_model.tokenizer.tokenize(sequence),
    dtype=torch.int,
).unsqueeze(0).to('cuda:0')
print(input_ids)


layer_name = 'blocks.28.mlp.l3'

outputs, embeddings = evo2_model(input_ids, return_embeddings=True, layer_names=[layer_name])
logits = outputs[0]
print("outputs",outputs)
print('Logits: ', logits)
print('Embeddings shape: ', embeddings[layer_name].shape)
print('Shape (batch, length, vocab): ', logits.shape)
print('Shape (batch, length, vocab): ', logits.argmax(dim=-1))