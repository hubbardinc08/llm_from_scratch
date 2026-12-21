import torch
import torch.nn as nn
from torch.nn import functional as F

# hyperparameters
batch_size = 32
block_size = 8
max_iters = 3000
eval_interval = 300 
learning_rate = 1e-3
device = 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 200
# -----------------

torch.manual_seed(1337)

# wget ___

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(list(set(text))) # all unique characters in the text
vocab_size = len(chars)

# create mapping from characters to integers
stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# train and test splits
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]


# data loading
def get_batch(split):
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size, ))
    x = torch.stack([data[idx:idx + block_size] for idx in ix])
    y = torch.stack([data[idx + 1:idx + block_size + 1] for idx in ix])

    return x, y

x_data, y_data = get_batch('train')

for b in range(batch_size):
    for t in range(block_size):
        context = x_data[b, :t + 1]
        target = y_data[b,t]
        # print(f"when input is {context.tolist()} the target is: {target}")

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)
    
    def forward(self, idx, targets):
        logits = self.token_embedding_table(idx) # automatically calls nn.Module.__call__() which internally calls foward() -> this does an embedding/weight lookup for each integer in tensor idx
        # logits has dimension (B, T, C) since idx has dimensions (B, T) and it appends the embedding dimension to the end
        
        return logits
        
        