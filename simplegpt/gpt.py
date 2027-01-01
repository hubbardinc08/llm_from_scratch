import torch
import torch.nn as nn
from torch.nn import functional as F
import matplotlib.pyplot as plt
from rope import compute_angles, apply_rotary_embedding

# hyperparameters
batch_size = 64
block_size = 256
max_iters = 400
eval_interval = 10 
learning_rate = 3e-4
device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
eval_iters = 200
n_embd = 192
n_head = 6
n_layer = 6
dropout = 0.3

use_absolute_pe = False
use_rope = True
# -----------------

torch.manual_seed(1337)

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
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval() # sets the model to eval phase
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train() # sets the model to train phase
    return out

# making a faster validation algorithm
@torch.no_grad()
def estimate_val_loss(num_batches=5):
    model.eval()
    losses = []
    
    for _ in range(num_batches):
        X, Y = get_batch('val')
        _, loss = model(X, Y)
        losses.append(loss.detach())
    
    model.train()
    return torch.stack(losses).mean().item()

# creating a new attention head class
class Head(nn.Module):
    # do type-checking since Pylance may not know that these are tensors
    tril: torch.Tensor
    angles: torch.Tensor
    
    # creating just one head of self-attention
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size))) # dims are block_size x block_size because for next token pred we only need the block_size tokens
        
        self.register_buffer(
            'angles',
            compute_angles(block_size, head_size)
        )
        
        self.dropout = nn.Dropout(dropout)
        
        self.k_cache = None
        self.v_cache = None
        
    def forward(self, x, use_cache=False):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        
        past_len = 0
        
        if use_cache and self.k_cache is not None:
            past_len = self.k_cache.shape[1]
        
        if use_rope:
            angles = self.angles[past_len:past_len + T]
            q = apply_rotary_embedding(q, angles)
            k = apply_rotary_embedding(k, angles)
            
        if use_cache:
            if self.k_cache is None:
                self.k_cache = k
            else:
                self.k_cache = torch.cat((self.k_cache, k), dim=1)
                
            if self.v_cache is None:
                self.v_cache = v
            else:
                self.v_cache = torch.cat((self.v_cache, v), dim=1)

            k = self.k_cache
            v = self.v_cache
                
        weights = q @ k.transpose(-2, -1) / (k.shape[-1] ** 0.5)
        
        mask = self.tril[past_len:past_len + T, :past_len + T]
        
        weights = weights.masked_fill(mask == 0, float('-inf'))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)
        
        out = weights @ v
        return out
    
    def reset_cache(self):
        self.k_cache = None
        self.v_cache = None
    
class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x, use_cache=False):
        pre_out = torch.cat([h(x, use_cache) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(pre_out))
        return out
    

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential( # nn.Sequential typically used for sequential operations like MLP which does Linear --> nonlinear transformation
            nn.Linear(n_embd, n_embd * 4, bias=True), # can play with this later?
            nn.ReLU(),
            nn.Linear(n_embd * 4, n_embd, bias=True),
            nn.Dropout(dropout),
        )
        
    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedForward(n_embd)
        # self.ln1 = nn.LayerNorm(n_embd)
        # self.ln2 = nn.LayerNorm(n_embd)
        
         # trying out RMSNorm instead of LayerNorm
        self.ln1 = nn.RMSNorm(n_embd)
        self.ln2 = nn.RMSNorm(n_embd)
    
    def forward(self, x, use_cache=False):
        x = x + self.sa(self.ln1(x), use_cache)
        x = x + self.ffwd(self.ln2(x))
        return x
    

class GPTLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        if (use_absolute_pe):
            self.position_embedding_table = nn.Embedding(block_size, n_embd)
        
        # self.blocks = nn.Sequential(*[Block(n_embd, n_head=n_head) for _ in range(n_layer)]) # the * before lists helps unpack the elements
        self.blocks = nn.ModuleList([
            Block(n_embd, n_head=n_head)
            for _ in range(n_layer)
        ])
        
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.ln_f = nn.RMSNorm(n_embd)
        
    
    def forward(self, idx, targets=None, use_cache=False):
        B, T = idx.shape
        # token_embed has dimension (B, T, C) since idx has dimensions (B, T) and it appends the embedding dimension to the end
        # position_embed has dimension (T, C) since it's a lookup table for each position in the sequence
        token_embed = self.token_embedding_table(idx) # automatically calls nn.Module.__call__() which internally calls foward() -> this does an embedding/weight lookup for each integer in tensor idx

        if (use_absolute_pe):
            position_embed = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)  // removed to add rope embeddings
        # logits has dimension (B, T, C) since idx has dimensions (B, T) and it appends the embedding dimension to the end
            x = token_embed + position_embed # (B, T, C), broadcasts the position embedding to all batches // removed for rope embeddings
        else:
            x = token_embed
        
        for block in self.blocks:
            x = block(x, use_cache=use_cache)
        # x = self.sa_heads(x)
        # x = self.ffwd(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) # (B, T, vocab_size)
        
        if (targets is None):
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            
            loss = F.cross_entropy(logits, targets)
        
        return logits, loss
        
    def reset_cache(self):
        for block in self.blocks:
            for head in block.sa.heads:
                head.reset_cache()
    
    def generate(self, idx, max_new_tokens):
        self.reset_cache()
        model_input = idx
        cache_len = 0
        
        for _ in range(max_new_tokens):
            # the cache can't grow past block_size (RoPE angles and the mask only go that far),
            # so once it would, rebuild it from the last block_size tokens
            if cache_len + model_input.shape[1] > block_size:
                self.reset_cache()
                model_input = idx[:, -block_size:]
                cache_len = 0
            
            logits, loss = self.forward(model_input, use_cache=True)
            cache_len += model_input.shape[1]
            last_logits = logits[:, -1, :] # dimension (B, C)
            probs = F.softmax(last_logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples = 1) # (B, 1)
            
            idx = torch.cat((idx, idx_next), dim=1) # (B, T+1)
            
            model_input = idx_next
        
        return idx

model = GPTLanguageModel()
m = model.to(device)

# create pytorch optimizer
optimizer = torch.optim.AdamW(m.parameters(), lr=learning_rate)
print(f"currently using device: {device}")

train_losses = []
val_losses = []
val_steps = []

best_val = float('inf')
best_iter = 0

for iter in range(max_iters):
    # if (iter % eval_interval == 0) or (iter == max_iters - 1):
    #     losses = estimate_loss()
    #     print(f"step {iter}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")
    
    if iter % eval_interval == 0:
        val_loss = estimate_val_loss(num_batches=5)
        print(f"val_loss: {val_loss}")
        
        val_losses.append(val_loss)
        val_steps.append(iter)
        
        if (val_loss < best_val):
            best_val = val_loss
            best_iter = iter
            torch.save(m.state_dict(), "best_model.pt")
    
    x_data, y_data = get_batch('train')
    logits, loss = m(x_data, y_data)
    
    train_losses.append(loss.item())
    
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

m.load_state_dict(torch.load("best_model.pt", map_location=device))
m.eval()

print(f"Best iteration: {best_iter}")
print(f"Best validation loss: {best_val:.4f}")

starting_context = torch.zeros((1, 1), dtype=torch.long, device=device)

with torch.no_grad():
    output = decode(m.generate(starting_context, max_new_tokens=100)[0].tolist())

with open("output.txt", "w", encoding="utf-8") as f:
    f.write(output)

print(output)

# plotting
plt.plot(range(1, max_iters + 1), train_losses, label='Train Loss', alpha=0.5)
plt.plot(val_steps, val_losses, label='Validation Loss')
plt.xlabel('Iteration')
plt.ylabel('Cross Entropy Loss')
plt.legend()
plt.savefig('loss_curve.png')
plt.show()
