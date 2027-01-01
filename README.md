# llm_from_scratch

Implementing an LLM from scratch using Python, experimenting with different tokenization algorithms, positional embeddings, caching, attention windows, etc.

- `nano_gpt/`: character-level models, from a bigram baseline (`bigram.py`) to a Transformer with RoPE, RMSNorm and KV caching (`gpt.py`).
- `gpt2/`: GPT-2 (124M) reproduction, following Karpathy's tutorial.

The scripts use relative paths, so run them from inside their own directory:

```bash
cd nano_gpt
python gpt.py
```
