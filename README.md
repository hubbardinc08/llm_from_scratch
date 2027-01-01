# llm_from_scratch

- `nano_gpt/`: character-level models, from a bigram baseline (`bigram.py`) to a Transformer with RoPE and RMSNorm (`gpt.py`). A KV-cache version of `gpt.py` is on the `kv-cache` branch.
- `gpt2/`: GPT-2 (124M) reproduction, following Karpathy's tutorial.

The scripts use relative paths, so run them from inside their own directory:

```bash
cd nano_gpt
python gpt.py
```
