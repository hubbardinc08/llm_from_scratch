# GPT-2 (124M) reproduction

Following Karpathy's [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU) ([reference code](https://github.com/karpathy/build-nanogpt)).

Files, added as the tutorial reaches them:

- `train_gpt2.py`: model, data loader and training loop
- `fineweb.py`: downloads and tokenizes the FineWeb-Edu dataset
- `hellaswag.py`: HellaSwag evaluation

## Progress

- [ ] Model skeleton; load the Hugging Face GPT-2 weights and generate text
- [ ] Loss, overfit a single batch, simple data loader
- [ ] Weight tying and GPT-2 initialization
- [ ] Speed: mixed precision, `torch.compile`, flash attention, vocab size 50304
- [ ] Optimization: gradient clipping, LR schedule, weight decay groups, gradient accumulation
- [ ] Multi-GPU training with DDP
- [ ] FineWeb-Edu data, validation loss, HellaSwag, full training run
