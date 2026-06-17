# Eminem Lyrics GPT

A character-level GPT trained on Eminem lyrics, built from scratch using PyTorch.

## Overview

Decoder-only Transformer trained on a cleaned Eminem lyrics dataset. The model learns to generate Eminem-style text character by character, built incrementally from a Bigram baseline up to a full Transformer with multi-head attention, feedforward layers, residual connections, and layer normalization.

## Architecture

- Token + positional embeddings
- 6 Transformer blocks
- Multi-head self-attention (8 heads × 16 dim)
- FeedForward (4× expansion with ReLU)
- Residual connections + Layer normalization
- Dropout (0.2) for regularization
- AdamW optimizer

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| block_size | 128 |
| batch_size | 64 |
| n_embd | 128 |
| n_heads | 8 |
| n_layers | 6 |
| dropout | 0.2 |
| max_steps | 20000 |
| learning_rate | 3e-4 |

## Results

| Stage | Train Loss | Val Loss |
|-------|-----------|---------|
| Bigram baseline | ~2.62 | ~2.62 |
| + single head attention | ~2.47 | ~2.47 |
| + positional embeddings | ~2.42 | ~2.42 |
| + multi-head attention | ~2.32 | ~2.32 |
| + feedforward | ~2.16 | ~2.16 |
| + blocks + layernorm + residuals | ~1.98 | ~2.00 |
| final (scaled + dropout) | ~1.41 | ~1.52 |

## Sample Output
step 9000: train loss 1.4096, val loss 1.5165

eminem rund at dre bumps
you gon' nwanck but you bullshit saw?
i'm a
i counry home, crity?
now, you're frunk so goones and get one
gunched, even if down't
'cause i done's feel us not toppin' bitchong
i taek i all ay nigga tookin' fall on this intalousuion
oppectophed always are pain
with you knessess wit
why i women't matter the beef
so i can't got to my porm enough, difty with i feelt to call in pant
pushed to ear kids living
cause ain't no tap it indered throom for realsers with my lice tonigh