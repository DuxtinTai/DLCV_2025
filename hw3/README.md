# Vision-Language Reasoning and Generation

## Problem
Produce text grounded in images (e.g., QA or captions) and improve faithfulness and fluency in multimodal generation.

## Techniques
- LLaVA-style vision-language models
- Contrastive decoding (VCD)
- LoRA adaptation for decoder-based models
- CLIP-based reranking and beam search

## My Approach
- P1: ran LLaVA inference with contrastive decoding and tuned alpha/beta/noise-step to reduce hallucination.
- P2: built a decoder with image tokens, applied LoRA, and reranked beams with CLIP to improve visual relevance.
- Automated evaluations and kept detailed logs for comparisons.

## Key Folders
- `llava` - vision-language model assets
- `src` - inference and decoding code
- `submission` - final outputs
- `runs` - logs and experiment traces
