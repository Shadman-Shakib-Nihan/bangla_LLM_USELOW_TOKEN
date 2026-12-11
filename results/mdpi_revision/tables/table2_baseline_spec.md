# Table 2 — Baseline Specification & Budget Accounting

| Arm | Method | Model / Identifier | Version / Notes | Budget | Budget tokenizer / accounting | Selection / compression rule | Extra compute / latency vs M1 |
|---|---|---|---|---:|---|---|---|
| C0 | No-context baseline | N/A | — | 0 | N/A | No evidence | 0 ms |
| dense_top5 | Dense retrieval top-5 concat | intfloat/multilingual-e5-small (retrieval) | top-k=5 passages | unbounded (observed mean prompt ~773 tok) | o200k_base counted for reporting | Concatenate top-5 retrieved passages | 0 ms model overhead (retrieval done upstream) |
| M1_B512 | Recursive rank-order evidence packaging | None (deterministic packer) | tokenizer-only | 512 | o200k_base; final context capped at 512 o200k tokens | Rank-order passages/sentences, pack until 512 o200k budget | ~0 ms (tokenizer-only) |
| RawTrunc_B512 | Raw truncation baseline | None (deterministic) | strict UTF-8-safe truncation | 512 | o200k_base; hard cap 512 | Truncate dense top-5 concatenation to 512 o200k tokens | ~0 ms (string truncation) |
| M2_B512 | Semantic sentence selection | intfloat/multilingual-e5-small (sentence relevance) | embedding-based selection | 512 | o200k_base; final context capped at 512 | Select semantically relevant sentences to fill 512 o200k budget | embedding/selection overhead (not ms-logged; >M1) |
| M3_BGERerank_B512 | Cross-encoder rerank + truncate | BAAI/bge-reranker-v2-m3 | sentence-transformers CrossEncoder, max_length=1024, batch_size=16 | 512 | o200k_base final hard cap (512) | Rerank top-10 passages by (question,passage) score; concatenate in reranked order; strict_truncate to 512 o200k tokens | Cross-encoder forward pass (10 pairs/query), device cpu/mps; overhead > M1 (not ms-logged) |
| M4_LLMLingua2_B512 | LLMLingua-2 compression + truncate | microsoft/llmlingua-2-xlm-roberta-large-meetingbank | llmlingua PromptCompressor, use_llmlingua2=True | 512 | Final output hard-capped to 512 o200k_base tokens; LLMLingua-2 compresses in its internal XLM-R tokenizer with target_token mapped proportionally from 512 o200k budget | Compress top-5 concatenation (force_tokens ['।','?','\n']) then strict_truncate to 512 o200k tokens | LLMLingua-2 model forward pass per over-budget query; overhead >> M1 (not ms-logged) |

*Notes.* All final budgets enforced/counted in `o200k_base` tokens for comparability. M4 internal compression target uses LLMLingua/XLM-R token units mapped from the o200k budget, then a final 512 o200k hard truncation is applied.
