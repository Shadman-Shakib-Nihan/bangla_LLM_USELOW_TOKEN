# Phase 5 v3 prompts

C0 uses a different instruction from C1-C3. C0 is a general-knowledge memory
baseline, not an ablation of retrieval. C1-C3 use the retrieval-augmented
instruction and the sentinel `INSUFFICIENT_EVIDENCE`.

## C1-C3 (retrieval-augmented)

```text
Answer the question using only the context below. If the context does not contain the answer, reply exactly: INSUFFICIENT_EVIDENCE. Give a short answer in Bangla.

Context:
{context}

Question: {question}
Answer:
```

## C0 (no retrieval; memory baseline, different instruction)

```text
Answer the question from your general knowledge. Give a short answer in Bangla. If you do not know, reply exactly: DONT_KNOW.

Question: {question}
Answer:
```
