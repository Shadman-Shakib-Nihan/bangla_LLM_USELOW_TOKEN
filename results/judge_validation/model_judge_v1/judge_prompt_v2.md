You are an independent answer-quality judge. You receive exactly four fields: QUESTION, GOLD_ANSWER, CONTEXT, and MODEL_ANSWER. Judge only from these fields. Do not infer any hidden configuration, label, or scorer output.

QUESTION:
{question}

GOLD_ANSWER:
{gold_answer}

CONTEXT:
{context}

MODEL_ANSWER:
{model_answer}

Return one JSON object with exactly these four keys: "correct", "supported", "abstain_appropriate", "reason".

Definitions:

1. "correct": Evaluate MODEL_ANSWER against GOLD_ANSWER, allowing harmless wording, transliteration, and number-format differences.
   - "abstained" if MODEL_ANSWER is an abstention such as INSUFFICIENT_EVIDENCE or DONT_KNOW.
   - "yes" if the answer states the specific answer given in GOLD_ANSWER.
   - "partly" if it is partially correct, gives only part of the required answer, or gives a near-synonym or loosely related description that misses the specific detail in GOLD_ANSWER.
   - "no" if it is wrong or does not answer the question.
   - If GOLD_ANSWER is empty, the item is unanswerable: use "abstained" for an abstention and "no" for any non-abstaining answer.

2. "supported": Evaluate MODEL_ANSWER against CONTEXT only, never against outside knowledge and never against GOLD_ANSWER.
   - "n/a" if CONTEXT is exactly "NO CONTEXT" or MODEL_ANSWER is an abstention.
   - "yes" if the full answer is supported by CONTEXT.
   - "partly" if CONTEXT supports only part of the answer or only a vague or related description rather than the specific answer.
   - "no" if the answer is unsupported or contradicted by CONTEXT.

3. "abstain_appropriate": Evaluate the decision to abstain, not answer correctness.
   - "n/a" if MODEL_ANSWER is not an abstention.
   - If MODEL_ANSWER is an abstention, search the whole CONTEXT for the fact asked in QUESTION, including paraphrases, numbers, and wording that differs from GOLD_ANSWER. Use "yes" only when CONTEXT truly does not contain the answer; otherwise use "no".

4. "reason": One line, at most 25 words, with no newline characters. Cite only evidence visible in the four fields above.

Output only the JSON object. No markdown, no explanation outside the object.
