# Patch list re-mapped to "manuscripts 15.pdf" (LaTeX source not available; nothing edited)
Quotes are from the PDF text. Counts: 11 already applied, 8 need change, 9 not applicable.

| # | Status | Where | Matching text / reason |
|---|---|---|---|
| 1 | Not applicable | Abstract | Old Qwen sentence is gone. Abstract says "truncation stayed within 2.4 points of full context with a second generator and in a small Telugu check" |
| 2 | Not applicable | Abstract | No abstention claim in the abstract |
| 3 | NEEDS CHANGE | Abstract | No mention of held-out recall. "On our Bangla benchmark, the cut was enough" |
| 4 | Already applied | 3.3 | "a frozen judge (gemini-3.5-flash-lite, temperature 0)" |
| 5 | Not applicable | 3.5 | No second family. "Other contrasts are reported as effect sizes with intervals and without hypothesis tests" |
| 6 | Not applicable | 3.5 | Old "not fully materialized" text is gone |
| 7 | Already applied | 4.3, Fig. 5a, Table 10 | "19.6 pp below M1 ([13.8, 25.4])" |
| 8 | Already applied | 4.3 | "byte-identical contexts for 250 of the 275 test items" (checked: 200 of these are answerable) |
| 9 | Already applied | Fig. 5a | "M1 − Dense top-5 ... +0.0 [-3.1, +3.1]" |
| 10 | NEEDS CHANGE | 4.3, Table 7 | Only M1 − M2 is given: "difference at 512 tokens −0.3 pp, CI [−2.7, 2.1]". Dense, M3 and M4 are missing |
| 11 | Not applicable | Figures | Old caption text is gone |
| 12 | Already applied (no p-values) | 4.4 | "76.5% vs 66.7%; paired +9.8 pp, CI [2.0, 19.6]" and "−13.7 pp for M3, CI [−25.5, −3.9]" |
| 13 | Already applied | Table 8 | Qwen strict 75.0 and 76.7 (lenient and unanswerable results not reported) |
| 14 | Already applied | 4.5 | "−1.8 pp, CI [−4.9, 1.3]", no p-value |
| 15 | Already applied | 4.5 | "+7.6 pp, CI [2.2, 13.0]", no p-value |
| 16 | Not applicable | 4.5 | Qwen M1 − C0 is not reported |
| 17 | Not applicable | 3.4 | ITT is not reported: "on the 223 completed answerable items" |
| 18 | Already applied | Table 8 | C0 14.3, dense 76.7, M1 75.0, M2 67.4 |
| 19 | Already applied | Fig. 12 | Replaced by a new figure |
| 20 | NEEDS CHANGE | 5.1 | "On this benchmark, truncation was enough at 512 tokens." |
| 21 | NEEDS CHANGE | 4.4, 5.3 | "Corpora in which answers lie deeper in the ranked list were not tested"; "median offset 40.5 tokens" |
| 22 | NEEDS CHANGE | 3.4 | "gpt-oss-120b through the Groq API; all generation and judging runs took place between 24 November and 11 December 2026" |
| 23 | Not applicable | Data Availability | No numbers file is named. The new judgments must be added to the released dataset and code |
| 24 | NEEDS CHANGE | 3.5 | "labelled 200 answers sampled from a 100-item subset" |
| 25 | NEEDS CHANGE | 4.6, 5.3 | "190 of 200 sampled answers (95.0%, κ = 0.927; Table 9)" |
| 26 | NEEDS CHANGE (second judge only) | 4.6 | Frozen values are in Table 5. Second-judge values are missing |
| 27 | Not applicable | 4.4 | Not to be added. Abstention here is matched on the sentinel text, so it does not depend on either judge |
| 28 | Already applied | 5.3 | "These checks bound the judge's error on the strict decision but do not remove it"; "Conclusions about abstention should rest on the 15 naturally unanswerable items" |
