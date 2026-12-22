# Erratum: quality-scope text in fuv-check.json (2026-12-21)

The `scope` field of [fuv-check.json](fuv-check.json) is descriptive text. No decision rule reads it.

**What stays unchanged:**
* `fuv-check.json` is kept verbatim.
* The registered decision **COMPLETE** and every measured value are unchanged.

Three statements in the `scope` field are wrong:

1. **Margin.** The earlier validation compared the prefill perplexity of BP2 with the **bf16x3** dot against BP2 with the
   **IEEE** dot.
   * Its margin was **±0.2 %, not ±0.5 %**.
   * It covered Llama-3.1-8B-Instruct and Qwen2.5-7B-Instruct at **17,408 and 32,608 tokens** (two-chunk prefill).
   * All four cells were equivalent within ±0.2 %.
   * The statement that "the ±0.2 % bound" is untested is wrong: it was tested for this comparison.
   * The 8 FUV anchors are a **bitwise reproduction check** of those earlier log-probs, not a new equivalence test.
2. **The +1.98 % against BF16 KV** (Qwen, padding fix + K-min + BP2) is a measured **degradation**, not an equivalence.
   * The equivalence result (±0.2 %, Qwen, 17,408 tokens) compares BP2 with the original per-request prefill path.
3. **Which model each decode check covered.** The GPU bitwise checks of D1 / D2 / M1 were run on **Qwen**. The GPU bitwise
   check of T1 was run on **Llama**. T1 on Qwen was checked only in a CPU interpreter.

The corrected scope is the "Quality" section of [README.md](README.md).
