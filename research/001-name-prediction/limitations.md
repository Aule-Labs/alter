# Limitations

- The templates are educational indirect-object-style prompts, not a complete
  reproduction of published IOI datasets or circuits.
- Name-pair and forward/reverse ordering are balanced controls for lexical and
  position effects. The explicit-name selection condition is a positive
  control, not a neutral-context control or a matched IOI control.
- GPT-2's tokenizer must encode each target and alternative as exactly one
  token; the native engine enforces this.
- The current scan implementation reloads the model for each candidate and is
  bounded by forward-pass and time budgets.
- Attention-head ablation zeroes the selected value-projection slice in the
  supported fused GPT-2 QKV layout. It does not remove a learned head from the
  checkpoint.
- A ranked head is not necessarily a unique causal mechanism. Correlated
  heads, prompt-template effects, and multiple comparisons remain unresolved.
- The scan reports aggregate group means, not individual per-example deltas.
  The displayed between-name-group standard deviation is descriptive and is not
  a confidence interval or a substitute for within-group uncertainty.
- The 192 head/group comparisons are exploratory; no multiple-comparison
  correction was applied.
- Only layer 0 of one pinned GPT-2 checkpoint was measured. No conclusion is
  established for other layers, model families, devices, or datasets.
