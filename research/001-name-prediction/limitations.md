# Limitations

- The templates are educational indirect-object-style prompts, not a complete
  reproduction of published IOI datasets or circuits.
- GPT-2's tokenizer must encode each target and alternative as exactly one
  token; the native engine enforces this.
- The current scan implementation reloads the model for each candidate and is
  bounded by forward-pass and time budgets.
- Attention-head ablation zeroes the selected value-projection slice in the
  supported fused GPT-2 QKV layout. It does not remove a learned head from the
  checkpoint.
- A ranked head is not necessarily a unique causal mechanism. Correlated
  heads, prompt-template effects, and multiple comparisons remain unresolved.
- No pretrained result belongs in the repository until the explicit runner has
  completed and recorded the checkpoint identity and output.
