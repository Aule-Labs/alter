# Independent reference comparison

`scripts/reference_attention_head.py` is an independent Hugging Face/PyTorch
calculation. It does not import Alter's intervention or metric functions. It
zeros the selected value-projection slice directly in the GPT-2 fused Q/K/V
output and compares the same logits used by Alter.

Run it with an explicit local checkpoint:

```powershell
py -3 research/001-name-prediction/scripts/reference_attention_head.py `
  --model C:\path\to\local\gpt2 `
  --prompt "When Alice and Bob went to the store, Alice gave a book to Bob. Bob gave the book to" `
  --target " Alice" --negative " Bob" --layer 0 --head 0
```

The comparison must use the same prompt, target, negative token, layer, head,
checkpoint, tokenizer, and precision. A result is not accepted as parity until
the reported logits agree within the documented numerical tolerance.

Observed on the pinned GPT-2 checkpoint for the first generated Alice/Bob
prompt, layer 0 head 0, float32 CPU: both implementations reported baseline
`3.3051376342773438`, modified `3.0233078002929688`, and delta
`-0.281829833984375`.
