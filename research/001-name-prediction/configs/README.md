# Evaluation configurations

The scan runner creates one temporary JSON evaluation file per negative-token
group. Those files are generated from the deterministic JSONL dataset and are
not committed because they are reproducible derivatives. Each file follows
the existing engine shape:

```json
{
  "metric": "logit-difference",
  "negativeTokenText": " Bob",
  "examples": [{"inputText": "...", "targetText": " Alice"}]
}
```
