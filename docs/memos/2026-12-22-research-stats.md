# Engineering memo — selection-aware statistics

Added pure Python helpers for independent-group percentile bootstrap intervals, per-template summaries of explicit observations, Holm-Bonferroni correction for exactly 12 candidate heads, and blocked max-statistic permutation with plus-one Monte Carlo p-values. Added synthetic regression coverage and documented assumptions, Research 001 evidence limits, and CPU-cost scaling.

Verification at commit `9194131a699abdda182fb8e8cd0a01e39ba45b0e`: focused Python tests 11 passed; Ruff check/format and `git diff --check` passed; five-workspace build passed without TypeScript/Vite warnings. Lint exited 0 with the existing unused `GPUBufferLike` warning. The full Node suite reported 111/111 but included synthetic Dense fixture forwards and mock benchmarks; this crossed the task’s broad no-inference boundary and is disclosed, not accepted as a clean gate. No pretrained model or physical GPU was used. Independent review found no correctness or scientific blocker and reran the focused 11 tests.

Limitations: no prompt-level Research 001 outcomes exist, so no corrected study result is produced. IID bootstrap and blocked permutations depend on caller-supplied valid experimental units/blocks. The iteration cap does not bound total CPU work for large input arrays. Full native CI and PR CI were not run because they execute fixture/model forwards. No PR, merge, package publication, or deployment occurred.

Next action: after the shared runtime-limit contract lands and an inference-containing CI window is explicitly allowed, integrate this branch, run exact-head CI, and keep any result tied to the integrated commit. Add caller-side input-size limits if a future public interface accepts large arbitrary datasets.
