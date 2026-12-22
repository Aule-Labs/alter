# Full Summary PDF correction

Updated the Full Summary generator to use the repository’s Research 001 JSON instead of hard-coded effect values. It validates the 16 source groups, 12 heads per group, 192 completed cells, and the 72 task / 24 control example split before rendering. The PDF now shows pooled results for all 12 heads and explains that Head 10 is selected from this same candidate set. Tables and links use the landing page terracotta accent; the cover kicker and decorative section labels are gone. Repeated general caveats were consolidated, MITNC was removed, and browser versus native parser limits are cited to their source files.

The generator is `docs/tools/generate_full_summary_pdf.py`; its optional renderer is pinned in `docs/tools/requirements-pdf.txt`. The generated output is ignored under `output/pdf/Alter-Full-Summary.pdf`.

## Verification

- `/tmp/alter-py-env/bin/ruff check docs/tools/generate_full_summary_pdf.py` — passed.
- `/tmp/alter-py-env/bin/python -m compileall -q docs/tools/generate_full_summary_pdf.py` — passed.
- `PYTHONPATH=/tmp/alter-pdf-deps /tmp/alter-py-env/bin/python docs/tools/generate_full_summary_pdf.py --output /tmp/Alter-Full-Summary-review.pdf` — passed; generated seven pages from the checked-in JSON.
- PDF text extraction checks using `pypdf` — passed: all 12 heads, the 192-cell definition, Head 10 selection context, browser/native admission counts, API/cloud boundary, no MITNC, no kicker, and no duplicated test totals.
- `git diff --check` — passed.
- The initial literal text check did not account for PDF line wrapping. The normalized extraction check passed; no PDF content was missing.

No application or engine behavior changed, so the web build and model test suites were not rerun. The generator currently describes the baseline source snapshot; regenerate and review the text after the runtime hardware work is integrated. It points readers to `docs/dev/test-counts.md`, which the coordinator is adding as the single generated test-count source.
