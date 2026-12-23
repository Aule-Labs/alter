"""Generate the Alter product summary PDF from checked-in research output.

Install the optional renderer with:
    python3.12 -m pip install -r docs/tools/requirements-pdf.txt

Run from any directory with:
    python3.12 docs/tools/generate_full_summary_pdf.py
"""

import argparse
import json
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / 'output' / 'pdf' / 'Alter-Full-Summary.pdf'
RESULTS_PATH = ROOT / 'research' / '001-name-prediction' / 'results' / 'name-preference-gpt2-layer0.json'
parser = argparse.ArgumentParser(description='Generate Alter’s full product summary from repository evidence.')
parser.add_argument('--output', type=Path, default=DEFAULT_OUT, help='PDF output path (default: output/pdf/Alter-Full-Summary.pdf)')
parser.add_argument('--source-commit', help='Exact source commit to print in the PDF footer (default: current checkout HEAD)')
args = parser.parse_args()
OUT = args.output.resolve()
OUT.parent.mkdir(parents=True, exist_ok=True)


def source_commit() -> str:
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short=12', 'HEAD'], cwd=ROOT, check=True,
            capture_output=True, text=True,
        )
        status = subprocess.run(
            ['git', 'status', '--porcelain'], cwd=ROOT, check=True,
            capture_output=True, text=True,
        )
        dirty = bool(status.stdout.strip())
        return result.stdout.strip() + ('; generated with working-tree edits' if dirty else '')
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def pooled_research_effects() -> tuple[dict[int, float], dict[int, float], dict[str, int], dict[str, int], int]:
    data = json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    scans = data.get('scans')
    if not isinstance(scans, list) or len(scans) != 16 or data.get('groupCount') != 16:
        raise ValueError('Research 001 source must contain exactly 16 measured groups.')
    totals: dict[str, dict[int, float]] = {'ioi-task': {}, 'explicit-name-control': {}}
    counts: dict[str, dict[int, int]] = {'ioi-task': {}, 'explicit-name-control': {}}
    group_counts: dict[str, int] = {'ioi-task': 0, 'explicit-name-control': 0}
    example_counts: dict[str, int] = {'ioi-task': 0, 'explicit-name-control': 0}
    cells = 0
    for group in scans:
        condition = group.get('condition')
        if condition not in totals:
            raise ValueError(f'Unexpected Research 001 condition: {condition!r}')
        example_count = group.get('exampleCount')
        candidates = group.get('scan', {}).get('rankedCandidates', [])
        if example_count != 6 or len(candidates) != 12:
            raise ValueError('Each research group must have six examples and twelve head candidates.')
        group_counts[condition] += 1
        example_counts[condition] += example_count
        for candidate in candidates:
            intervention = candidate.get('intervention', {})
            head = intervention.get('head')
            delta = candidate.get('metrics', {}).get('deltaMean')
            if type(head) is not int or not isinstance(delta, (int, float)):
                raise ValueError('Research candidate is missing a numeric head or delta mean.')
            totals[condition][head] = totals[condition].get(head, 0.0) + float(delta) * example_count
            counts[condition][head] = counts[condition].get(head, 0) + example_count
            cells += 1
    if cells != 192 or group_counts != {'ioi-task': 12, 'explicit-name-control': 4}:
        raise ValueError(f'Unexpected Research 001 coverage: {cells} cells, {group_counts} groups.')
    expected_heads = set(range(12))
    if any(set(totals[condition]) != expected_heads for condition in totals):
        raise ValueError('Research 001 must measure heads 0 through 11 in both conditions.')
    if example_counts != {'ioi-task': 72, 'explicit-name-control': 24}:
        raise ValueError(f'Unexpected Research 001 prompt counts: {example_counts}.')
    effects = {
        condition: {head: totals[condition][head] / counts[condition][head] for head in expected_heads}
        for condition in totals
    }
    if min(effects['ioi-task'], key=effects['ioi-task'].get) != 10:
        raise ValueError('Head 10 is no longer the most negative pooled task effect; review the report selection text.')
    return effects['ioi-task'], effects['explicit-name-control'], example_counts, group_counts, cells

PAPER = colors.HexColor('#F4F1EA')
INK = colors.HexColor('#222220')
MUTED = colors.HexColor('#6D6A64')
ACCENT = colors.HexColor('#C64A2B')
LINE = colors.HexColor('#D8D2C7')
WHITE = colors.white

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitle', fontName='Times-Bold', fontSize=43, leading=45, textColor=INK, spaceAfter=15))
styles.add(ParagraphStyle(name='CoverDeck', fontName='Helvetica', fontSize=15, leading=22, textColor=MUTED, spaceAfter=18))
styles.add(ParagraphStyle(name='H1Alter', fontName='Times-Bold', fontSize=25, leading=29, textColor=INK, spaceBefore=2, spaceAfter=12, keepWithNext=True))
styles.add(ParagraphStyle(name='H2Alter', fontName='Helvetica-Bold', fontSize=12, leading=16, textColor=ACCENT, spaceBefore=12, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name='BodyAlter', fontName='Helvetica', fontSize=9.4, leading=13.6, textColor=INK, spaceAfter=7))
styles.add(ParagraphStyle(name='SmallAlter', fontName='Helvetica', fontSize=8, leading=11, textColor=MUTED, spaceAfter=4))
styles.add(ParagraphStyle(name='BulletAlter', fontName='Helvetica', fontSize=9.1, leading=13.2, textColor=INK, leftIndent=13, firstLineIndent=-8, bulletIndent=0, spaceAfter=4))
styles.add(ParagraphStyle(name='CalloutAlter', fontName='Helvetica-Bold', fontSize=10, leading=14, textColor=INK, backColor=colors.HexColor('#EAE3D7'), borderColor=ACCENT, borderWidth=0, borderPadding=9, leftIndent=6, rightIndent=6, spaceBefore=5, spaceAfter=10))
styles.add(ParagraphStyle(name='TableHeadAlter', fontName='Helvetica-Bold', fontSize=8.3, leading=11, textColor=WHITE))
styles.add(ParagraphStyle(name='TableCellAlter', fontName='Helvetica', fontSize=8.1, leading=11.2, textColor=INK))
styles.add(ParagraphStyle(name='CodeAlter', fontName='Courier', fontSize=7.7, leading=10.5, textColor=INK, leftIndent=8, rightIndent=8, backColor=colors.HexColor('#ECE9E2'), borderPadding=6, spaceBefore=3, spaceAfter=7))

P = lambda s, style='BodyAlter': Paragraph(s, styles[style])
B = lambda s: Paragraph('&bull; ' + s, styles['BulletAlter'])

def page_chrome(canvas, doc):
    canvas.saveState()
    w, h = letter
    canvas.setFillColor(PAPER)
    canvas.rect(0, 0, w, h, stroke=0, fill=1)
    if doc.page > 1:
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.5)
        canvas.line(0.62*inch, h-0.50*inch, w-0.62*inch, h-0.50*inch)
        canvas.setFont('Helvetica-Bold', 7.5)
        canvas.setFillColor(MUTED)
        canvas.drawString(0.62*inch, h-0.39*inch, 'ALTER  /  PRODUCT AND ENGINEERING SUMMARY')
    canvas.setStrokeColor(LINE)
    canvas.line(0.62*inch, 0.48*inch, w-0.62*inch, 0.48*inch)
    canvas.setFont('Helvetica', 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(0.62*inch, 0.32*inch, f'Source: Aule-Labs/alter at {SOURCE_COMMIT}  |  Snapshot: {SNAPSHOT_DATE}')
    canvas.drawRightString(w-0.62*inch, 0.32*inch, f'{doc.page}')
    canvas.restoreState()


SOURCE_COMMIT = args.source_commit or source_commit()
SNAPSHOT_DATE = datetime.now(UTC).date().isoformat()
TASK_EFFECTS, CONTROL_EFFECTS, PROMPT_COUNTS, GROUP_COUNTS, TOTAL_CELLS = pooled_research_effects()
doc = SimpleDocTemplate(str(OUT), pagesize=letter, rightMargin=0.68*inch, leftMargin=0.68*inch, topMargin=0.72*inch, bottomMargin=0.68*inch, title='Alter - Full Product Summary', author='Alter engineering', subject='Product, architecture, supported behavior, evidence, and limitations')
story = []

# Page 1
story += [Spacer(1, 0.42*inch), P('Alter', 'CoverTitle'), P('Full product and engineering summary', 'CoverDeck'), P('A practical guide to the workbench, execution paths, evidence, privacy boundaries, and current support limits.', 'BodyAlter'), Spacer(1, 0.10*inch)]
call = Table([[P('<b>Deployment boundaries</b><br/>The web app is a static browser interface; native model execution runs on the user’s machine. MCP and npm release state are separate. See docs/execution/STATUS.md for the dated delivery record.', 'BodyAlter')]], colWidths=[6.9*inch])
call.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#EAE3D7')),('BOX',(0,0),(-1,-1),0.7,ACCENT),('LEFTPADDING',(0,0),(-1,-1),12),('RIGHTPADDING',(0,0),(-1,-1),12),('TOPPADDING',(0,0),(-1,-1),10),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [call, Spacer(1, 0.18*inch), P('What Alter is', 'H2Alter'), P('Alter is a local-first neural-network interpretability workbench. It inspects model files, runs bounded experiments on explicitly supported local models, compares a baseline with a named intervention, and exports measurements with their context. It is designed to make the experiment and its limits visible.', 'BodyAlter'), P('The central workflow is <b>Inspect, Intervene, Measure</b>: validate tensor structure and statistics; apply a controlled change to a supported component; then quantify the change for a defined metric and evaluation set.', 'BodyAlter'), P('Interpret every measured change within the tested model, prompts, intervention, backend, budget, and metric. The result applies to that experiment.', 'CalloutAlter'), P('At a glance', 'H2Alter')]
rows = [
 [P('Surface','TableHeadAlter'), P('Purpose','TableHeadAlter'), P('Boundary','TableHeadAlter')],
 [P('Browser workbench','TableCellAlter'), P('Inspect local Safetensors files; execute the documented Dense v1 subset.','TableCellAlter'), P('Static hosting serves files; the browser workbench executes only its documented Dense v1 subset.','TableCellAlter')],
 [P('Native engine and CLI','TableCellAlter'), P('Run supported local model experiments through the native engine and CLI.','TableCellAlter'), P('Model-family support and hardware verification are listed in the source status record.','TableCellAlter')],
 [P('MCP and SDK','TableCellAlter'), P('Optional remote job interface and typed contract/artifact validation.','TableCellAlter'), P('MCP is a separate job interface; the SDK validates contracts and artifacts.','TableCellAlter')],
]
t = Table(rows, colWidths=[1.25*inch,3.05*inch,2.6*inch], repeatRows=1)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),ACCENT),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#FAF8F2')),('GRID',(0,0),(-1,-1),0.35,LINE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [t, PageBreak()]

# Page 2
story += [P('A focused interpretability loop', 'H1Alter'), P('Alter keeps the same model, input set, evaluation metric, and execution budget across the baseline and modified pass wherever possible. This makes the comparison easier to interpret and reproduce.', 'BodyAlter'), P('Inspect', 'H2Alter'), B('Choose local Safetensors files or use the bundled deterministic Dense fixture. The browser workbench validates headers, tensor names, shapes, and types before presenting them.'), B('Review bounded statistics. Large tensors are sampled under a configured budget; the UI labels them as sampled rather than implying a full scan.'), B('Treat architecture labels as metadata. A collection of tensors is not automatically a runnable model graph.'), P('Intervene', 'H2Alter'), B('Use only an intervention exposed by the selected, verified execution path: browser Dense hidden-layer activation scaling, or one of the documented native GPT-2 interventions.'), B('Ablation and masking are conditional experiments. Reversible in-memory masking does not export a modified checkpoint.'), P('Measure', 'H2Alter'), B('Compare the chosen output metric, target or contrast, evaluation examples, and relevant warnings.'), B('Export a versioned artifact containing experiment context and measurements. Artifact validation checks structure and internal consistency; it does not independently rerun the model.'), P('Landing page and Workbench', 'H2Alter'), P('The landing page presents the local-first workflow, direct technical copy, one product screenshot, the Fig. 01 intervention schematic, and the Research 001 result figure. Fig. 01 is illustrative; the screenshot shows a local Dense test fixture, not pretrained inference evidence.', 'BodyAlter'), P('The empty Workbench state offers a primary file-picker action and a secondary bundled-fixture action. The native file input stays visually hidden and is triggered from the styled control. The empty-state explanation is laid out as aligned key-value rows. The left sidebar uses a single clear action when no model is loaded.', 'BodyAlter'), P('The UI distinguishes model metadata from execution paths and reports when browser capabilities or resource checks prevent work.', 'BodyAlter'), P('Public entry points', 'H2Alter')]
links = Table([[P('<b>Landing</b><br/><link href="https://rangan.xyz/alter-ai/" color="#C64A2B">rangan.xyz/alter-ai</link>','TableCellAlter'), P('<b>Workbench</b><br/><link href="https://rangan.xyz/alter-ai/workbench" color="#C64A2B">rangan.xyz/alter-ai/workbench</link>','TableCellAlter'), P('<b>LLM guide</b><br/><link href="https://rangan.xyz/alter-ai/llms.txt" color="#C64A2B">rangan.xyz/alter-ai/llms.txt</link>','TableCellAlter')]], colWidths=[2.3*inch]*3)
links.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#FAF8F2')),('BOX',(0,0),(-1,-1),0.35,LINE),('INNERGRID',(0,0),(-1,-1),0.35,LINE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),8),('BOTTOMPADDING',(0,0),(-1,-1),8)]))
story += [links, PageBreak()]

# Page 3
story += [P('Local GPT-2 experiments', 'H1Alter'), P('The optional Python engine and Node CLI operate on model files already on the user\'s machine. The supported native checkpoint path is a local Hugging Face GPT-2-compatible causal language model with a usable local tokenizer and Safetensors weights. Model weights are never downloaded automatically, and model-supplied code is not executed.', 'BodyAlter'), P('Documented measurement objectives', 'H2Alter'), B('Target-token probability.'), B('Positive-minus-negative target-token logit difference.'), B('Next-token cross-entropy.'), B('One-token perplexity over the supplied one-token targets. This is not corpus or full-sequence perplexity.'), P('Documented interventions', 'H2Alter'), B('MLP-channel, attention-head, and layer-contribution ablations.'), B('Activation scaling and reversible in-memory weight masking.'), B('Explicit GPT-2 activation capture and patching at named token positions.'), P('Bounded operations and evidence', 'H2Alter'), P('Component scans rank the supplied candidates by their observed metric effect. They are not an automatic circuit-discovery method. Dataset experiments run on supplied JSONL examples and retain the evaluation context, completed rows, failures, and paired summaries. Aggregates describe only the supplied examples and completed results.', 'BodyAlter'), P('Versioned artifacts record model identity and a fingerprint, evaluation set, intervention, budget, metrics, warnings, and limitations. They avoid embedding model weights and local filesystem paths by default. Validation confirms recorded schema and consistency, not independent reproducibility.', 'BodyAlter'), P('Typical CLI workflow', 'H2Alter'), P('Inspect a local model and tensors; choose a defined experiment; run it with explicit intervention parameters and output path; then verify or compare the exported artifact. Exact flags and supported operations are documented in the CLI command reference.', 'BodyAlter'), P('Native family support is limited to adapters whose reference comparisons pass in the documented test environment. Do not infer CUDA or MPS hardware behavior from CPU fixture tests; see docs/execution/STATUS.md for the tested paths.', 'CalloutAlter'), PageBreak()]

# Page 4
story += [P('Inspection first, narrow execution subset', 'H1Alter'), P('The browser opens user-selected files with the file picker. Model files are read and processed on the device; they are not uploaded to the landing host. Safetensors that pass header validation can be inspected even when their architecture is not executable in the browser.', 'BodyAlter'), P('Dense v1 execution contract', 'H2Alter'), B('A bundled deterministic fixture is available without a download. It is synthetic test data, not a pretrained model.'), B('User-supplied execution requires a matching `config.json`, an evaluation vector and target, and all declared layer weight and bias tensors.'), B('The graph has two to eight Dense layers. Dimensions are limited to 4,096. Weights and biases must be F32, row-major, correctly shaped, and referenced once.'), B('Hidden layers use ReLU or no activation; the final logits layer is unactivated. Mapped execution parameters are limited to 32 MiB.'), P('Key browser admission limits', 'H2Alter')]
limits = [
 [P('Resource','TableHeadAlter'), P('Limit','TableHeadAlter'), P('Meaning','TableHeadAlter')],
 [P('Browser files','TableCellAlter'), P('3,000,000,000 bytes; config.json 1 MiB','TableCellAlter'), P('Admission caps from packages/webgpu/src/resource.ts.','TableCellAlter')],
 [P('Browser Safetensors','TableCellAlter'), P('16 MiB per header; 32 MiB total; 64 shards; 100,000 tensors','TableCellAlter'), P('Bounds browser header parsing; packages/webgpu/src/resource.ts.','TableCellAlter')],
 [P('Native Safetensors','TableCellAlter'), P('config 2 MiB; 16 MiB per header; 32 MiB total; 128 shards; 50,000 tensors','TableCellAlter'), P('Separate native parser caps; packages/engine/src/alter_engine/safetensors.py.','TableCellAlter')],
 [P('Dense graph','TableCellAlter'), P('2–8 layers; dimensions ≤4,096; 32 MiB F32 parameters','TableCellAlter'), P('Explicit browser execution contract; packages/webgpu/src/dense-safetensors.ts.','TableCellAlter')],
 [P('Browser budget','TableCellAlter'), P('1 GiB estimated CPU; 512 MiB Alter-owned GPU buffers; batch 1','TableCellAlter'), P('GPU budget does not represent total free VRAM.','TableCellAlter')],
 [P('Browser experiment','TableCellAlter'), P('8 examples; 128 context; 8 candidates; 16 passes; 120 s','TableCellAlter'), P('One concurrent experiment; packages/webgpu/src/resource.ts.','TableCellAlter')],
 [P('Native defaults','TableCellAlter'), P('10 GiB model; 32 GiB CPU; batch 1; 1,024 context; 128 examples; 32 candidates; 256 passes; 1,800 s; 1 concurrent run','TableCellAlter'), P('Caller-overridable defaults in packages/engine/src/alter_engine/experiments.py.','TableCellAlter')],
]
t = Table(limits, colWidths=[1.2*inch,2.55*inch,3.15*inch], repeatRows=1)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),ACCENT),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#FAF8F2')),('GRID',(0,0),(-1,-1),0.35,LINE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [t, Spacer(1, 8), P('The limits above are source-specific guards. WebGPU does not expose total free VRAM, so the GPU budget covers Alter-owned buffers rather than all browser and driver allocations.', 'BodyAlter'), PageBreak()]

# Page 5
story += [P('Separate execution paths', 'H1Alter'), P('Alter is a set of cooperating local and optional remote components, not one hosted inference server.', 'BodyAlter')]
arch_rows = [
 [P('Component','TableHeadAlter'),P('Role','TableHeadAlter'),P('Trust and deployment boundary','TableHeadAlter')],
 [P('Web app','TableCellAlter'),P('React landing and browser Workbench.','TableCellAlter'),P('Static assets are served from the personal site. Selected model files stay in the browser.','TableCellAlter')],
 [P('Native engine','TableCellAlter'),P('Python model loading, measurements, interventions, and artifacts.','TableCellAlter'),P('Runs on the operator\'s computer against explicitly provided local files.','TableCellAlter')],
 [P('Node CLI','TableCellAlter'),P('User-facing commands for model inspection and experiments.','TableCellAlter'),P('Calls the local Python environment; does not auto-install model weights or large inference extras.','TableCellAlter')],
 [P('MCP service + bridge','TableCellAlter'),P('Optional job and tool interface with local execution.','TableCellAlter'),P('The remote service handles bounded requests and results; model files and local execution stay with the separately configured local bridge.','TableCellAlter')],
 [P('Shared contracts + SDK','TableCellAlter'),P('Versioned schemas, JSON Schema, and artifact validation.','TableCellAlter'),P('Contracts define shape and consistency; the SDK is not an inference engine or hosted transport.','TableCellAlter')],
]
t=Table(arch_rows,colWidths=[1.35*inch,2.15*inch,3.4*inch],repeatRows=1)
t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),ACCENT),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#FAF8F2')),('GRID',(0,0),(-1,-1),0.35,LINE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [t, P('Privacy and operations', 'H2Alter'), B('The landing host serves static web assets. It does not receive local model weights for browser inspection and does not perform inference.'), B('The native engine and CLI read local files on the machine that runs them. Artifacts do not include model weights or local paths by default.'), B('Optional MCP use sends bounded requests and results to the configured service. The local bridge accesses model files. Keep API keys outside source control; MCP sessions and jobs are in memory.'), P('Delivery state', 'H2Alter'), P('Source, static-site, and native/MCP delivery are separate. The dated route and service state is recorded in docs/execution/STATUS.md; this summary avoids duplicating deployment results that can change independently.', 'BodyAlter'), P('Repository terms', 'H2Alter'), P('The repository root LICENSE is the authority for this checkout’s terms. Read it directly before redistributing Alter.', 'BodyAlter'), PageBreak()]

# Page 6: weight geometry diagnostics and bounded readers
story += [
    P('Weight Diff and Conflict Radar', 'H1Alter'),
    P('Weight Diff compares a base checkpoint with a target. Conflict Radar compares two candidate changes against one common base. Both describe tensor-value geometry; they do not run the checkpoints, measure behavior, or score merge quality.', 'CalloutAlter'),
    P('What a report measures', 'H2Alter'),
    B('Match tensors by exact name across shard layouts. For compatible F32, F16, and BF16 tensors, report norms and relative changes, cosine similarity, maximum and mean absolute delta, and the share above the declared noise floor.'),
    B('Radar compares candidate deltas with cosine similarity, sign-conflict rate, active overlap, and magnitude ratio. Labels such as aligned and high_conflict are weight-geometry heuristics, not merge advice.'),
    B('Report missing tensors, incompatible shapes, unsupported dtypes, and non-finite values explicitly. Only recognized vocabulary embedding/output-head changes with a first-axis size difference compare their common row prefix.'),
    P('Native CLI and browser paths', 'H2Alter'),
    P('The native commands are <font name="Courier">alter diff &lt;base&gt; &lt;target&gt;</font> and <font name="Courier">alter radar &lt;base&gt; &lt;model-a&gt; &lt;model-b&gt;</font>. They run on CPU and stream selected Safetensors byte ranges from explicitly supplied local files or HTTP/HTTPS sources. Remote reads use exact HTTP Range requests; the CLI never fetches a complete remote checkpoint automatically.', 'BodyAlter'),
    P('The Workbench comparison runs in a Web Worker. It reads file slices from user-selected local files or ranges from a user-entered HTTP source. Remote browser sources must allow CORS and honor Range requests. The Workbench downloads versioned JSON reports and SVG visualizations; the native CLI generates the self-contained HTML report. Browser comparison does not execute a Transformer or produce attention-head slices; a versioned native JSON report can be loaded for those slices. Family-name mappings categorize tensors but do not enable inference.', 'BodyAlter'),
    P('Native head slices are included only when every compared source has a complete and identical query-head, KV-head, and head-dimension tuple. Missing or differing layouts produce a structured warning and no slices; ordinary tensor metrics remain available.', 'BodyAlter'),
    P('Important resource limits', 'H2Alter'),
]
radar_rows = [
    [P('Limit','TableHeadAlter'), P('What it bounds','TableHeadAlter')],
    [P('Native numeric working set','TableCellAlter'), P('Default 256 MiB accounting ceiling for decoded numeric chunks; callers can lower it. This is not a total process-memory or RSS cap. Headers, report rows, rollups, and selectors use additional memory.','TableCellAlter')],
    [P('Native head slices','TableCellAlter'), P('At most 4,096 slices per tensor and 25,000 per run; query/KV head counts and head dimension each cap at 4,096.','TableCellAlter')],
    [P('Regex filters','TableCellAlter'), P('At most 256 patterns, each no longer than 4,096 characters, with a 10 ms per-name search timeout and an operation deadline.','TableCellAlter')],
    [P('Source validation','TableCellAlter'), P('Bounded headers, indexes, tensor counts, shards, selected source bytes, operation time, and browser chunks. The CLI and browser use separate source limits.','TableCellAlter')],
]
radar_table = Table(radar_rows, colWidths=[1.55*inch, 5.05*inch], repeatRows=1)
radar_table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),ACCENT),('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#FAF8F2')),('GRID',(0,0),(-1,-1),0.35,LINE),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
story += [radar_table, P('A small tensor delta does not establish similar outputs; a large or conflicting delta does not establish different task behavior. Use an explicitly supported execution path and defined evaluation when asking a behavioral question.', 'BodyAlter'), PageBreak()]

# Page 7: measured result and its selection context
story += [
    P('Name-preference attention-head ablation', 'H1Alter'),
    P('Research 001 measures paired changes to target-minus-alternative logits after zeroing one GPT-2 layer-zero attention head. The signed effect is modified value minus baseline; positive values raise the target’s relative logit.', 'BodyAlter'),
    P('Coverage from the raw scan', 'H2Alter'),
    P(f"The dataset has {PROMPT_COUNTS['ioi-task']} indirect-object-style task prompts across {GROUP_COUNTS['ioi-task']} groups and {PROMPT_COUNTS['explicit-name-control']} explicit-name positive-control prompts across {GROUP_COUNTS['explicit-name-control']} groups. Each group contains six examples and scans all {len(TASK_EFFECTS)} candidate heads.", 'BodyAlter'),
    P(f"The {TOTAL_CELLS} completed cells are {len(TASK_EFFECTS)} heads × {GROUP_COUNTS['ioi-task'] + GROUP_COUNTS['explicit-name-control']} condition groups: {GROUP_COUNTS['ioi-task'] * len(TASK_EFFECTS)} task cells plus {GROUP_COUNTS['explicit-name-control'] * len(TASK_EFFECTS)} positive-control cells.", 'BodyAlter'),
    P(f'Pooled effects across all {len(TASK_EFFECTS)} heads', 'H2Alter'),
    P('Each value is the example-count-weighted mean of the 16 group means, computed from research/001-name-prediction/results/name-preference-gpt2-layer0.json.', 'SmallAlter'),
]
research_rows = [
    [P('Layer-0 head','TableHeadAlter'), P('Task mean Δ (logits)','TableHeadAlter'), P('Explicit-name control mean Δ (logits)','TableHeadAlter')]
]
for head in sorted(TASK_EFFECTS):
    research_rows.append([
        P(f'<b>{head}</b>' if head == 10 else str(head), 'TableCellAlter'),
        P(f'{TASK_EFFECTS[head]:+.3f}', 'TableCellAlter'),
        P(f'{CONTROL_EFFECTS[head]:+.3f}', 'TableCellAlter'),
    ])
research_table = Table(research_rows, colWidths=[1.4*inch, 2.55*inch, 2.95*inch], repeatRows=1)
research_table.setStyle(TableStyle([
    ('BACKGROUND',(0,0),(-1,0),ACCENT),
    ('BACKGROUND',(0,1),(-1,-1),colors.HexColor('#FAF8F2')),
    ('BACKGROUND',(0,11),(-1,11),colors.HexColor('#F1DDD4')),
    ('GRID',(0,0),(-1,-1),0.35,LINE),
    ('VALIGN',(0,0),(-1,-1),'TOP'),
    ('ALIGN',(1,1),(-1,-1),'RIGHT'),
    ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
    ('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4),
]))
story += [research_table, Spacer(1, 5),
    P(f"The landing page spotlights Head 10 because its {TASK_EFFECTS[10]:+.3f}-logit task mean is the most negative of these {len(TASK_EFFECTS)} scanned heads. That selection and value come from the same data; there is no multiple-comparison correction or held-out prompt set.", 'BodyAlter'),
    P("The explicit-name condition is a positive control, not a matched neutral-context control. Group means are descriptive; the raw scan does not provide individual-prompt deltas or within-group confidence intervals. See research/001-name-prediction/methodology.md for construction and interpretation.", 'SmallAlter'),
    PageBreak()]

# Page 7: evidence and remaining boundaries
story += [
    P('Evidence and boundaries', 'H1Alter'),
    P('Build, test, browser, CI, and deployment claims change with the source revision. The single generated test-count record is docs/dev/test-counts.md; it names its commands and commit. Detailed delivery state is in docs/execution/STATUS.md.', 'BodyAlter'),
    P('What this does not do', 'H2Alter'),
    B('Alter has no closed or API-only model adapters and does not run model inference in the cloud. The optional MCP service is a separate control interface; local execution stays with the configured bridge.'),
    B('The browser workbench executes the explicit Dense v1 graph. Tensor inspection does not make a transformer checkpoint runnable.'),
    B('A model family is supported only when its reference comparison passes in the documented test environment. Hardware results do not transfer to CUDA, MPS, MLX, or WebGPU devices that were not exercised.'),
    B('Large tensor statistics may be sampled; the UI and exported result identify sampled values.'),
    P('Source and delivery', 'H2Alter'),
    P('The raw Research 001 result, deterministic dataset, methodology, limitations, and reproduction commands live under research/001-name-prediction/. The current static deployment, MCP service, and package release state are recorded separately in docs/execution/STATUS.md.', 'BodyAlter'),
    P('Reference links', 'H2Alter'),
    P('<link href="https://github.com/Aule-Labs/alter" color="#C64A2B">Source repository</link>  |  <link href="https://rangan.xyz/alter-ai/llms.txt" color="#C64A2B">Public product guide</link>  |  <link href="https://rangan.xyz/alter-ai/" color="#C64A2B">Landing page</link>  |  <link href="https://rangan.xyz/alter-ai/workbench" color="#C64A2B">Workbench</link>', 'SmallAlter'),
    P('This summary is an orientation document. Read the source contract, support status, and root LICENSE before relying on an exact limit or redistributing Alter.', 'SmallAlter')]

doc.build(story, onFirstPage=page_chrome, onLaterPages=page_chrome)
print(OUT)
