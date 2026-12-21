import { useState } from "react";
import "./Landing.css";
import { BrandMark } from "../components/BrandMark.js";

const workbenchHref = "/alter-ai/workbench";
const repositoryHref = "https://github.com/Aule-Labs/alter";
const cliReadmeHref = `${repositoryHref}/blob/main/packages/cli/README.md`;
const researchBase = `${repositoryHref}/blob/main/research/001-name-prediction`;
const researchFigure = new URL("../../../../research/001-name-prediction/figures/name-preference-gpt2-layer0.svg", import.meta.url).href;
const sourceSetupCommand = "git clone https://github.com/Aule-Labs/alter.git\ncd alter && npm ci";

function InterventionFigure() {
  const values = [
    .2, .62, .38, .78, .32, .55, .24, .72,
    .48, .29, .84, .43, .66, .36, .9, .51,
    .31, .75, .45, .58, .27, .88, .4, .69,
    .82, .34, .63, .21, .74, .46, .57, .3,
    .41, .93, .28, .67, .5, .77, .35, .61,
    .7, .39, .86, .25, .56, .33, .8, .47,
  ];
  return (
    <figure className="landing-figure">
      <figcaption className="landing-figure-head">
        <span>SCHEMATIC / INTERVENTION IN AN ORDERED SYSTEM</span>
        <span className="landing-figure-index">FIG. 01</span>
      </figcaption>
      <svg className="landing-matrix" viewBox="0 0 540 352" role="img" aria-labelledby="matrix-title matrix-description">
        <title id="matrix-title">A schematic weight matrix with one altered value</title>
        <desc id="matrix-description">An ordered matrix of neutral cells. One orange cell marks an illustrative intervention and a fine line traces its path. This is not a model measurement.</desc>
        <path className="landing-trace" d="M54 56H129V122H217V188H305V254H394V320H486" />
        {values.map((value, index) => {
          const col = index % 8;
          const row = Math.floor(index / 8);
          const selected = row === 2 && col === 3;
          return <rect key={index} className={selected ? "landing-cell landing-cell-altered" : "landing-cell"} x={54 + col * 62} y={56 + row * 44} width="36" height="26" rx="2" style={{ opacity: selected ? 1 : .28 + value * .64 }} />;
        })}
        <circle className="landing-trace-point" cx="235" cy="166" r="4" />
        <text className="landing-svg-label" x="54" y="26">BASELINE</text>
        <text className="landing-svg-label" x="397" y="340">PERTURBED</text>
      </svg>
      <div className="landing-figure-foot"><span>WEIGHT SPACE</span><span className="landing-figure-note"><i aria-hidden="true" /> Illustrative, not measured data</span></div>
    </figure>
  );
}

export function Landing() {
  const [copyStatus, setCopyStatus] = useState("");
  const copySetupCommand = async () => {
    try {
      await navigator.clipboard.writeText(sourceSetupCommand);
      setCopyStatus("Source setup commands copied.");
    } catch {
      setCopyStatus("Clipboard access is unavailable. Select the commands and copy them manually.");
    }
  };

  return (
    <div className="landing-page">
      <header className="landing-header">
        <nav className="landing-nav" aria-label="Main navigation">
          <a className="landing-brand" href="/alter-ai/" aria-label="Alter home"><BrandMark className="landing-mark" /><span>Alter</span></a>
          <div className="landing-nav-links">
            <a href={`${repositoryHref}/tree/main/docs`}>Documentation</a>
            <a href="#research">Research</a>
            <a href={repositoryHref} target="_blank" rel="noreferrer">GitHub <span aria-hidden="true">↗</span></a>
            <a className="landing-nav-cta" href={workbenchHref}>Open workbench <span aria-hidden="true">↗</span></a>
          </div>
        </nav>
      </header>

      <main>
        <section className="landing-hero">
          <div className="landing-hero-inner">
            <div className="landing-hero-copy">
              <p className="landing-kicker"><span /> LOCAL-FIRST MODEL INTERPRETABILITY</p>
              <h1>Look inside<br />the <em>weights.</em></h1>
              <p className="landing-intro">Inspect neural network files. Apply a controlled intervention. Measure what changes.</p>
              <p className="landing-boundary">Selected browser model files stay in the browser. Inspection is broad; execution is deliberately bounded.</p>
              <div className="landing-actions">
                <a className="landing-primary" href={workbenchHref}>Open the workbench <span aria-hidden="true">↗</span></a>
                <a className="landing-secondary" href={cliReadmeHref} target="_blank" rel="noreferrer">Explore the CLI <span aria-hidden="true">↗</span></a>
              </div>
            </div>
            <InterventionFigure />
            <div className="landing-hero-index"><span>01 / 03</span><span>INSPECT → INTERVENE → MEASURE</span></div>
          </div>
        </section>

        <section className="landing-method" aria-labelledby="method-heading">
          <div className="landing-section-title">
            <p className="landing-kicker">A WORKFLOW WITH CLEAR BOUNDARIES</p>
            <h2 id="method-heading">From file to finding.</h2>
          </div>
          <div className="landing-steps">
            <article className="landing-step"><span className="landing-step-number">01</span><div><h3>Inspect locally</h3><p>Choose Safetensors files from your device. Browse tensor names, shapes, data types, and bounded statistics in the browser.</p></div><span className="landing-step-rule" /></article>
            <article className="landing-step"><span className="landing-step-number">02</span><div><h3>Set an intervention</h3><p>Define a supported experiment against an explicit input and metric. The interface makes execution limits visible before a run.</p></div><span className="landing-step-rule" /></article>
            <article className="landing-step"><span className="landing-step-number">03</span><div><h3>Read the change</h3><p>Compare baseline and intervention outputs, then export a versioned result without embedding model weights.</p></div><span className="landing-step-rule" /></article>
          </div>
        </section>

        <section className="landing-product" aria-labelledby="product-heading">
          <div className="landing-product-heading">
            <div><p className="landing-kicker">THE ACTUAL WORKBENCH</p><h2 id="product-heading">Inspect the structure.<br />See a measured change.</h2></div>
            <p>Two real browser states: inspection of a local Dense test fixture, and a separate run of Alter’s bundled deterministic fixture. The sample result is not from a pretrained model.</p>
          </div>
          <div className="landing-product-states">
            <figure className="landing-product-figure">
              <picture>
                <source media="(max-width: 650px)" srcSet="/alter-ai/workbench-inspection-mobile.png" />
                <img src="/alter-ai/workbench-inspection-desktop.png" alt="Real browser screenshot of the workbench inspecting a local Alter Dense parity test fixture. The tensor tree lists dense.0.weight, dense.0.bias, dense.1.weight, and dense.1.bias; dense.0.weight is selected with its shape, dtype, and statistics." loading="lazy" />
              </picture>
              <figcaption><span><b>01 / INSPECT</b>Local Dense inspection fixture · selected tensor and statistics</span><span>Test data shown; this fixture is inspection-only.</span></figcaption>
            </figure>
            <figure className="landing-product-figure">
              <picture>
                <source media="(max-width: 650px)" srcSet="/alter-ai/workbench-fixture-mobile.png" />
                <img src="/alter-ai/workbench-fixture-desktop.png" alt="Real browser screenshot of a separate run of Alter’s bundled deterministic Dense fixture, showing its intervention control and baseline versus modified numerical result." loading="lazy" />
              </picture>
              <figcaption><span><b>02 / MEASURE</b>Bundled deterministic Dense fixture · sample result</span><span>Not a pretrained-model result.</span></figcaption>
            </figure>
          </div>
          <a className="landing-product-link" href={workbenchHref}>Open the workbench and try the bundled fixture <span aria-hidden="true">↗</span></a>
        </section>

        <section id="research" className="landing-research" aria-labelledby="research-heading">
          <div className="landing-research-copy">
            <p className="landing-kicker">RESEARCH 001 · GPT-2 · NATIVE CPU</p>
            <h2 id="research-heading">What changes when one attention head is ablated?</h2>
            <p className="landing-research-lede">A bounded educational study measures how layer-0 attention-head ablation changes target-versus-alternative next-token preference across generated prompts.</p>
            <dl className="landing-research-facts">
              <div><dt>Checkpoint</dt><dd>One locally supplied GPT-2-compatible checkpoint</dd></div>
              <div><dt>Prompts</dt><dd>72 indirect-object-style prompts and 24 explicit-name positive-control prompts</dd></div>
              <div><dt>Coverage</dt><dd>12 layer-0 heads · 192 of 192 head/group measurements</dd></div>
              <div><dt>Metric</dt><dd>Target-minus-alternative logit difference; effect is modified minus baseline</dd></div>
            </dl>
            <p className="landing-research-result"><span>Example pooled effect</span><strong>Head 10 · −1.621 logits</strong><small>Mean over 72 task prompts. The control mean was +0.595 logits over 24 prompts.</small></p>
            <p className="landing-research-limit">This is an exploratory conditional measurement, not a complete IOI-circuit reproduction or evidence of a unique mechanism. The 192 comparisons have no multiple-comparison correction; results vary by template and name group.</p>
            <div className="landing-research-links"><a href={`${researchBase}/methodology.md`}>Methodology</a><a href={`${researchBase}/limitations.md`}>Limitations</a><a href={`${researchBase}/reproduction.md`}>Reproduction</a></div>
          </div>
          <figure className="landing-research-figure">
            <img src={researchFigure} alt="Measured GPT-2 layer-zero attention-head ablation figure showing per-template signed effects, baseline preference, and comparison with the explicit-name control." loading="lazy" />
            <figcaption>Measured data from the committed scan report. The explicit-name condition is a positive control, not a matched neutral-context control. <a href={`${researchBase}/results/name-preference-gpt2-layer0-summary.md`}>Full results</a></figcaption>
          </figure>
        </section>

        <section className="landing-scope" aria-label="Support boundaries">
          <div className="landing-scope-intro"><p className="landing-kicker">HONEST BY DESIGN</p><h2>Inspection and execution are different capabilities.</h2></div>
          <div className="landing-scope-item"><span className="landing-scope-mark" aria-hidden="true">I</span><div><h3>Inspect</h3><p>Read Safetensors structure and sampled tensor statistics locally. A readable file is not necessarily runnable.</p></div></div>
          <div className="landing-scope-item"><span className="landing-scope-mark" aria-hidden="true">E</span><div><h3>Execute</h3><p>Browser experiments support a small Dense v1 graph or the deterministic fixture. Transformer execution in the browser is unsupported.</p></div></div>
        </section>

        <section className="landing-local">
          <div><p className="landing-kicker">OPEN SOURCE · LOCAL TOOLING</p><h2>Bring your own model.<br />Keep control of it.</h2><p>The static host serves this interface only. Browser inspection reads selected files locally, and the native CLI runs against files on your computer. Optional MCP sends experiment requests and results to the configured service; its local bridge reads the model files.</p></div>
          <div className="landing-local-panel"><div className="landing-local-panel-head"><span>GET THE SOURCE</span><span>01 — 02</span></div><div className="landing-command"><code><span>git clone</span> https://github.com/Aule-Labs/alter.git<br /><span>cd</span> alter <span>&amp;&amp; npm ci</span></code><button className="landing-copy-button" type="button" onClick={() => void copySetupCommand()}>{copyStatus === "Source setup commands copied." ? "Copied" : "Copy"}</button></div><span className="landing-copy-status" role="status" aria-live="polite">{copyStatus}</span><a href={cliReadmeHref} target="_blank" rel="noreferrer">Read CLI setup <span aria-hidden="true">↗</span></a></div>
        </section>
      </main>

      <footer className="landing-footer"><a className="landing-brand" href="/alter-ai/"><BrandMark className="landing-mark" /><span>Alter</span></a><span className="landing-footer-credit">An open source project by Aule Labs</span><div><a href={`${repositoryHref}/blob/main/docs/LIMITATIONS.md`}>Support limits</a><a href={repositoryHref} target="_blank" rel="noreferrer">Source ↗</a></div></footer>
    </div>
  );
}
