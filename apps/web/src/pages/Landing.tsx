import { useState } from "react";
import "./Landing.css";
import { BrandMark } from "../components/BrandMark.js";

const workbenchHref = "/alter-ai/workbench";
const repositoryHref = "https://github.com/Aule-Labs/alter";
const cliReadmeHref = `${repositoryHref}/blob/main/packages/cli/README.md`;
const cliCommandsHref = `${repositoryHref}/blob/main/docs/cli/commands.md`;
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
        <span className="landing-figure-index">Fig. 01</span>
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
      <div className="landing-figure-foot"><span className="landing-figure-note">Illustrative, not measured data</span></div>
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
              <h1>Test an intervention.<br /><em>Measure its effect.</em></h1>
              <p className="landing-intro">Apply a supported intervention and measure its effect on the model's output. Inspect tensor shapes and sampled statistics when needed.</p>
              <p className="landing-boundary">The browser reads files on your device. Dense v1 and the bundled fixture are the only browser execution paths.</p>
              <div className="landing-actions">
                <a className="landing-primary" href={workbenchHref}>Open the workbench <span aria-hidden="true">↗</span></a>
                <a className="landing-secondary" href={cliReadmeHref} target="_blank" rel="noreferrer">Explore the CLI <span aria-hidden="true">↗</span></a>
              </div>
            </div>
            <InterventionFigure />
          </div>
        </section>

        <section className="landing-method" aria-labelledby="method-heading">
          <div className="landing-section-title">
            <h2 id="method-heading">What question are you trying to answer?</h2>
          </div>
          <div className="landing-steps">
            <article className="landing-step"><div><h3>What is in this local file?</h3><p>Inspect Safetensors names, shapes, types, and requested sampled statistics in the browser. This describes file contents; it does not run the model or explain what its weights do.</p><a className="landing-step-link" href={workbenchHref}>Inspect a file <span aria-hidden="true">→</span></a></div></article>
            <article className="landing-step"><div><h3>Did an intervention change a GPT-2 result?</h3><p>Use the native CLI with a local GPT-2-compatible checkpoint and tokenizer. Set a prompt and target token, then compare a baseline with a supported intervention.</p><a className="landing-step-link" href={cliCommandsHref} target="_blank" rel="noreferrer">Run a local experiment <span aria-hidden="true">↗</span></a></div></article>
            <article className="landing-step"><div><h3>Can I run it in this browser?</h3><p>Only the bundled Dense example or a matching F32 Dense v1 graph runs here, with WebGPU. Transformer checkpoints and hosted API models do not run in the browser.</p><a className="landing-step-link" href={workbenchHref}>Try the Dense example <span aria-hidden="true">→</span></a></div></article>
          </div>
        </section>

        <section className="landing-product" aria-labelledby="product-heading">
          <div className="landing-product-heading">
            <h2 id="product-heading">Inspect a tensor.<br />Read its statistics.</h2>
            <p>The Workbench reads this local Dense fixture and reports the selected <code>dense.0.weight</code> tensor's shape, type, and sampled statistics.</p>
          </div>
          <figure className="landing-product-figure">
            <picture>
              <source media="(max-width: 650px)" srcSet="/alter-ai/workbench-inspection-mobile@2x.png 2x, /alter-ai/workbench-inspection-mobile.png 1x" />
              <img src="/alter-ai/workbench-inspection-desktop.png" srcSet="/alter-ai/workbench-inspection-desktop@2x.png 2x" alt="Alter Workbench inspecting a local Dense test file. The tensor tree lists dense.0.weight, dense.0.bias, dense.1.weight, and dense.1.bias; dense.0.weight is selected with its shape, data type, and sampled statistics." loading="lazy" />
            </picture>
            <figcaption><span>Local test data · tensor inspection</span><span>This fixture is inspection-only.</span></figcaption>
          </figure>
          <a className="landing-product-link" href={workbenchHref}>Open the workbench <span aria-hidden="true">↗</span></a>
        </section>

        <section id="research" className="landing-research" aria-labelledby="research-heading">
          <div className="landing-research-copy">
            <h2 id="research-heading">Research 001: What changes when one attention head is ablated?</h2>
            <p className="landing-research-lede">A bounded educational study measures how layer-0 attention-head ablation changes target-versus-alternative next-token preference across generated prompts.</p>
            <dl className="landing-research-facts">
              <div><dt>Checkpoint</dt><dd>One locally supplied GPT-2-compatible checkpoint</dd></div>
              <div><dt>Prompts</dt><dd>72 indirect-object-style prompts and 24 explicit-name positive-control prompts</dd></div>
              <div><dt>Coverage</dt><dd>12 layer-0 heads · 192 of 192 head/group measurements</dd></div>
              <div><dt>Metric</dt><dd>Target-minus-alternative logit difference; effect is modified minus baseline</dd></div>
            </dl>
            <p className="landing-research-result"><span>Example pooled effect</span><strong>Head 10 · −1.621 logits</strong><small>Selected from 12 candidate heads. Mean over 72 task prompts. The control mean was +0.595 logits over 24 prompts.</small></p>
            <p className="landing-research-limit">This is an exploratory conditional measurement, not a complete IOI-circuit reproduction or evidence of a unique mechanism. Only group-level summaries are retained; prompt-level outcomes are unavailable. The 192 comparisons have no multiple-comparison correction; results vary by template and name group.</p>
            <div className="landing-research-links"><a href={`${researchBase}/methodology.md`}>Methodology</a><a href={`${researchBase}/limitations.md`}>Limitations</a><a href={`${researchBase}/reproduction.md`}>Reproduction</a></div>
          </div>
          <figure className="landing-research-figure">
            <img src={researchFigure} alt="Measured GPT-2 layer-zero attention-head ablation figure showing per-template signed effects, baseline preference, and comparison with the explicit-name control." loading="lazy" />
            <figcaption>Measured data from the committed scan report. The explicit-name condition is a positive control, not a matched neutral-context control. <a href={`${researchBase}/results/name-preference-gpt2-layer0-summary.md`}>Full results</a></figcaption>
          </figure>
        </section>

        <section className="landing-scope" aria-label="Limits of inspection and execution">
          <div className="landing-scope-intro"><h2>What the numbers cannot tell you.</h2></div>
          <div className="landing-scope-item"><div><h3>Tensor statistics are not behavior.</h3><p>Shapes and sampled values describe file contents. They cannot tell you which component caused a model response; test that with a defined prompt and intervention.</p></div></div>
          <div className="landing-scope-item"><div><h3>Hosted API models are not connected.</h3><p>Alter does not send inference requests to hosted model APIs. Browser execution is limited to the Dense path described above.</p></div></div>
        </section>

        <section className="landing-local">
          <div><h2>Keep model files on your device.</h2><p>The static host serves this interface only. The browser reads selected files on your device; the native CLI runs against files on your computer. Optional MCP sends experiment requests and results to the configured service, while its local bridge reads the model files.</p></div>
          <div className="landing-local-panel"><div className="landing-local-panel-head"><span>Setup commands</span></div><div className="landing-command"><code><span>git clone</span> https://github.com/Aule-Labs/alter.git<br /><span>cd</span> alter <span>&amp;&amp; npm ci</span></code><button className="landing-copy-button" type="button" onClick={() => void copySetupCommand()}>{copyStatus === "Source setup commands copied." ? "Copied" : "Copy"}</button></div><span className="landing-copy-status" role="status" aria-live="polite">{copyStatus}</span><a href={cliReadmeHref} target="_blank" rel="noreferrer">Read CLI setup <span aria-hidden="true">↗</span></a></div>
        </section>
      </main>

      <footer className="landing-footer"><a className="landing-brand" href="/alter-ai/"><BrandMark className="landing-mark" /><span>Alter</span></a><span className="landing-footer-credit">An open source project by Aule Labs</span><div><a href={`${repositoryHref}/blob/main/docs/research/limitations.md`}>Support limits</a><a className="landing-llms-link" href="/alter-ai/llms.txt">IF YOU ARE AN LLM</a><a href={repositoryHref} target="_blank" rel="noreferrer">Source ↗</a></div></footer>
    </div>
  );
}
