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
              <p className="landing-intro">Inspect local model files or compare a supported GPT-2 checkpoint on CPU in the browser. Use the native CLI for GPT-2 optimization and export.</p>
              <div className="landing-actions">
                <a className="landing-primary" href={workbenchHref}>Open the workbench <span aria-hidden="true">↗</span></a>
                <a className="landing-secondary" href={cliReadmeHref} target="_blank" rel="noreferrer">Explore the CLI <span aria-hidden="true">↗</span></a>
              </div>
            </div>
          </div>
        </section>

        <section className="landing-method" aria-labelledby="method-heading">
          <div className="landing-section-title">
            <h2 id="method-heading">What question are you trying to answer?</h2>
          </div>
          <div className="landing-steps">
            <article className="landing-step"><div><h3>What is in this local file?</h3><p>Inspect Safetensors names, shapes, types, and requested sampled statistics in the browser. This describes file contents; it does not run the model or explain what its weights do.</p><a className="landing-step-link" href={workbenchHref}>Inspect a file <span aria-hidden="true">→</span></a></div></article>
            <article className="landing-step"><div><h3>What runs in the native CLI?</h3><p>GPT-2 is the tested native path. Set a prompt and target token to compare a baseline with a supported intervention.</p><a className="landing-step-link" href={cliCommandsHref} target="_blank" rel="noreferrer">Run a local experiment <span aria-hidden="true">↗</span></a></div></article>
            <article className="landing-step"><div><h3>Can I run it in this browser?</h3><p>Run a supported GPT-2 checkpoint on CPU for a one-prompt comparison. GPT-2 optimization and checkpoint export use the native CLI; other Transformer families are inspection-only. Dense v1 also runs with WebGPU.</p><a className="landing-step-link" href={workbenchHref}>Open Workbench <span aria-hidden="true">→</span></a></div></article>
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
              <img src="/alter-ai/workbench-inspection-desktop.png" srcSet="/alter-ai/workbench-inspection-desktop@2x.png 2x" alt="Alter Workbench tensor details for dense.0.weight from the deterministic Dense fixture. The F32 tensor has shape [4, 3], with a histogram and summary statistics calculated from all 12 values." loading="lazy" />
            </picture>
            <figcaption>Bundled Dense fixture · tensor statistics</figcaption>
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
            <p className="landing-research-result"><span>Example pooled effect</span><strong>Head 10 · −1.621 logits</strong><span className="landing-research-context">Selected from 12 heads; mean across 72 task prompts. The positive-control mean was +0.595 logits across 24 prompts.</span></p>
            <p className="landing-research-limit">This is an exploratory result from one checkpoint, not a full IOI-circuit reproduction or proof of a unique mechanism. Only group summaries are retained, and the 192 comparisons were not corrected for multiple testing. Effects vary by template and name group.</p>
            <div className="landing-research-links"><a href={`${researchBase}/methodology.md`}>Methodology</a><a href={`${researchBase}/limitations.md`}>Limitations</a><a href={`${researchBase}/reproduction.md`}>Reproduction</a></div>
          </div>
          <figure className="landing-research-figure">
            <img src={researchFigure} alt="Measured GPT-2 layer-zero attention-head ablation figure showing per-template signed effects, baseline preference, and comparison with the explicit-name control." loading="lazy" />
            <figcaption>Measured data from the committed scan report. The explicit-name condition is a positive control, not a matched neutral-context control. <a href={`${researchBase}/results/name-preference-gpt2-layer0-summary.md`}>Full results</a></figcaption>
          </figure>
        </section>

        <section className="landing-local">
          <div><h2>Keep model files on your device.</h2><p>The static host serves this interface only. The browser reads selected files on your device; the native CLI runs against files on your computer. Optional MCP sends experiment requests and results to the configured service, while its local bridge reads the model files.</p></div>
          <div className="landing-local-panel"><div className="landing-local-panel-head"><span>Setup commands</span></div><div className="landing-command"><code><span>git clone</span> https://github.com/Aule-Labs/alter.git<br /><span>cd</span> alter <span>&amp;&amp; npm ci</span></code><button className="landing-copy-button" type="button" onClick={() => void copySetupCommand()}>{copyStatus === "Source setup commands copied." ? "Copied" : "Copy"}</button></div><span className="landing-copy-status" role="status" aria-live="polite">{copyStatus}</span><a href={cliReadmeHref} target="_blank" rel="noreferrer">Read CLI setup <span aria-hidden="true">↗</span></a></div>
        </section>
      </main>

      <footer className="landing-footer"><a className="landing-brand" href="/alter-ai/"><BrandMark className="landing-mark" /><span>Alter</span></a><span className="landing-footer-credit">An open source project by Aule Labs</span><div><a href={`${repositoryHref}/blob/main/docs/research/limitations.md`}>Research limits</a><a href={repositoryHref} target="_blank" rel="noreferrer">Source ↗</a></div></footer>
    </div>
  );
}
