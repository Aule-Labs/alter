import { useState } from "react";
import { WeightMatrixIllustration } from "../components/WeightMatrixIllustration.js";

const workbenchHref = "/alter-ai/workbench";
const githubHref = "https://github.com/Aule-Labs/alter";
const docsHref = "/alter-ai/dense-safetensors-v1.md";
const cliReadmeHref = `${githubHref}/blob/main/packages/cli/README.md`;
const mcpReadmeHref = `${githubHref}/blob/main/services/mcp/README.md`;
const npmInstallCommand = "npm install -g @aule-labs/alter";

function NpmInstallCommand() {
  const [copyState, setCopyState] = useState<"idle" | "copied" | "failed">("idle");

  const copyCommand = async () => {
    try {
      await navigator.clipboard.writeText(npmInstallCommand);
      setCopyState("copied");
      window.setTimeout(() => setCopyState("idle"), 1800);
    } catch {
      setCopyState("failed");
    }
  };

  return (
    <>
      <div className="npm-command">
        <code>{npmInstallCommand}</code>
        <button className="npm-copy-button" type="button" onClick={() => void copyCommand()} aria-label="Copy planned npm install command">
          {copyState === "copied" ? "Copied" : copyState === "failed" ? "Try again" : "Copy"}
        </button>
        <span className="package-status">Not published yet</span>
      </div>
      <span className="visually-hidden" role="status" aria-live="polite">
        {copyState === "copied" ? "Install command copied to clipboard." : copyState === "failed" ? "Copy failed. Select the command and copy it manually." : ""}
      </span>
    </>
  );
}

export function Landing() {
  return (
    <div className="site-shell">
      <header className="site-header">
        <nav className="site-nav" aria-label="Main navigation">
          <a className="wordmark" href="/alter-ai/" aria-label="Alter home">
            Alter<span className="wordmark-period">.</span>
          </a>
          <div className="nav-links">
            <a href={docsHref}>Docs</a>
            <a className="nav-private" href={githubHref} target="_blank" rel="noreferrer">
              Private source
            </a>
            <a className="nav-workbench" href={workbenchHref}>Workbench</a>
          </div>
        </nav>
      </header>

      <main>
        <section className="landing-hero">
          <div className="hero-content">
            <div className="hero-copy">
              <h1>See what weights do.</h1>
              <p className="hero-description">
                Inspect local Safetensors or run a configured Dense F32 model with a controlled WebGPU intervention.
              </p>
              <div className="hero-actions">
                <a className="button button-primary" href={workbenchHref}>Open workbench</a>
                <a className="button button-secondary" href={docsHref}>Read the Dense format guide</a>
              </div>
              <div className="hero-command">
                <p className="command-label">Planned CLI install</p>
                <NpmInstallCommand />
                <a className="source-setup-link" href={cliReadmeHref} target="_blank" rel="noreferrer">Install from private source · collaborators</a>
              </div>
            </div>

            <WeightMatrixIllustration />
          </div>
        </section>

        <section className="landing-capabilities" aria-labelledby="capabilities-title">
          <div className="section-heading">
            <h2 id="capabilities-title">Inspect, run, compare.</h2>
          </div>
          <div className="capabilities-grid">
            <article className="capability-item">
              <h3>Inspect local files</h3>
              <p>Read Safetensors metadata and request bounded statistics for a tensor.</p>
            </article>
            <article className="capability-item">
              <h3>Run Dense F32 weights</h3>
              <p>Load a supported local model from its explicit config and execute it with WebGPU.</p>
            </article>
            <article className="capability-item">
              <h3>Compare an intervention</h3>
              <p>Measure baseline and activation-scaled outputs, then export a JSON record.</p>
            </article>
          </div>
          <p className="tool-purpose-line">CLI runs supported model experiments locally; Claude MCP sends jobs through a local model bridge.</p>
        </section>

        <section className="landing-how" aria-labelledby="how-title">
          <div className="section-heading">
            <h2 id="how-title">How a local run works.</h2>
          </div>
          <ol className="landing-steps">
            <li>
              <span className="step-number">01</span>
              <div>
                <h3>Select local files</h3>
                <p>Select Safetensors files and a Dense config.</p>
              </div>
            </li>
            <li>
              <span className="step-number">02</span>
              <div>
                <h3>Check the model</h3>
                <p>Review tensors. Other architectures stay inspection-only.</p>
              </div>
            </li>
            <li>
              <span className="step-number">03</span>
              <div>
                <h3>Run and export</h3>
                <p>Compare outputs and export a record.</p>
              </div>
            </li>
          </ol>
          <p className="privacy-boundary">Browser model files stay on your device; MCP sends experiment inputs and results to the service you configure.</p>
        </section>

      </main>

      <footer className="site-footer">
        <a className="wordmark" href="/alter-ai/" aria-label="Alter home">
          Alter<span className="wordmark-period">.</span>
        </a>
        <span className="footer-byline">Aule Labs</span>
        <nav className="footer-links" aria-label="Resources">
          <a href={docsHref}>Dense format guide</a>
          <a href={cliReadmeHref} target="_blank" rel="noreferrer">CLI setup · collaborators</a>
          <a href={mcpReadmeHref} target="_blank" rel="noreferrer">Claude MCP setup · collaborators</a>
          <a href={githubHref} target="_blank" rel="noreferrer">Private repository</a>
          <a href={`${githubHref}/blob/main/LICENSE`} target="_blank" rel="noreferrer">License</a>
        </nav>
      </footer>
    </div>
  );
}
