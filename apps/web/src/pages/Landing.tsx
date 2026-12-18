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
            <a href={docsHref}>Format guide</a>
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
              <h1>Map the model.<br /><span>Before you run it.</span></h1>
              <p className="hero-description">
                Read the structure of local weights first. Run only when you choose.
              </p>
              <div className="hero-actions">
                <a className="button button-primary" href={workbenchHref}>Open inspector</a>
                <a className="button button-secondary" href={docsHref}>View the format</a>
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
            <p className="field-label">THE INSPECTOR</p>
            <h2 id="capabilities-title">A calmer way to look at weights.</h2>
          </div>
          <div className="capabilities-grid">
            <article className="capability-item">
              <h3>Read the file</h3>
              <p>Headers, shapes, dtypes, and byte ranges appear immediately.</p>
            </article>
            <article className="capability-item">
              <h3>Trace the structure</h3>
              <p>Browse blocks and sample a tensor without loading a graph.</p>
            </article>
            <article className="capability-item">
              <h3>Choose to run</h3>
              <p>WebGPU stays asleep until you turn it on.</p>
            </article>
          </div>
        </section>
      </main>

      <footer className="site-footer">
        <a className="wordmark" href="/alter-ai/" aria-label="Alter home">
          Alter<span className="wordmark-period">.</span>
        </a>
        <span className="footer-byline">Aule Labs</span>
        <nav className="footer-links" aria-label="Resources">
          <a href={docsHref}>Format guide</a>
          <a href={cliReadmeHref} target="_blank" rel="noreferrer">CLI</a>
          <a href={mcpReadmeHref} target="_blank" rel="noreferrer">MCP</a>
          <a href={githubHref} target="_blank" rel="noreferrer">Source</a>
          <a href={`${githubHref}/blob/main/LICENSE`} target="_blank" rel="noreferrer">License</a>
        </nav>
      </footer>
    </div>
  );
}
