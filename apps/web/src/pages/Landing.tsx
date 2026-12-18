import { useState } from "react";
import { WeightMatrixIllustration } from "../components/WeightMatrixIllustration.js";

const workbenchHref = "/alter-ai/workbench";
const githubHref = "https://github.com/Aule-Labs/alter";
const cliReadmeHref = `${githubHref}/blob/main/packages/cli/README.md`;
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
            <a className="nav-github" href={githubHref} target="_blank" rel="noreferrer" aria-label="Open Alter on GitHub">
              <svg className="github-mark" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.5a9.5 9.5 0 0 0-3 18.51c.48.09.66-.2.66-.46v-1.63c-2.7.59-3.27-1.15-3.27-1.15-.44-1.12-1.08-1.42-1.08-1.42-.88-.6.07-.59.07-.59.97.07 1.49 1 1.49 1 .86 1.48 2.25 1.05 2.8.8.09-.62.34-1.05.62-1.29-2.15-.24-4.42-1.08-4.42-4.8 0-1.06.38-1.92 1-2.6-.1-.24-.43-1.23.1-2.57 0 0 .82-.26 2.67 1a9.25 9.25 0 0 1 4.86 0c1.85-1.26 2.67-1 2.67-1 .53 1.34.2 2.33.1 2.57.62.68 1 1.54 1 2.6 0 3.73-2.27 4.55-4.43 4.79.35.3.66.88.66 1.78v2.51c0 .26.18.56.67.46A9.5 9.5 0 0 0 12 2.5Z" /></svg>
              <span className="github-label">GitHub</span>
            </a>
            <a className="nav-workbench" href={workbenchHref}>Workbench</a>
          </div>
        </nav>
      </header>

      <main>
        <section className="landing-hero">
          <div className="hero-content">
            <div className="hero-copy">
              <h1>Inspect model files.<br /><span>Run controlled tests.</span></h1>
              <p className="hero-description">
                Alter maps local AI model files and shows their layers and values. Start a test only when you want one.
              </p>
              <div className="hero-actions">
                <a className="button button-primary" href={workbenchHref}>Open inspector</a>
                <a className="button button-secondary" href={cliReadmeHref} target="_blank" rel="noreferrer">Install the CLI</a>
              </div>
              <div className="hero-command">
                <p className="command-label">Planned CLI install</p>
                <NpmInstallCommand />
                <a className="source-setup-link" href={cliReadmeHref} target="_blank" rel="noreferrer">Install from GitHub</a>
              </div>
            </div>

            <WeightMatrixIllustration />
          </div>
        </section>

        <section className="landing-capabilities" aria-labelledby="capabilities-title">
          <div className="section-heading">
            <p className="field-label">WHAT ALTER DOES</p>
            <h2 id="capabilities-title">Understand the file before you run the model.</h2>
          </div>
          <div className="capabilities-grid">
            <article className="capability-item">
              <h3>Pick a model file</h3>
              <p>Choose a file from your computer. It stays on your computer.</p>
            </article>
            <article className="capability-item">
              <h3>See how it is built</h3>
              <p>Browse its layers, shapes, and numbers without starting the model.</p>
            </article>
            <article className="capability-item">
              <h3>Try it when ready</h3>
              <p>Browser testing stays off until you turn it on yourself.</p>
            </article>
          </div>
        </section>

        <section className="install-strip" aria-labelledby="install-title">
          <div className="install-copy">
            <p className="field-label">RUN IT LOCALLY</p>
            <h2 id="install-title">Install the CLI.</h2>
            <p>Clone the public repository, install the workspace, and run Alter from your own machine.</p>
          </div>
          <div className="install-panel">
            <code>git clone https://github.com/Aule-Labs/alter.git<br />cd alter &amp;&amp; npm ci</code>
            <a className="button button-primary" href={cliReadmeHref} target="_blank" rel="noreferrer">CLI setup</a>
          </div>
        </section>
      </main>

    </div>
  );
}
