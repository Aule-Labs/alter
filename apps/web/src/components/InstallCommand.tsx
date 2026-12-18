import { useState } from "react";

const sourceCommand = "git clone https://github.com/Aule-Labs/alter.git";

export function InstallCommand() {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(sourceCommand);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div className="install-command">
      <code>{sourceCommand}</code>
      <button className="copy-button" type="button" onClick={copy} aria-label="Copy repository clone command">
        {copied ? "Copied" : "Copy"}
      </button>
      <span className="install-status">GitHub source</span>
    </div>
  );
}
