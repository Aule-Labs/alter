# Privacy and data flow

## Browser workbench

Model files selected in the browser are read locally by the page and its worker.
The static website host serves application files; it does not receive selected
model files or run inference. Browser results can be exported as JSON by the
user. The optional fixture is deterministic and clearly labeled.

## Native CLI

The CLI and Python engine read the local model directory. They do not download
weights or enable model-supplied code. Native artifacts omit the local model
path and weight data. Store exported experiment files where their measurements
and prompts are appropriate to keep.

## MCP

The MCP service and local bridge form a separate, opt-in remote boundary. The
service receives model metadata, bounded request inputs, and results; the
bridge reads local files and invokes the native engine. Do not configure the
remote service unless that data flow is acceptable. See [MCP architecture](architecture/mcp.md)
and [setup](mcp/setup.md).

Never commit credentials, pretrained weights, private artifacts, or personal
records. See [MCP limitations](architecture/mcp.md) and
[artifact formats](artifacts.md).
