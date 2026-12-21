# Frontend design system

The browser app uses a shared visual foundation in `apps/web/src/styles.css`. Landing and workbench styles are scoped to their page stylesheets and should use these shared tokens for color, type, spacing, radii, and focus treatment.

## Visual direction

Alter uses warm paper surfaces, near-black ink, quiet rules, and signal orange for a selected intervention or primary action. The brand mark is a small matrix with one interrupted cell. The matrix is illustrative when it appears as a brand or landing-page drawing; any displayed measurement must come from application data and carry its actual support boundary.

The interface uses system font stacks. It does not fetch fonts from a third-party host. The base stylesheet includes a visible keyboard focus ring, tabular numerals, and reduced-motion handling.

## Shared tokens

Use semantic tokens instead of adding another local palette:

- Surfaces: `--canvas`, `--surface`, `--surface-muted`, `--surface-hover`, `--surface-active`, `--surface-elevated`.
- Text: `--text-primary`, `--text-secondary`, `--text-muted`, `--text-disabled`, `--text-inverse`.
- Rules: `--border-subtle`, `--border-default`, `--border-strong`.
- Actions and intervention: `--accent`, `--accent-hover`, `--accent-active`, `--accent-subtle`, `--accent-text`.
- Meaning: `--success`, `--warning`, `--danger`, `--info`, and the `--chart-*` roles.
- Type: `--font-sans`, `--font-display`, `--font-mono`.
- Geometry: `--radius-sm` through `--radius-xl` and `--space-1` through `--space-8`.

The orange accent is reserved for meaningful selection, intervention, and primary action states. Semantic status must include a label or another non-color cue.

## Brand mark

`apps/web/src/components/BrandMark.tsx` renders the accessible decorative mark for navigation and page chrome. The standalone `apps/web/public/alter-mark.svg` is the favicon asset referenced by `apps/web/index.html`. Keep the wordmark in sentence case and preserve Aule Labs attribution where the page provides it.

## Support and privacy boundaries

Visual changes do not change the engine. Browser Safetensors inspection is separate from browser execution. Browser experiments remain limited to the deterministic fixture and supported Dense v1 configuration. Selected model files stay in the browser and are not sent to the static website host. Keep capability and measurement labels tied to those implemented paths.
