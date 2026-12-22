# Public crawler policy

## Decision

The public site allows GPTBot, OAI-SearchBot, ChatGPT-User, and all other
user-agent groups to request public pages and assets. This is a deliberate
discovery choice for the public portfolio and Alter pages. The policy has no
`Disallow` rules and publishes the sitemap at
`https://www.rangan.xyz/sitemap.xml`.

This is a crawl preference for public content. It does not bypass authentication,
an edge challenge, or network policy, and it does not guarantee indexing,
ranking, caching, or retrieval. The public site has no model checkpoints or
private files. Selecting local model files in Alter does not send them to the
static site.

## Deployed response

The policy is served from the site root at `https://www.rangan.xyz/robots.txt`.
The apex domain redirects to the `www` host. The current response explicitly
allows GPTBot, OAI-SearchBot, ChatGPT-User, and `*` with `Allow: /`.

The static site policy lives in `TaxCollector23/ranganbalaji/robots.txt` and is
copied to the deployment root by `scripts/build-static.mjs`. Alter's
`llms.txt` remains under `/alter-ai/llms.txt`; it is a public product guide and
does not change crawler permissions.

## Verification

On 2026-12-22, direct requests followed the apex redirect and returned HTTP 200
for all named agents. The sitemap and Alter guide also returned HTTP 200:

```sh
for agent in GPTBot OAI-SearchBot ChatGPT-User; do
  curl -sSL -A "$agent" -o /dev/null -w "$agent %{http_code} %{url_effective}\n" \
    https://rangan.xyz/robots.txt
done
curl -sSL -o /dev/null -w 'sitemap %{http_code}\n' https://rangan.xyz/sitemap.xml
curl -sSL -o /dev/null -w 'llms %{http_code}\n' https://rangan.xyz/alter-ai/llms.txt
```

These checks establish direct reachability and the published crawl preference;
they do not establish that a crawler indexed or cached the content.

## Post-release verification — 2026-12-22

Alter site PR #8 merged as
`17780faa38af0c96eebddfe63f174775ed1fbcc5`. After that production deployment,
direct requests to `/robots.txt`, `/sitemap.xml`, `/alter-ai/`,
`/alter-ai/workbench/`, `/alter-ai/llms.txt`, and
`/alter-ai/dense-safetensors-v1.md` all returned HTTP 200. The robots response
was HTTP 200 for GPTBot, OAI-SearchBot, ChatGPT-User, and Googlebot; the sitemap
contains the Alter landing route. The guide states that Head 10 was selected
from 12 candidate heads.

Vercel preview checks reported success, but both preview URLs displayed the
Vercel deployment-protection login page to direct requests. Those preview HTTP
200 responses were not counted as site checks. Local checks against the built
static root and post-deploy production checks passed instead.
