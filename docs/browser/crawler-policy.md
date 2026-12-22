# Public crawler policy

The static site serves public Alter pages and assets at `rangan.xyz/alter-ai/`.
The policy for the next static-site revision explicitly allows GPTBot,
OAI-SearchBot, and ChatGPT-User, then allows all other user agents. There are
no disallow rules. The currently deployed root file uses the equivalent
wildcard allow rule; the named-agent version is in the pending static-site
feature branch and is not deployed yet.

This is a crawl preference for public content. It does not grant access to
protected resources, bypass an edge challenge, guarantee indexing, or change
how search products rank a page. The site does not receive selected local model
files through the browser workbench.

The policy lives in `TaxCollector23/ranganbalaji/robots.txt` and is copied to
the deployed root by `scripts/build-static.mjs`. Verify the deployed response
for each named agent after the site PR is merged:

```sh
for agent in GPTBot OAI-SearchBot ChatGPT-User; do
  curl -sS -A "$agent" -o /dev/null -w "$agent %{http_code}\n" \
    https://www.rangan.xyz/robots.txt
done
```

The expected response is HTTP 200 for all three requests, with the public
allow rules above in the body. This checks direct reachability and the
published policy; it does not claim that an AI service has indexed or cached
the site.
