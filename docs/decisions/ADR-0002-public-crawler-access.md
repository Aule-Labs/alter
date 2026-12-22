# ADR-0002: Allow crawlers to access public site content

- Status: Accepted
- Date: 2026-12-22

## Context

The public portfolio and Alter product pages need to be directly readable by
search and AI crawlers. Indexing, agent retrieval, and direct browser access are
separate outcomes. The site is static; local model files and inference are not
served by it.

## Decision

Allow GPTBot, OAI-SearchBot, ChatGPT-User, and all other user agents to request
public site content. Publish `https://www.rangan.xyz/sitemap.xml` from the root
`robots.txt`. Keep the rule public and explicit; do not treat it as an
authentication, firewall, or indexing control.

## Consequences

- Crawlers can request public landing pages, the Alter guide, and static assets.
- The policy does not expose private resources or transfer selected local model
  files to the site.
- Access can be verified with direct HTTP requests, while indexing and ranking
  remain outside the policy's guarantee.
- Keep crawler policy changes in the static-site repository and verify preview
  and production routes after a site release.

## Evidence

The 2026-12-22 direct check followed the apex redirect to `www.rangan.xyz` and
returned HTTP 200 for GPTBot, OAI-SearchBot, and ChatGPT-User requests to
`/robots.txt`. The sitemap and `/alter-ai/llms.txt` also returned HTTP 200.
See [the crawler policy record](../browser/crawler-policy.md).
