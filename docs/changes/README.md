# Change files

A pull request that changes behavior or qualification status adds one file here,
`docs/changes/<short-slug>.md`, instead of editing
[the status runbook](../runbooks/current-status.md) or release notes directly.

## Format

Two level-1 headings, in this order:

````markdown
# Status: <title> — <date> (branch `<branch>`)

What changed, tests run, explicit distinction between CPU/synthetic tests and
live GPU qualification, and any remaining follow-up.

# Release note: <section>

- **What the user sees.** Concise bullet for the release notes (or `none` with
  nothing under it for internal-only changes).
````

- Relative links start with `../` so they resolve identically from `docs/changes/`,
  `docs/runbooks/`, and `docs/operations/`.
- One file per pull request.
