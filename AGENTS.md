# AGENTS.md

Instructions for anyone — human or agent — working in this repository.
This file lives on this fork's `flash` branch only; do not include it
in pull requests to upstream.

## Keep the docs in sync with the code

Documentation is part of the change, not a follow-up. Whenever a commit
changes anything a user can observe, the same commit updates every
document that describes it:

- `README.md` — the front door: supported architectures and features,
  dependencies, the quick start, tutorials, and the roadmap.
- `docs/*.md` — the topic guides and design notes.
- The `README.md` files beside the code they describe
  (`configs/`, `tools/`, `tests/`, `docker/`, the tutorials), and
  the configuration files under `configs/` when an option changes.

That applies to any CLI, API, configuration, or behaviour change: a
new or renamed option, environment variable, config preset, statistic,
PTX/SASS instruction form, runtime or driver entry point, supported
architecture, or supported/unsupported feature. If the code and a
document disagree, the change is not finished — fix the document in
the same commit, or fix the code if the document is right.

When in doubt, search the docs for the thing you changed
(`grep -rn '<name>' README.md docs/ configs/ tools/ tutorials/`) and
update every hit that is now wrong, including tables, examples, and
sample output.

## Verify every documented command by running it

Never document a command, example, or block of sample output you have
not actually run against the code in the same change. Paste real
output, trimmed only where trimming does not mislead. If a documented
command stops working, that is a bug in the change that broke it —
fix the code or the docs before pushing, never leave a broken example
for the next reader to discover.

## Write beautiful, human-readable docs

- Write for a competent reader who is new to this codebase: explain
  what a thing is for before how it works, and prefer a concrete
  example over an abstract description.
- Short paragraphs, descriptive headings, tables where a table is
  clearer than prose, and code blocks that can be copied and run.
- State limits honestly: say which architectures and forms a feature
  covers, and name what is unsupported rather than leaving the reader
  to find out from a crash or a silently wrong result.
- No internal process notes, diaries, session logs, or
  work-in-progress narration in `README.md` or `docs/`. Documents
  describe the software as it is, not how it got that way.
- No references to private hardware, hostnames, IP addresses, or
  local machine setup anywhere in the repository. Everything here
  must make sense to a reader who has only this repo and the
  documented dependencies.

## Finish the job: tests green, everything pushed

- Build and run the relevant tests before pushing, and push only
  when they are green. A change that adds behaviour adds tests for
  it, with a reproducer that fails before the change where that is
  practical.
- Commit and push every finished, verified piece of work as soon as
  it is done; do not leave finished work sitting in a working tree.
- Before pushing, pull and rebase onto concurrent work so history
  stays linear and no one else's commits are clobbered. After
  pushing, verify the remote head matches what you pushed.
- Never push uncommitted or half-finished work, and never rewrite
  published history.
- Pull requests to upstream stay standalone and self-contained: one
  topic, representative tests, and no fork-only files (including
  this one).
