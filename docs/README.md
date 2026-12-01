# DUST documentation

This directory is the working reference for humans and coding agents. It separates
current project facts, research evidence, plans, and dated history so proposals do
not become mistaken for implemented behavior.

## Start here

- [TASKS](TASKS.md): prioritized work grouped by phase, with completion criteria.
- [PLANNING](PLANNING.md): current performance hypothesis, decision gates, and roadmap.
- [RESEARCH](RESEARCH.md): evidence map and links to research notes.
- [KNOWLEDGE](KNOWLEDGE.md): code map, terminology, invariants, and benchmark rules.
- [REFERENCES](REFERENCES.md): source register and citation policy.
- [HISTORY](HISTORY.md): dated decisions and material project changes.
- [MEMORIES](MEMORIES.md): durable lessons worth carrying across sessions.

## Directory map

| Directory | Contents | Update rule |
| --- | --- | --- |
| `planning/` | Active strategy, hypotheses, and experiment design | Replace stale plans; retain decisions in `decisions/` |
| `tasks/` | Phase-grouped work and completion checks | Update status when evidence changes |
| `research/` | Source-backed paper, framework, and optimization notes | Cite claims; distinguish evidence from inference |
| `knowledge/` | Stable implementation facts and operational conventions | Keep one authoritative explanation per topic |
| `references/` | Bibliographic register and external links | Keep source metadata and access dates current |
| `benchmarks/` | Protocols, raw-result schemas, and measured reports | Never mix incomparable hardware or workloads |
| `decisions/` | Accepted architecture/experiment decisions | Record alternatives, rationale, and revisit triggers |
| `history/` | Append-only milestone notes | Date entries; link supporting evidence |
| `memories/` | Small durable handoff notes | Store only lessons not recoverable from code/docs |

## Reading routes

- Planning a Rust/framework experiment: read `PLANNING.md`, `research/rust-frameworks.md`, `research/performance-opportunities.md`, and the active task phase.
- Changing DUST math: read `knowledge/codebase-map.md` and `research/dust-paper.md`; preserve the estimator invariants listed there.
- Making a speedup claim: read `knowledge/benchmark-methodology.md` and the relevant benchmark report; state hardware, workload, quality, and measurement method.
- Starting a fresh agent session: read this file, then only the index for the task branch. Load detailed notes by their links.

## Evidence labels

Use **Source fact** for directly supported claims, **Repo fact** for current code/configuration, **Inference** for reasoned conclusions, and **Hypothesis** for untested ideas. Mark unknowns explicitly. A proposal is not an implementation, and a microbenchmark is not an end-to-end result.
