# ST1 controller review — partial acceptance, CONTINUE

Submitted 3290b3367720d54e75490abb112cbe0f4bc75cba; base 540fe997cad9f37f6b4f877c38f68cc7d2ef5fcf; integrated 5848316ce35c2f5cce799db81dc375217bfa4839; annotated tag st/async-compaction-20261125/local/ST1-reviewed. The documents are retained as design evidence, not an adopted specification verbatim.

Verified exact parent, evidence-only diff and whitespace; replayed tag retrieval for all three documents; inspected AutoCompact._archive and SessionState.commit_summary. Tests were designed, not implemented or executed. No runtime changes.

Binding ST2 corrections:
- Never hold the session/turn lock across any background model RPC (including replay probes). A normal turn must run while a same-session background RPC is suspended. Snapshot and short guarded apply can serialize with the existing turn boundary; do not wait for the RPC on the turn path. Hard-pressure fallback can supersede pending work.
- Do not compare whole revision for equality: appends advance it. Existing commit_summary protects generation and prefix but is not sufficient alone: atomically validate checkpoint/compaction identity and provider-state eligibility too, at the write boundary. Preserve append suffix and activity; use an explicit checkpoint identity or equivalent predicate, not a precheck outside the write.
- Preserve existing idle behavior when Off. Start with existing idle eligibility for background admission when On; defer a new token-soft policy unless a precise, tested need is demonstrated in this stage. Bound pending/running work globally and per session; no automatic provider retries in the first version.
- Background inference must use an explicitly configured and verified local compactor with no primary or cloud fallback. Manual/dry-run and hard-pressure paths keep existing behavior. UI wiring is the following stage; use truthful applied/skipped/failed events, with applied only after durable publication.

Closeout: worker reported stopped; controller saw no registered owned external jobs and no tracked dirt, untracked or ignored files. No caches to recover, no external payloads to retrieve, and no old/duplicate evidence to archive. Verified tag retrieval and worktree absence from disk and Git registry. Retired /home/sobomax/projects/nanobot-worktrees/async-compaction-20261125-local-ST1. Measured 1914327552 allocated bytes across both roots after retirement, below 3221225472; no overrun consumed. Branch and tag preserved.
