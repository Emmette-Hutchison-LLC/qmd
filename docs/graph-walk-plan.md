# Wikilink graph-walk channel for hybrid retrieval (LLC-402)

**Status:** plan only. The fork was created and this doc landed on `2026-05-11`. Implementation is the next session's work.

**Driver:** ERH vault use case ([LLC-402](https://linear.app/emmettehutchisonllc/issue/LLC-402)). qmd already does BM25 + vector + RRF + LLM reranker hybrid retrieval; the wikilink graph (`[[link]]` body links plus frontmatter `reinforces` / `extends` / `contradicts` / `superseded_by` edges) carries semantic relevance signal that the current pipeline discards. Adding it as a third RRF channel ("1-hop graph-walk over top BM25 + vec results") closes that loop.

This is the v2 ecosystem standard — Toor / Graphify / Rowboat all do graph-walk + vector + lex hybrid. qmd has the substrate; this just wires it together.

## Architectural fit

Reviewing `src/store.ts` `hybridQuery` (lines 4191+):

1. Initial FTS probe.
2. LLM query expansion (lex / vec / hyde sub-queries).
3. Run FTS for each lex sub-query.
4. Batch-embed + sqlite-vec for vec/hyde sub-queries.
5. **RRF fusion** (`reciprocalRankFusion` at line 3519).
6. Chunk + best-chunk-per-doc.
7. Rerank.

**Insertion point:** graph-walk produces an additional `RankedResult[]` list that gets pushed into `rankedLists` before step 5 fusion. The RRF + reranking pipeline handles it uniformly — no separate plumbing for the graph channel.

## Indexing changes (src/store.ts + src/ast.ts)

The graph channel needs an adjacency map at query time. Building it on every query (parsing every note's frontmatter + body for links) is O(corpus). Instead: build at index time, persist alongside FTS / vectors.

### New SQLite table

```sql
CREATE TABLE wikilink_edges (
  source_docid TEXT NOT NULL,           -- docid of the note with the link
  target_slug  TEXT NOT NULL,           -- raw wikilink target (basename, no .md)
  edge_kind    TEXT NOT NULL,           -- 'body' | 'reinforces' | 'extends' |
                                        -- 'contradicts' | 'superseded_by' |
                                        -- 'related' | 'sources' | 'source'
  PRIMARY KEY (source_docid, target_slug, edge_kind),
  FOREIGN KEY (source_docid) REFERENCES files(docid) ON DELETE CASCADE
);
CREATE INDEX wikilink_edges_target ON wikilink_edges(target_slug, edge_kind);
```

Target stored as slug rather than docid because:
- Slug is stable across re-indexes (file paths can change).
- The same slug resolved via `slug → docid` at query time using the existing `files.title` / `displayPath` columns. (See `Store#searchFTS` for the existing path-to-docid pattern.)
- Broken wikilinks (target not in the corpus) still surface as edges; query path filters to only those with a resolved docid.

### Extraction pass

New function in `src/ast.ts` (the markdown AST module):

```typescript
export type ExtractedEdge = {
  target: string;        // slug (basename without .md or extension)
  kind: EdgeKind;
};

export type EdgeKind =
  | "body"
  | "reinforces"
  | "extends"
  | "contradicts"
  | "superseded_by"
  | "related"
  | "sources"
  | "source";

export function extractWikilinkEdges(
  frontmatter: Record<string, unknown>,
  body: string,
): ExtractedEdge[];
```

- Body extraction: regex `/\[\[([^\]|]+)(?:\|[^\]]+)?\]\]/g` (same shape as the ERH vault-graph script). Normalize to slug: take basename after the last `/`, strip `.md` if present.
- Frontmatter extraction: walk the known edge keys (`reinforces`, `extends`, `contradicts`, `superseded_by`, `related`, `sources`, `source`). Each is a list of `"[[wikilink]]"` strings or a single such string. Reuse the same regex.

### Hook into the existing indexing flow

The `Store#indexFiles` (or equivalent — need to read it more closely) calls into AST parsing, then writes to the FTS / vector tables. Add a third write into `wikilink_edges` per file. Reuse the existing transaction so the three writes succeed or fail together.

## Query changes (src/store.ts hybridQuery)

After step 5 (RRF fusion of FTS + vec lists), but **before** step 6 (reranking):

```typescript
// Step 5.5 (LLC-402): graph-walk channel.
// Expand top-K fused results via 1-hop wikilink traversal; produce another
// RankedResult[] and re-fuse. Edge-type filter excludes `contradicts` and
// `superseded_by` by default — semantically opposed and stale-pointer
// respectively, so they don't carry positive relevance.
const graphWalkResults = options?.graphWalkHops === 0
  ? []
  : store.expandViaGraphWalk(
      fused.slice(0, options?.graphWalkSeed ?? 20),
      options?.graphWalkEdges ?? ["body", "reinforces", "extends", "related"],
      options?.graphWalkHops ?? 1,
      options?.graphWalkLimitPerSeed ?? 5,
      collection,
    );

if (graphWalkResults.length > 0) {
  rankedLists.push(graphWalkResults);
  rankedListMeta.push({ source: "graph-walk", queryType: "original", query });
}
const refused = graphWalkResults.length > 0
  ? reciprocalRankFusion(rankedLists, getHybridRrfWeights(rankedListMeta))
  : fused;
const candidates = refused.slice(0, candidateLimit);
```

### New Store method

```typescript
expandViaGraphWalk(
  seeds: RankedResult[],
  edgeKinds: EdgeKind[],
  hops: 1 | 2,
  limitPerSeed: number,
  collection?: string,
): RankedResult[]
```

- Resolve each seed's `file` → docid.
- For each seed, query `wikilink_edges` for outgoing edges in `edgeKinds`.
- For each target_slug, resolve back to a real file (look up in the same `files` table the FTS layer uses; respect `collection` filter if set).
- Score: simple decay by edge distance — seed_rank=0 → score=1.0; hop_1_neighbor → score=0.7; hop_2 (if `hops=2`) → score=0.4.
- Return as `RankedResult[]` so RRF treats it as just another channel.

For 2-hop traversal: BFS with a `visited` set to avoid revisiting seeds.

### New HybridQueryOptions fields

```typescript
graphWalkHops?: 0 | 1 | 2;          // default 1; 0 disables
graphWalkEdges?: EdgeKind[];         // default ["body", "reinforces", "extends", "related"]
graphWalkSeed?: number;              // default 20 — how many fused results to expand from
graphWalkLimitPerSeed?: number;      // default 5 — cap per seed to prevent explosion
```

### RRF weight for the graph channel

In `getHybridRrfWeights`, return a weight of `1.0` for graph-walk channels by default (same as expansion-derived lex / vec lists). Boost is implicit through the rank ordering — if a note is a neighbor of multiple top seeds, it shows up in multiple ranks and gets the natural RRF bump.

## CLI surface (src/cli/qmd.ts)

Add flags to `qmd query` / `qmd search`:

- `--graph-walk-hops <0|1|2>` (default 1)
- `--graph-walk-edges <comma-separated>` (default `body,reinforces,extends,related`)
- `--no-graph` shorthand for `--graph-walk-hops 0`

## MCP tool surface (src/mcp/*)

The MCP query tool's input schema gains the same fields, with the same defaults. Document in the resource description so MCP clients can request `--no-graph` for deterministic-only retrieval.

## Tests (test/)

### Unit tests

- `ast.extractWikilinkEdges()` — body links, multiple frontmatter relations, missing relations, broken targets, aliases (`[[slug|display]]`), paths (`[[knowledge/claims/slug]]`).
- `Store.expandViaGraphWalk()` — seed with known fixture, assert top neighbors.
- `reciprocalRankFusion()` against fixture with 3 lists (existing test gains a 4th channel).

### Integration tests

`test/graph-walk.test.ts` (new) builds a synthetic 10-note corpus with known link structure:

```
A ── reinforces ──> B ── extends ──> C
A ── body ──> D
B ── contradicts ──> E
```

- Query for "A" returns A first (FTS / vec).
- With `graphWalkHops=1`, B and D also surface even if their text content doesn't match the query directly.
- With `graphWalkEdges=["body"]`, only D surfaces (not B).
- Recall against a hand-curated query/expected-result set is at least as good as without graph-walk; precision doesn't regress.

**Fixtures are synthesized markdown samples** — never copies of real ERH vault notes. Standard hygiene per `docs/plans/2026-05-10_llc389-402-plan.md` § LLC-402 in the LLC_Planning repo.

## Compatibility / migration

- Indexing: `wikilink_edges` table created on next `qmd index` (idempotent CREATE IF NOT EXISTS). No existing data invalidated.
- Old qmd databases without the table: the query path detects absence (same pattern as the existing `hasVectors` check at line 4208) and skips the graph channel — degrades to current behavior.
- The default `graphWalkHops=1` means the new behavior is opt-out via `--no-graph`. Operator can ship the fork and existing scripts keep working with improved recall.

## Coordination with vault-graph skill (ERH side)

After this PR lands and the fork is deployed, the ERH vault's `vault-graph` skill (`~/vault/ERH/.claude/skills/vault-graph/SKILL.md`, code in `LLC_Planning/tools/vault/graph.py`) shrinks to its deterministic-only role:

- vault-graph: deterministic edge queries (`contradicts`, `reinforces`, `entity-type`, `entity-links`). No semantic scoring. Useful when the question is "give me EVERY note with X edge."
- vault-search via qmd: hybrid retrieval, now graph-walk-augmented. Useful when the question is "what's relevant to this topic, including the graph neighborhood."

Both skills' SKILL.md updates to mention the split. The graph channel doesn't deprecate vault-graph — they answer different questions.

## Upstream contribution posture

Per operator decision 2026-05-10: **local fork.** Not an upstream PR. The fork lives at `Emmette-Hutchison-LLC/qmd` (public) — fork is safe for public exposure because the code is pure infrastructure (no real vault content, no secrets, test fixtures are synthesized). If upstream interest emerges later, the diff is structured to be PR-extractable.

## Status / next steps

1. ✅ Fork created at `Emmette-Hutchison-LLC/qmd` (2026-05-11).
2. ✅ Implementation plan committed to `docs/graph-walk-plan.md`.
3. ⏳ AST extraction + SQLite table + indexing hook.
4. ⏳ `Store.expandViaGraphWalk` + `hybridQuery` integration.
5. ⏳ CLI / MCP option surface.
6. ⏳ Test fixture + integration tests.
7. ⏳ Update vault-search SKILL.md in `erh-vault` to mention graph-walk.

## References

- Plan: `docs/plans/2026-05-10_llc389-402-plan.md` § LLC-402 in `Emmette-Hutchison-LLC/LLC_Planning`.
- Parent epic: [LLC-398](https://linear.app/emmettehutchisonllc/issue/LLC-398) (Vault v2 capabilities).
- Linear: [LLC-402](https://linear.app/emmettehutchisonllc/issue/LLC-402).
- Upstream qmd RRF: `src/store.ts:3519` `reciprocalRankFusion`.
- Upstream qmd hybridQuery: `src/store.ts:4191`.
