/**
 * wikilinks — LLC-402 graph-walk channel for hybrid retrieval.
 *
 * Markdown vaults (Obsidian-style) carry semantic signal in wikilinks:
 *
 *   - `[[link]]` references in the body
 *   - frontmatter relation fields: `reinforces`, `extends`, `contradicts`,
 *     `superseded_by`, `related`, `sources`, `source`
 *
 * qmd's current BM25 + vector + RRF + LLM-reranker pipeline doesn't use
 * any of this structure. This module adds:
 *
 *   1. An index-time extraction pass that materializes
 *      `wikilink_edges (source_docid, target_slug, edge_kind)` rows.
 *   2. A query-time graph-walk that expands the top fused results via
 *      1-hop (or 2-hop) traversal, producing another ranked candidate
 *      list that participates in RRF fusion.
 *
 * Design doc: `docs/graph-walk-plan.md`.
 */

import type { Database } from "./db.js";
import type { RankedResult } from "./store.js";

// Edge kinds we extract. The first one ("body") is plain `[[link]]`
// references inside the markdown body; the rest are typed frontmatter
// relations matching the Obsidian/ERH wiki schema.
export const EDGE_KINDS = [
  "body",
  "reinforces",
  "extends",
  "contradicts",
  "superseded_by",
  "related",
  "sources",
  "source",
] as const;

export type EdgeKind = (typeof EDGE_KINDS)[number];

// Frontmatter keys we walk (the relation fields, not the catch-all body
// scan). Kept separate from EDGE_KINDS because EDGE_KINDS also includes
// the "body" pseudo-kind.
const FRONTMATTER_RELATION_KEYS = [
  "reinforces",
  "extends",
  "contradicts",
  "superseded_by",
  "related",
  "sources",
  "source",
] as const;

export type ExtractedEdge = {
  /** Slug — basename of the wikilink target, no `.md` suffix. */
  target: string;
  kind: EdgeKind;
};

/** Default edge filter for the graph-walk query channel.
 *
 * `contradicts` is excluded because it's semantically *opposed* — a note's
 * contradicts neighborhood is unlikely to share the same relevance signal
 * as the seed. `superseded_by` is excluded as a stale pointer (the
 * superseder is typically what callers want to surface instead).
 */
export const DEFAULT_GRAPH_WALK_EDGES: EdgeKind[] = [
  "body",
  "reinforces",
  "extends",
  "related",
];

// ----------------------------------------------------------------------------
// Schema management
// ----------------------------------------------------------------------------

/**
 * Create `wikilink_edges` and its supporting index. Idempotent. Call
 * during `initializeDatabase`.
 */
export function createWikilinkEdgesSchema(db: Database): void {
  db.prepare(`
    CREATE TABLE IF NOT EXISTS wikilink_edges (
      source_docid INTEGER NOT NULL,
      target_slug  TEXT NOT NULL,
      edge_kind    TEXT NOT NULL,
      PRIMARY KEY (source_docid, target_slug, edge_kind),
      FOREIGN KEY (source_docid) REFERENCES documents(id) ON DELETE CASCADE
    )
  `).run();
  db.prepare(`
    CREATE INDEX IF NOT EXISTS wikilink_edges_target
    ON wikilink_edges(target_slug, edge_kind)
  `).run();
}

/** True iff the wikilink_edges table exists. Used by the query path to
 * degrade silently on old databases. */
export function hasWikilinkEdgesTable(db: Database): boolean {
  const row = db.prepare(
    `SELECT name FROM sqlite_master WHERE type='table' AND name='wikilink_edges'`
  ).get();
  return Boolean(row);
}

// ----------------------------------------------------------------------------
// Extraction
// ----------------------------------------------------------------------------

/** Strip `.md` extension and any directory path, returning just the slug. */
function slugify(target: string): string {
  const noFragment = target.split("#")[0] ?? target;
  const base = noFragment.split("/").pop() ?? noFragment;
  return base.replace(/\.md$/i, "").trim();
}

/** Match `[[target]]` or `[[target|display]]`. Captures only the target. */
const WIKILINK_RE = /\[\[([^\]|]+)(?:\|[^\]]+)?\]\]/g;

/** Split the document into frontmatter and body. */
function splitFrontmatter(content: string): { frontmatter: string; body: string } {
  if (!content.startsWith("---\n") && !content.startsWith("---\r\n")) {
    return { frontmatter: "", body: content };
  }
  const start = content.indexOf("\n") + 1;
  const end = content.indexOf("\n---", start);
  if (end === -1) return { frontmatter: "", body: content };
  return {
    frontmatter: content.slice(start, end),
    body: content.slice(end + 4),
  };
}

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

/** Extract slugs from a YAML list field whose values are quoted-or-bare
 * `"[[slug]]"` wikilinks. Regex-based parsing matches the approach used
 * elsewhere in the qmd / ERH vault toolchain — keeps the dependency
 * surface to SQLite-only at index time. */
function extractRelationField(frontmatter: string, key: string): string[] {
  const fm = frontmatter.endsWith("\n") ? frontmatter : `${frontmatter}\n`;
  const scalarRe = new RegExp(`^${escapeRegex(key)}:\\s*(.+)$`, "m");
  const listRe = new RegExp(
    `^${escapeRegex(key)}:\\s*\\n((?:  - .+\\n)+)`,
    "m"
  );

  // List form first (more specific) — avoids capturing the "key:" header
  // as a scalar.
  const list = fm.match(listRe);
  if (list) {
    const slugs: string[] = [];
    for (const line of (list[1] ?? "").split("\n")) {
      const trimmed = line.trim();
      if (!trimmed.startsWith("- ")) continue;
      const val = trimmed.slice(2).trim().replace(/^['"]|['"]$/g, "");
      const link = val.match(/\[\[([^\]|]+)(?:\|[^\]]+)?\]\]/);
      if (link) {
        const slug = slugify(link[1] ?? "");
        if (slug) slugs.push(slug);
      }
    }
    return slugs;
  }

  // Scalar form: `source: "[[link]]"` (single wikilink as scalar).
  const scalar = fm.match(scalarRe);
  if (scalar) {
    const val = (scalar[1] ?? "").trim().replace(/^['"]|['"]$/g, "");
    const link = val.match(/\[\[([^\]|]+)(?:\|[^\]]+)?\]\]/);
    return link ? [slugify(link[1] ?? "")].filter(Boolean) : [];
  }

  return [];
}

/**
 * Extract all wikilink edges from a markdown document.
 *
 *   - Frontmatter relation fields produce typed edges
 *     (`reinforces`, `extends`, `contradicts`, etc.).
 *   - Body `[[link]]` references produce `body` edges.
 *
 * Returns deduped edges. Order is stable per call.
 */
export function extractWikilinkEdges(content: string): ExtractedEdge[] {
  const { frontmatter, body } = splitFrontmatter(content);
  const seen = new Set<string>();
  const edges: ExtractedEdge[] = [];

  // Frontmatter relations.
  for (const key of FRONTMATTER_RELATION_KEYS) {
    for (const slug of extractRelationField(frontmatter, key)) {
      const dedupeKey = `${key}:${slug}`;
      if (seen.has(dedupeKey)) continue;
      seen.add(dedupeKey);
      edges.push({ target: slug, kind: key as EdgeKind });
    }
  }

  // Body wikilinks.
  for (const match of body.matchAll(WIKILINK_RE)) {
    const raw = match[1];
    if (!raw) continue;
    const slug = slugify(raw);
    if (!slug) continue;
    const dedupeKey = `body:${slug}`;
    if (seen.has(dedupeKey)) continue;
    seen.add(dedupeKey);
    edges.push({ target: slug, kind: "body" });
  }

  return edges;
}

// ----------------------------------------------------------------------------
// Indexing
// ----------------------------------------------------------------------------

/**
 * Replace the wikilink edges for a document. Called from the index loop
 * after `insertDocument` / `updateDocument`. Idempotent — DELETEs all
 * existing edges for this docid, then INSERTs the new ones.
 */
export function indexWikilinkEdges(
  db: Database,
  documentId: number,
  content: string,
  ownSlug?: string,
): void {
  if (!hasWikilinkEdgesTable(db)) return;
  const edges = extractWikilinkEdges(content);

  const tx = db.transaction(() => {
    db.prepare(`DELETE FROM wikilink_edges WHERE source_docid = ?`).run(documentId);
    const insert = db.prepare(
      `INSERT OR IGNORE INTO wikilink_edges (source_docid, target_slug, edge_kind)
       VALUES (?, ?, ?)`
    );
    for (const edge of edges) {
      // Skip self-references.
      if (ownSlug && edge.target === ownSlug) continue;
      insert.run(documentId, edge.target, edge.kind);
    }
  });
  tx();
}

// ----------------------------------------------------------------------------
// Query — graph-walk channel
// ----------------------------------------------------------------------------

type FileRow = {
  docid: number;
  filepath: string;
  displayPath: string;
  title: string;
  body: string;
};

/** Resolve a list of slugs back to documents. Honors an optional collection filter.
 *
 * The vault may have multiple docs with the same slug in different
 * collections / paths; we pick the lowest-id (oldest) active match. This
 * is a deterministic tiebreaker — the graph-walk channel is a recall
 * booster, not a precision oracle.
 */
function resolveSlugToFiles(
  db: Database,
  slugs: string[],
  collection?: string,
): Map<string, FileRow> {
  if (slugs.length === 0) return new Map();

  // Match `path` ending in `<slug>.md`. SQLite LIKE patterns are
  // readable for short slug lists; if this becomes a bottleneck a
  // dedicated slug column with an index is the next step.
  const orClauses = slugs.map(() => `d.path LIKE ?`).join(" OR ");
  const likeParams = slugs.map(s => `%${s}.md`);
  let sql = `
    SELECT d.id AS docid_int, d.collection, d.path, d.title, c.doc AS body
    FROM documents d
    JOIN content c ON c.hash = d.hash
    WHERE d.active = 1
      AND (${orClauses})
  `;
  const args: (string | number)[] = [...likeParams];
  if (collection) {
    sql += ` AND d.collection = ?`;
    args.push(collection);
  }

  const rows = db.prepare(sql).all(...args) as Array<{
    docid_int: number;
    collection: string;
    path: string;
    title: string;
    body: string;
  }>;

  const bySlug = new Map<string, FileRow>();
  for (const row of rows) {
    const base = row.path.split("/").pop() ?? row.path;
    const slug = base.replace(/\.md$/i, "");
    const filepath = `${row.collection}/${row.path}`;
    const existing = bySlug.get(slug);
    if (!existing || existing.docid > row.docid_int) {
      bySlug.set(slug, {
        docid: row.docid_int,
        filepath,
        displayPath: filepath,
        title: row.title,
        body: row.body ?? "",
      });
    }
  }
  return bySlug;
}

/** Resolve a seed filepath ("collection/path") to its docid. */
function filepathToDocid(db: Database, filepath: string): number | null {
  const slashIdx = filepath.indexOf("/");
  if (slashIdx === -1) return null;
  const collection = filepath.slice(0, slashIdx);
  const path = filepath.slice(slashIdx + 1);
  const row = db.prepare(
    `SELECT id FROM documents WHERE collection = ? AND path = ? AND active = 1`
  ).get(collection, path) as { id: number } | undefined;
  return row?.id ?? null;
}

/**
 * Expand `seeds` via 1-hop or 2-hop wikilink traversal, returning a
 * ranked list of neighbor documents.
 *
 * Score model: deterministic decay by hop distance.
 *   - hop 1 → base 0.7, minus 0.01 × seed_rank
 *   - hop 2 → base 0.4
 *
 * The RRF fusion above this consumes only the rank (1-indexed
 * position), so absolute scores matter only for within-list ordering.
 */
export function expandViaGraphWalk(
  db: Database,
  seeds: RankedResult[],
  edgeKinds: EdgeKind[] = DEFAULT_GRAPH_WALK_EDGES,
  hops: 1 | 2 = 1,
  limitPerSeed = 5,
  collection?: string,
): RankedResult[] {
  if (!hasWikilinkEdgesTable(db)) return [];
  if (seeds.length === 0) return [];
  if (edgeKinds.length === 0) return [];

  // Resolve seeds to docids and self-slugs (so we don't promote a seed
  // as its own neighbor).
  const seedDocids: number[] = [];
  const seedSlugs = new Set<string>();
  const seedFilepaths = new Set<string>();
  for (const seed of seeds) {
    seedFilepaths.add(seed.file);
    const docid = filepathToDocid(db, seed.file);
    if (docid !== null) {
      seedDocids.push(docid);
      const base = seed.file.split("/").pop() ?? "";
      seedSlugs.add(base.replace(/\.md$/i, ""));
    }
  }
  if (seedDocids.length === 0) return [];

  // 1-hop: edges out of seed docids matching the kind filter.
  const kindPlaceholders = edgeKinds.map(() => "?").join(",");
  const seedPlaceholders = seedDocids.map(() => "?").join(",");
  const stmt = db.prepare(`
    SELECT source_docid, target_slug, edge_kind
    FROM wikilink_edges
    WHERE source_docid IN (${seedPlaceholders})
      AND edge_kind IN (${kindPlaceholders})
  `);
  const rows = stmt.all(...seedDocids, ...edgeKinds) as Array<{
    source_docid: number;
    target_slug: string;
    edge_kind: string;
  }>;

  const seedDocidToRank = new Map<number, number>();
  for (let i = 0; i < seedDocids.length; i++) {
    seedDocidToRank.set(seedDocids[i]!, i);
  }

  const neighborsBySeed = new Map<number, string[]>();
  for (const row of rows) {
    if (seedSlugs.has(row.target_slug)) continue;
    const list = neighborsBySeed.get(row.source_docid) ?? [];
    if (list.length < limitPerSeed && !list.includes(row.target_slug)) {
      list.push(row.target_slug);
      neighborsBySeed.set(row.source_docid, list);
    }
  }

  const slugScores = new Map<string, number>();
  for (const [seedDocid, neighborSlugs] of neighborsBySeed) {
    const seedRank = seedDocidToRank.get(seedDocid) ?? 0;
    for (const slug of neighborSlugs) {
      const score = 0.7 - 0.01 * seedRank;
      const existing = slugScores.get(slug);
      slugScores.set(slug, Math.max(existing ?? 0, score));
    }
  }

  if (hops === 2) {
    // Hop 2: follow edges out of hop-1 neighbors. Cap at the per-seed
    // limit by counting through hop-1 slugs as quasi-seeds.
    const hop1Slugs = [...slugScores.keys()];
    const hop1Files = resolveSlugToFiles(db, hop1Slugs, collection);
    const hop1Docids = [...hop1Files.values()].map(f => f.docid);
    if (hop1Docids.length > 0) {
      const hop1Placeholders = hop1Docids.map(() => "?").join(",");
      const hop2Rows = db.prepare(`
        SELECT source_docid, target_slug
        FROM wikilink_edges
        WHERE source_docid IN (${hop1Placeholders})
          AND edge_kind IN (${kindPlaceholders})
      `).all(...hop1Docids, ...edgeKinds) as Array<{
        source_docid: number;
        target_slug: string;
      }>;
      for (const row of hop2Rows) {
        if (seedSlugs.has(row.target_slug)) continue;
        if (slugScores.has(row.target_slug)) continue; // already hop-1
        slugScores.set(row.target_slug, 0.4);
      }
    }
  }

  if (slugScores.size === 0) return [];

  // Resolve neighbor slugs back to actual files.
  const resolved = resolveSlugToFiles(
    db, [...slugScores.keys()], collection,
  );

  const results: RankedResult[] = [];
  for (const [slug, score] of slugScores) {
    const file = resolved.get(slug);
    if (!file) continue;
    if (seedFilepaths.has(file.filepath)) continue;
    results.push({
      file: file.filepath,
      displayPath: file.displayPath,
      title: file.title,
      body: file.body,
      score,
    });
  }

  // Sort descending by score; ties broken by filepath for determinism.
  results.sort((a, b) => b.score - a.score || a.file.localeCompare(b.file));
  return results;
}
