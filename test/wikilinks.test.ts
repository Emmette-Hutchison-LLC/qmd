/**
 * Tests for LLC-402 — wikilink graph-walk channel.
 *
 * Covers:
 *  - extractWikilinkEdges: body links, frontmatter relations, scalar
 *    `source:` form, aliases, broken targets, dedup, self-references
 *    (caller's responsibility but verified)
 *  - createWikilinkEdgesSchema: idempotent table + index creation
 *  - hasWikilinkEdgesTable: detection
 *  - indexWikilinkEdges: write + replace + skip-self
 *  - expandViaGraphWalk: 1-hop, 2-hop, edge-kind filter, seed exclusion,
 *    per-seed cap, collection scope
 *  - degradation when wikilink_edges table is absent
 *
 * Fixtures are synthesized markdown — no real ERH vault content.
 */

import { describe, test, expect, beforeEach } from "vitest";
import { openDatabase, type Database } from "../src/db.js";
import {
  EDGE_KINDS,
  DEFAULT_GRAPH_WALK_EDGES,
  extractWikilinkEdges,
  createWikilinkEdgesSchema,
  hasWikilinkEdgesTable,
  indexWikilinkEdges,
  expandViaGraphWalk,
  type EdgeKind,
} from "../src/wikilinks.js";
import type { RankedResult } from "../src/store.js";

// ---------------------------------------------------------------------------
// extractWikilinkEdges
// ---------------------------------------------------------------------------

describe("extractWikilinkEdges", () => {
  test("returns empty for plain markdown with no links", () => {
    expect(extractWikilinkEdges("Just some plain text.")).toEqual([]);
  });

  test("captures body wikilinks", () => {
    const edges = extractWikilinkEdges(
      "See [[topic-a]] and also [[topic-b]] for details."
    );
    expect(edges).toEqual([
      { target: "topic-a", kind: "body" },
      { target: "topic-b", kind: "body" },
    ]);
  });

  test("captures aliased wikilinks ([[target|display]])", () => {
    const edges = extractWikilinkEdges("Check [[real-slug|some display text]].");
    expect(edges).toEqual([{ target: "real-slug", kind: "body" }]);
  });

  test("strips path prefix and .md extension", () => {
    const edges = extractWikilinkEdges("Refs [[knowledge/claims/x.md]].");
    expect(edges).toEqual([{ target: "x", kind: "body" }]);
  });

  test("captures frontmatter relation lists", () => {
    const md = [
      "---",
      "type: claim",
      "reinforces:",
      '  - "[[a]]"',
      '  - "[[b]]"',
      "extends:",
      "  - [[c]]",
      "---",
      "Body has [[d]].",
    ].join("\n");
    const edges = extractWikilinkEdges(md);
    expect(edges).toEqual([
      { target: "a", kind: "reinforces" },
      { target: "b", kind: "reinforces" },
      { target: "c", kind: "extends" },
      { target: "d", kind: "body" },
    ]);
  });

  test("captures scalar `source:` form", () => {
    const md = [
      "---",
      "type: claim",
      'source: "[[origin-note]]"',
      "---",
      "Body.",
    ].join("\n");
    const edges = extractWikilinkEdges(md);
    expect(edges).toEqual([{ target: "origin-note", kind: "source" }]);
  });

  test("dedupes repeated edges", () => {
    const md = "Refs [[same-slug]] and again [[same-slug]] and [[same-slug.md]].";
    const edges = extractWikilinkEdges(md);
    expect(edges).toEqual([{ target: "same-slug", kind: "body" }]);
  });

  test("a body link and a frontmatter relation to the same target both appear", () => {
    const md = [
      "---",
      "reinforces:",
      '  - "[[topic]]"',
      "---",
      "Body refers to [[topic]] inline too.",
    ].join("\n");
    const edges = extractWikilinkEdges(md);
    // Different kinds → both kept.
    expect(edges).toEqual([
      { target: "topic", kind: "reinforces" },
      { target: "topic", kind: "body" },
    ]);
  });
});

// ---------------------------------------------------------------------------
// Schema management + indexing
// ---------------------------------------------------------------------------

function freshDb(): Database {
  const db = openDatabase(":memory:");
  // Documents + content tables are prerequisites for wikilink_edges
  // (FK on documents.id) and for slug resolution in graph-walk.
  db.prepare(`
    CREATE TABLE documents (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      collection TEXT NOT NULL,
      path TEXT NOT NULL,
      title TEXT NOT NULL,
      hash TEXT NOT NULL,
      created_at TEXT NOT NULL,
      modified_at TEXT NOT NULL,
      active INTEGER NOT NULL DEFAULT 1,
      UNIQUE(collection, path)
    )
  `).run();
  db.prepare(`
    CREATE TABLE content (
      hash TEXT PRIMARY KEY,
      doc TEXT NOT NULL,
      created_at TEXT NOT NULL
    )
  `).run();
  return db;
}

function insertFixtureDoc(
  db: Database,
  collection: string,
  path: string,
  body: string,
): number {
  const hash = `h_${collection}_${path}`;
  db.prepare(
    `INSERT INTO content (hash, doc, created_at) VALUES (?, ?, ?)`
  ).run(hash, body, "2026-05-11");
  const title = path.replace(/\.md$/, "");
  const result = db.prepare(`
    INSERT INTO documents (collection, path, title, hash, created_at, modified_at, active)
    VALUES (?, ?, ?, ?, ?, ?, 1)
  `).run(collection, path, title, hash, "2026-05-11", "2026-05-11");
  return Number(result.lastInsertRowid);
}

describe("createWikilinkEdgesSchema", () => {
  test("creates the table and is idempotent", () => {
    const db = freshDb();
    expect(hasWikilinkEdgesTable(db)).toBe(false);
    createWikilinkEdgesSchema(db);
    expect(hasWikilinkEdgesTable(db)).toBe(true);
    // Calling again must not throw.
    createWikilinkEdgesSchema(db);
    expect(hasWikilinkEdgesTable(db)).toBe(true);
  });

  test("hasWikilinkEdgesTable returns false on a fresh database", () => {
    const db = freshDb();
    expect(hasWikilinkEdgesTable(db)).toBe(false);
  });
});

describe("indexWikilinkEdges", () => {
  test("writes the extracted edges", () => {
    const db = freshDb();
    createWikilinkEdgesSchema(db);
    const docid = insertFixtureDoc(db, "test", "src.md",
      "---\nreinforces:\n  - \"[[a]]\"\n---\nBody has [[b]].");
    indexWikilinkEdges(db, docid, "---\nreinforces:\n  - \"[[a]]\"\n---\nBody has [[b]].", "src");
    const rows = db.prepare(
      `SELECT target_slug, edge_kind FROM wikilink_edges WHERE source_docid = ?`
    ).all(docid);
    expect(rows).toEqual(
      expect.arrayContaining([
        { target_slug: "a", edge_kind: "reinforces" },
        { target_slug: "b", edge_kind: "body" },
      ])
    );
  });

  test("replaces existing edges on re-index", () => {
    const db = freshDb();
    createWikilinkEdgesSchema(db);
    const docid = insertFixtureDoc(db, "test", "src.md", "Refs [[old]].");
    indexWikilinkEdges(db, docid, "Refs [[old]].");
    indexWikilinkEdges(db, docid, "Refs [[new]] only.");
    const rows = db.prepare(
      `SELECT target_slug FROM wikilink_edges WHERE source_docid = ?`
    ).all(docid) as Array<{ target_slug: string }>;
    expect(rows.map(r => r.target_slug).sort()).toEqual(["new"]);
  });

  test("skips self-references when ownSlug is supplied", () => {
    const db = freshDb();
    createWikilinkEdgesSchema(db);
    const docid = insertFixtureDoc(db, "test", "self.md",
      "Self [[self]] and [[other]].");
    indexWikilinkEdges(db, docid, "Self [[self]] and [[other]].", "self");
    const rows = db.prepare(
      `SELECT target_slug FROM wikilink_edges WHERE source_docid = ?`
    ).all(docid) as Array<{ target_slug: string }>;
    expect(rows.map(r => r.target_slug)).toEqual(["other"]);
  });

  test("no-op when the table is absent", () => {
    const db = freshDb();
    // Don't create the schema.
    expect(hasWikilinkEdgesTable(db)).toBe(false);
    indexWikilinkEdges(db, 999, "Refs [[anything]].");
    // No throw → degraded gracefully.
  });
});

// ---------------------------------------------------------------------------
// expandViaGraphWalk — fixture-based graph
// ---------------------------------------------------------------------------

describe("expandViaGraphWalk", () => {
  let db: Database;
  let docids: Record<string, number>;

  beforeEach(() => {
    db = freshDb();
    createWikilinkEdgesSchema(db);
    docids = {};
    const seedDocs: Array<[string, string, string]> = [
      ["test", "a.md", "---\nreinforces:\n  - \"[[b]]\"\n---\nA refers to [[d]]."],
      ["test", "b.md", "---\nextends:\n  - \"[[c]]\"\n---\nB body."],
      ["test", "c.md", "C body."],
      ["test", "d.md", "D body."],
      ["test", "e.md", "---\ncontradicts:\n  - \"[[a]]\"\n---\nE disagrees."],
    ];
    for (const [coll, path, body] of seedDocs) {
      const slug = path.replace(/\.md$/, "");
      docids[slug] = insertFixtureDoc(db, coll, path, body);
      indexWikilinkEdges(db, docids[slug]!, body, slug);
    }
  });

  function asSeed(slug: string, score = 1.0): RankedResult {
    return {
      file: `test/${slug}.md`,
      displayPath: `test/${slug}.md`,
      title: slug,
      body: "",
      score,
    };
  }

  test("1-hop traversal surfaces direct neighbors", () => {
    // Seed = A. A reinforces B and body-links D. With default edges
    // (body+reinforces+extends+related) both surface.
    const out = expandViaGraphWalk(db, [asSeed("a")]);
    const slugs = out.map(r => r.file).sort();
    expect(slugs).toEqual(["test/b.md", "test/d.md"]);
  });

  test("2-hop traversal also surfaces B's extended neighbor C", () => {
    const out = expandViaGraphWalk(
      db, [asSeed("a")], DEFAULT_GRAPH_WALK_EDGES, 2,
    );
    const slugs = out.map(r => r.file).sort();
    expect(slugs).toEqual(["test/b.md", "test/c.md", "test/d.md"]);
  });

  test("edge-kind filter restricts traversal", () => {
    // Only follow body edges: A only body-links D. B is via reinforces,
    // so excluded.
    const out = expandViaGraphWalk(db, [asSeed("a")], ["body"]);
    expect(out.map(r => r.file)).toEqual(["test/d.md"]);
  });

  test("excludes contradicts by default", () => {
    // E contradicts A, but contradicts isn't in DEFAULT_GRAPH_WALK_EDGES.
    // Seed = E. E only has a contradicts edge to A → empty result.
    const out = expandViaGraphWalk(db, [asSeed("e")]);
    expect(out).toEqual([]);
  });

  test("explicitly enabling contradicts surfaces the disagreeing note", () => {
    const out = expandViaGraphWalk(
      db,
      [asSeed("e")],
      ["body", "reinforces", "extends", "contradicts"],
    );
    expect(out.map(r => r.file)).toEqual(["test/a.md"]);
  });

  test("seeds are excluded from the result set", () => {
    const out = expandViaGraphWalk(
      db,
      [asSeed("a"), asSeed("b")],
      DEFAULT_GRAPH_WALK_EDGES,
      1,
    );
    // Neither a.md nor b.md should appear in their own neighbors.
    expect(out.map(r => r.file)).not.toContain("test/a.md");
    expect(out.map(r => r.file)).not.toContain("test/b.md");
  });

  test("limitPerSeed caps the per-seed neighbor count", () => {
    // Use limit=1: A has 2 edges (B, D); only 1 should be picked.
    const out = expandViaGraphWalk(
      db,
      [asSeed("a")],
      DEFAULT_GRAPH_WALK_EDGES,
      1,
      1, // limitPerSeed
    );
    expect(out).toHaveLength(1);
  });

  test("collection filter excludes off-collection matches", () => {
    // Cross-collection: drop a duplicate "b" in a different collection.
    const otherDocid = insertFixtureDoc(db, "other", "b.md", "Other-collection B.");
    indexWikilinkEdges(db, otherDocid, "Other-collection B.", "b");
    // Seed = A. With collection=other, A's neighbors (in 'test') resolve
    // only to the 'other' B if it shares the slug. Since the LIKE-by-slug
    // matches both, the collection filter must restrict.
    const out = expandViaGraphWalk(
      db, [asSeed("a")], DEFAULT_GRAPH_WALK_EDGES, 1, 5, "other",
    );
    // Only the 'other/b.md' should match (slug b resolves), not test/d.md
    // (no copy in 'other'). D drops out entirely because the slug 'd'
    // isn't present in the 'other' collection.
    expect(out.map(r => r.file)).toEqual(["other/b.md"]);
  });

  test("returns empty when seeds resolve to no docids", () => {
    const out = expandViaGraphWalk(db, [
      { ...asSeed("nonexistent"), file: "test/nonexistent.md" },
    ]);
    expect(out).toEqual([]);
  });

  test("degrades to empty when the table is absent", () => {
    const bareDb = freshDb();
    // Don't call createWikilinkEdgesSchema.
    const out = expandViaGraphWalk(bareDb, [asSeed("a")]);
    expect(out).toEqual([]);
  });
});

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

describe("constants", () => {
  test("EDGE_KINDS includes all expected kinds", () => {
    expect(EDGE_KINDS).toContain("body");
    expect(EDGE_KINDS).toContain("reinforces");
    expect(EDGE_KINDS).toContain("extends");
    expect(EDGE_KINDS).toContain("contradicts");
    expect(EDGE_KINDS).toContain("superseded_by");
    expect(EDGE_KINDS).toContain("related");
    expect(EDGE_KINDS).toContain("sources");
    expect(EDGE_KINDS).toContain("source");
  });

  test("DEFAULT_GRAPH_WALK_EDGES excludes contradicts and superseded_by", () => {
    expect(DEFAULT_GRAPH_WALK_EDGES).not.toContain("contradicts");
    expect(DEFAULT_GRAPH_WALK_EDGES).not.toContain("superseded_by");
  });

  test("EdgeKind type covers every value in EDGE_KINDS", () => {
    // Compile-time check via runtime assertion.
    for (const k of EDGE_KINDS) {
      const cast: EdgeKind = k;
      expect(typeof cast).toBe("string");
    }
  });
});
