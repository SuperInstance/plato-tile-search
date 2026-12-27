# plato-tile-search

Lexical tile retrieval without a vector database: every indexed tile is
scored against the query by four word/character overlap signals —
keyword containment, trigram Jaccard, word Jaccard, domain match —
combined as a fixed weighted sum, filtered by a minimum score, and
returned best-first. It is a linear scan with a stated scoring rule, not
an inverted index and not semantic search.

```toml
[dependencies]
plato-tile-search = "0.1.2"
```

## Why it exists

How do you find the relevant tiles in a corpus small enough to scan,
with no embedding service and no external index, and with scores a
caller can decompose and audit? Each result carries its four component
scores, so a ranking can always be explained. The negative space: no
stemming (crate docs once claimed stemmed matching; the code does
substring containment, which is different), no synonyms, no embeddings,
no persistence, and no index structure — cost is linear in corpus size
per query. For lifecycle stages on tiles use
[plato-tile-core](https://github.com/SuperInstance/plato-tile-core);
for gating tiles before storage use
[plato-tile-validate](https://github.com/SuperInstance/plato-tile-validate).
Earlier documentation cited fleet corpus sizes and framework crate
counts that are not verifiable from this crate; those claims are removed.

## Theory

A `SearchableTile { id, question, answer, tags, domain }` is searched as
`all_text = question + " " + answer + " " + tags`. For query $q$ and
tile text $t$ (both lowercased where noted), the signals are:

- **Keyword** $k$: fraction of query words (whitespace-split) that occur
  as *substrings* of the lowercased text. Substring, not word match:
  query `"cat"` matches `"concatenate"`. Repeated query words count
  repeatedly.
- **Trigram** $g$: Jaccard similarity $|A\cap B|/|A\cup B|$ of the
  character-trigram *sets* of lowercased query and text. Texts shorter
  than 3 characters have empty trigram sets; empty/empty scores 0 here
  (unlike plato-tile-validate's word Jaccard, which scores 1).
- **Word Jaccard** $w$: Jaccard of whitespace word sets, lowercased.
  Punctuation stays attached: `"level."` and `"level"` are different
  words.
- **Domain** $d$: 1.0 if the tile's domain contains the whole query as a
  substring (case-insensitive), else the fraction of query words that
  are substrings of the domain.

Score $= 0.35k + 0.25g + 0.25w + 0.15d$ with default
`SearchConfig` weights (sum 1.0, so scores lie in $\[0,1]$ for default
weights; custom weights are unvalidated and can leave that range).
Results with score ≥ `min_score` (default 0.05) are sorted descending
and truncated to `max_results` (default 20). Ties keep hash-map
iteration order — unspecified across runs. `search_domain` searches
everything, truncates, *then* filters by exact domain equality, so a
domain's best tile can be crowded out of the top-20 by other domains
before filtering. That ordering is a known wart, stated so callers do
not rely on `search_domain` for completeness.

Indexing is a map by id: re-indexing an id replaces the tile;
`remove(id)` reports whether it existed.

## Worked example

```rust
use plato_tile_search::{SearchableTile, TileSearch};

let tile = |id: &str, q: &str, a: &str, domain: &str| SearchableTile {
    id: id.into(), question: q.into(), answer: a.into(),
    tags: vec![], domain: domain.into(),
};
let mut idx = TileSearch::new();
idx.index(tile("1", "pythagorean theorem formula", "a squared plus b squared", "math"));
idx.index(tile("2", "boiling point of water", "100 degrees celsius", "physics"));

let results = idx.search("pythagorean theorem");
assert_eq!(results.len(), 1);
assert_eq!(results[0].tile_id, "1");
assert_eq!(results[0].keyword_score, 1.0); // both query words present
assert!(results[0].score > 0.35); // keyword term alone contributes 0.35

assert!(idx.search("zzzz qqqq").is_empty());
assert_eq!(idx.len(), 2);
assert!(idx.remove("2") && !idx.remove("2"));
```

## API guide

| Item | Signature | Failure mode |
|---|---|---|
| `TileSearch::new()` / `with_config(SearchConfig)` | construction | weights/thresholds unvalidated |
| `index(tile)` | insert/replace by id | — |
| `remove(id) -> bool` | delete | `false` if absent |
| `search(query) -> Vec<SearchResult>` | ranked scan | empty query scores 0 everywhere, returns empty at default `min_score` |
| `search_domain(query, domain)` | search then filter | truncation before filtering, see Theory |
| `len()`, `is_empty()` | readings | — |
| `SearchResult { tile_id, score, keyword_score, trigram_score, word_jaccard, domain_score }` | decomposed score | — |
| `SearchConfig { keyword/trigram/jaccard/domain_weight, min_score, max_results }` | all public | — |

Cost per query: O(corpus × (text length + trigram sets)), rebuilt from
scratch each call — no precomputation at index time.

## Honest limitations

- Linear scan with per-query allocation; suitable for thousands of
  tiles, not millions.
- Lexical only: paraphrases with no shared words/trigrams score ~0.
- Substring keyword matching over-matches short query words.
- Tie order unspecified; rankings of equal-score tiles are not stable
  across runs.
- `search_domain` incompleteness (above) is inherited behaviour, kept
  and documented rather than silently changed.

## Not this? Look next

- Need tiles validated/scored/stored as lifecycle stages? Use
  [plato-tile-core](https://github.com/SuperInstance/plato-tile-core).
- Need duplicate detection at intake? Use
  [plato-tile-validate](https://github.com/SuperInstance/plato-tile-validate)
  (similarity gate) — search ranks, it does not gate.
- Need population statistics over search scores? Use
  [flux-census](https://github.com/SuperInstance/flux-census).

## Goes with

Recipe: accepted tiles from
[plato-tile-validate](https://github.com/SuperInstance/plato-tile-validate)
→ `index` → `search(query)` → feed top tiles as prompt context, logging
component scores when a ranking surprises. Handoff types:
`SearchableTile` in, `Vec<SearchResult>` out; the id is the join key
back to storage in
[plato-tile-core](https://github.com/SuperInstance/plato-tile-core).

## Help improve / expand

- Filter-then-truncate in `search_domain` behind a config flag or as a
  new method; done when a test with >20 off-domain hits still returns
  the domain's best tile.
- Precompute trigram/word sets at `index` time; verdicts must not change.
- A result whose component scores do not recombine to its `score` under
  the configured weights falsifies the Theory section — submit it.

## References

- Jaccard, P. (1912). The distribution of the flora in the alpine zone.
  *New Phytologist* 11(2), 37–50.
- Manning, C. D., Raghavan, P. & Schütze, H. (2008). *Introduction to
  Information Retrieval.* Cambridge University Press. (Why production
  systems use inverted indexes and tf–idf; this crate deliberately
  trades both for auditability at small scale.)

MIT. Zero dependencies.
