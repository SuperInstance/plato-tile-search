use plato_tile_search::{SearchableTile, TileSearch};

fn tile(id: &str, q: &str, domain: &str) -> SearchableTile {
    SearchableTile {
        id: id.into(),
        question: q.into(),
        answer: String::new(),
        tags: vec![],
        domain: domain.into(),
    }
}

#[test]
fn score_recombines_from_components() {
    let mut idx = TileSearch::new();
    idx.index(tile("1", "pythagorean theorem formula", "math"));
    let r = &idx.search("pythagorean theorem")[0];
    let expected = 0.35 * r.keyword_score
        + 0.25 * r.trigram_score
        + 0.25 * r.word_jaccard
        + 0.15 * r.domain_score;
    assert!((r.score - expected).abs() < 1e-12);
    assert_eq!(r.keyword_score, 1.0);
}

#[test]
fn keyword_is_substring_not_word_match() {
    let mut idx = TileSearch::new();
    idx.index(tile("1", "concatenate strings", "code"));
    let results = idx.search("cat");
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].keyword_score, 1.0);
}
