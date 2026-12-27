// Compile-verified copy of the CONTRACT.md example.
fn main() {
    use plato_tile_search::{SearchableTile, TileSearch};
    let mut s = TileSearch::new();
    s.index(SearchableTile { id: "t1".into(), question: "how to reef a sail".into(), answer: "ease sheet, drop halyard".into(), tags: vec!["sailing".into()], domain: "boat".into() });
    let hits = s.search("reef sail");
    assert_eq!(hits[0].tile_id, "t1");
}
