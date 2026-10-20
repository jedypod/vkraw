//! The per-algorithm tables in the documentation are checked against each
//! algorithm's descriptor, so they cannot drift from the code.
use vkraw_core::algorithms::REGISTRY;

fn doc(name: &str) -> String {
    std::fs::read_to_string(format!("{}/../../docs/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}
/// Rows of the first table whose header starts with `header`, as cells.
fn table(text: &str, header: &str) -> Vec<Vec<String>> {
    let start = text
        .find(header)
        .unwrap_or_else(|| panic!("table {header}"));
    text[start..]
        .lines()
        .skip(2)
        .take_while(|line| line.starts_with('|'))
        .map(|line| {
            line.trim_matches('|')
                .split('|')
                .map(|cell| cell.trim().trim_matches('`').to_string())
                .collect()
        })
        .collect()
}
/// A number, or None for "—".
fn number(cell: &str) -> Option<usize> {
    (cell != "—").then(|| cell.trim_end_matches(" px").parse().unwrap())
}

#[test]
fn tiling_table_matches_every_descriptor() {
    let rows = table(&doc("TILING.md"), "| Algorithm | Halo on each side |");
    assert_eq!(rows.len(), REGISTRY.len());
    for algorithm in REGISTRY {
        let d = algorithm.descriptor();
        let row = rows
            .iter()
            .find(|row| row[0].eq_ignore_ascii_case(algorithm.name()))
            .unwrap_or_else(|| panic!("TILING.md lacks {}", algorithm.name()));
        assert_eq!(number(&row[1]), d.halo, "{} halo", algorithm.name());
        assert_eq!(
            number(&row[2]),
            Some(d.scratch_bytes_per_pixel),
            "{} scratch",
            algorithm.name()
        );
        assert_eq!(
            number(&row[3]),
            d.device.map(|device| device.bytes_per_pixel),
            "{} device bytes",
            algorithm.name()
        );
    }
}

#[test]
fn architecture_halo_table_matches_every_descriptor() {
    let rows = table(&doc("ARCHITECTURE.md"), "| Algorithm | Halo per side |");
    assert_eq!(rows.len(), REGISTRY.len());
    for algorithm in REGISTRY {
        let row = rows
            .iter()
            .find(|row| row[0] == algorithm.name())
            .unwrap_or_else(|| panic!("ARCHITECTURE.md lacks {}", algorithm.name()));
        assert_eq!(
            number(&row[1]),
            algorithm.descriptor().halo,
            "{}",
            algorithm.name()
        );
    }
}
