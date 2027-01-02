//! The per-algorithm tables in the documentation are checked against each
//! algorithm's descriptor, so they cannot drift from the code.
use vkraw_core::{
    algorithms::{DMODX, REGISTRY},
    backend::DemosaicAlgorithm,
};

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
/// Every algorithm a frame can run, by its name in the tables: the registry
/// and DMOD's X-Trans form.
fn documented() -> Vec<(String, &'static dyn DemosaicAlgorithm)> {
    let xtrans: (String, &'static dyn DemosaicAlgorithm) = ("dmod (X-Trans)".into(), &DMODX);
    REGISTRY
        .iter()
        .map(|a| (a.name().to_string(), *a))
        .chain([xtrans])
        .collect()
}
/// A number, or None for "—".
fn number(cell: &str) -> Option<usize> {
    (cell != "—").then(|| cell.trim_end_matches(" px").parse().unwrap())
}

#[test]
fn tiling_table_matches_every_descriptor() {
    let rows = table(
        &doc("src/performance/memory.md"),
        "| Algorithm | Halo on each side |",
    );
    let algorithms = documented();
    assert_eq!(rows.len(), algorithms.len());
    for (name, algorithm) in algorithms {
        let d = algorithm.descriptor();
        let row = rows
            .iter()
            .find(|row| row[0].eq_ignore_ascii_case(&name))
            .unwrap_or_else(|| panic!("src/performance/memory.md lacks {name}"));
        assert_eq!(number(&row[1]), d.halo, "{name} halo");
        assert_eq!(
            number(&row[2]),
            Some(d.scratch_bytes_per_pixel),
            "{name} scratch"
        );
        assert_eq!(
            number(&row[3]),
            d.device.map(|device| device.bytes_per_pixel),
            "{name} device bytes"
        );
    }
}

#[test]
fn architecture_halo_table_matches_every_descriptor() {
    let rows = table(
        &doc("src/internals/architecture.md"),
        "| Algorithm | Halo per side |",
    );
    let algorithms = documented();
    assert_eq!(rows.len(), algorithms.len());
    for (name, algorithm) in algorithms {
        let row = rows
            .iter()
            .find(|row| row[0] == name)
            .unwrap_or_else(|| panic!("src/internals/architecture.md lacks {name}"));
        assert_eq!(number(&row[1]), algorithm.descriptor().halo, "{name}");
    }
}
