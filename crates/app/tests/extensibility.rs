//! A newly registered capability needs no front-end changes: it is offered,
//! described, validated, constructed and persisted generically.
use anyhow::Result;
use std::sync::Arc;
use vkraw_app::{
    persist,
    registry::Registries,
    schema::{self, Kind, Value},
    settings::Settings,
};
use vkraw_core::{
    algorithms,
    backend::{DemosaicAlgorithm, Descriptor, Setting, SettingKind, check_settings},
    color::gamut::Gamut,
    encoding::ExrCompression,
    highlight::{self, HighlightReconstruction, Method},
    image::{BayerImage, BayerPattern, Interpolation, Linear, RgbImage},
    transfer,
};

struct Nearest;
impl DemosaicAlgorithm for Nearest {
    fn name(&self) -> &'static str {
        "test-nearest"
    }
    fn descriptor(&self) -> Descriptor {
        // DWI's footprint, without a device implementation.
        Descriptor {
            device: None,
            ..algorithms::DWI.descriptor()
        }
    }
    fn run_cpu(&self, input: &BayerImage<Interpolation>) -> Result<RgbImage<Interpolation>> {
        algorithms::DWI.run_cpu(input)
    }
}
static NEAREST: Nearest = Nearest;

static STRENGTH: [Setting; 1] = [Setting {
    id: "strength",
    label: "Strength",
    help: "Test-only scale.",
    kind: SettingKind::Float {
        min: 0.,
        max: 2.,
        min_exclusive: false,
        log: false,
    },
    default: 1.,
    unit: "",
    slider: Some((0., 2.)),
}];
struct Scaled {
    strength: f64,
}
impl HighlightReconstruction for Scaled {
    fn name(&self) -> &'static str {
        "test-scaled"
    }
    fn settings(&self) -> &'static [Setting] {
        &STRENGTH
    }
    fn setting_values(&self) -> Vec<f64> {
        vec![self.strength]
    }
    fn configure(&self, values: &[f64]) -> Result<Method> {
        check_settings(&STRENGTH, values)?;
        Ok(Arc::new(Scaled {
            strength: values[0],
        }))
    }
    fn uses_clipping(&self) -> bool {
        false
    }
    fn apply(&self, _: &mut RgbImage<Linear>, _: [f32; 3]) -> Result<()> {
        Ok(())
    }
}
static SCALED: Scaled = Scaled { strength: 1. };

static ALGORITHMS: [&dyn DemosaicAlgorithm; 2] = [&algorithms::DWI, &NEAREST];
static HIGHLIGHTS: [&dyn HighlightReconstruction; 2] = [&highlight::OFF, &SCALED];
const TEST: Registries = Registries {
    algorithms: &ALGORITHMS,
    transfers: &transfer::REGISTRY,
    highlights: &HIGHLIGHTS,
    gamuts: Gamut::BUILTIN_NAMES,
    compressions: &ExrCompression::ALL,
};

#[test]
fn a_registered_algorithm_and_method_setting_flow_through_every_layer() {
    let descriptors = schema::descriptors(&TEST);
    let find = |id: &str| descriptors.iter().find(|d| d.id == id).unwrap();
    // Discovery and generic descriptions, with a label derived from the id.
    let Kind::Choice(algorithms) = &find("algorithm").kind else {
        panic!()
    };
    let nearest = algorithms.iter().find(|c| c.id == "test-nearest").unwrap();
    assert_eq!(nearest.label, "Test nearest");
    let strength = find("highlight.test-scaled.strength");
    assert!(matches!(strength.kind, Kind::Float { max: 2., .. }));
    assert_eq!(strength.default, Value::Float(1.));

    // Selection, validation and construction.
    let mut s = Settings::default();
    s.set(&TEST, "algorithm", Value::Choice("test-nearest".into()))
        .unwrap();
    s.set(&TEST, "highlight", Value::Choice("test-scaled".into()))
        .unwrap();
    s.set(&TEST, "highlight.test-scaled.strength", Value::Float(3.))
        .unwrap();
    let issues = s.resolve(&TEST).err().unwrap();
    assert_eq!(issues[0].field, "highlight.test-scaled.strength");
    s.set(&TEST, "highlight.test-scaled.strength", Value::Float(0.5))
        .unwrap();
    let effective = s.resolve(&TEST).unwrap();
    assert_eq!(effective.develop.algorithm.name(), "test-nearest");
    assert_eq!(effective.develop.highlight.name(), "test-scaled");
    assert_eq!(effective.develop.highlight.setting_values(), [0.5]);

    // Persistence.
    let text = persist::preset_text("test", &s).unwrap();
    let loaded = persist::parse_preset(&text, &TEST).unwrap();
    assert!(loaded.notes.is_empty(), "{:?}", loaded.notes);
    assert_eq!(loaded.value.1, s);
    // A build without the method reports it rather than substituting.
    let missing = persist::parse_preset(&text, &Registries::BUILTIN).unwrap();
    assert!(missing.notes.iter().any(|n| n.contains("test-nearest")));
    assert!(loaded.value.1.resolve(&Registries::BUILTIN).is_err());
    let _ = BayerPattern::ALL;
}
