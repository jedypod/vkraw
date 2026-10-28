//! Named camera log colorspaces for movie export: a built-in gamut and a log curve.
use super::{curve::Curve, gamut::Gamut};
use anyhow::{Result, bail};

#[derive(Debug, PartialEq, Eq)]
pub struct Colorspace {
    pub id: &'static str,
    pub label: &'static str,
    /// A [`Gamut::BUILTIN_NAMES`] entry.
    pub gamut: &'static str,
    pub curve: Curve,
}

const fn space(
    id: &'static str,
    label: &'static str,
    gamut: &'static str,
    curve: Curve,
) -> Colorspace {
    Colorspace {
        id,
        label,
        gamut,
        curve,
    }
}

pub static COLORSPACES: [Colorspace; 19] = [
    space("acescct", "ACEScct", "acescg", Curve::AcesCct),
    space("acescc", "ACEScc", "acescg", Curve::AcesCc),
    space(
        "egamut-tlog",
        "FilmLight E-Gamut / T-Log",
        "egamut",
        Curve::TLog,
    ),
    space(
        "egamut2-tlog",
        "FilmLight E-Gamut 2 / T-Log",
        "egamut2",
        Curve::TLog,
    ),
    space(
        "egamut2-tloge",
        "FilmLight E-Gamut 2 / T-LogE",
        "egamut2",
        Curve::TLogE,
    ),
    space(
        "dwg-di",
        "DaVinci Wide Gamut / Intermediate",
        "dwg",
        Curve::DavinciIntermediate,
    ),
    space(
        "awg3-logc3",
        "ARRI Wide Gamut 3 / LogC3 (EI 800)",
        "awg3",
        Curve::LogC3,
    ),
    space(
        "awg4-logc4",
        "ARRI Wide Gamut 4 / LogC4",
        "awg4",
        Curve::LogC4,
    ),
    space(
        "sgamut3-slog3",
        "Sony S-Gamut3 / S-Log3",
        "sgamut3",
        Curve::SLog3,
    ),
    space(
        "sgamut3cine-slog3",
        "Sony S-Gamut3.Cine / S-Log3",
        "sgamut3cine",
        Curve::SLog3,
    ),
    space(
        "rwg-log3g10",
        "RED Wide Gamut RGB / Log3G10",
        "rwg",
        Curve::Log3G10,
    ),
    space(
        "cgamut-clog2",
        "Canon Cinema Gamut / C-Log2",
        "cgamut",
        Curve::CLog2,
    ),
    space(
        "cgamut-clog3",
        "Canon Cinema Gamut / C-Log3",
        "cgamut",
        Curve::CLog3,
    ),
    space(
        "vgamut-vlog",
        "Panasonic V-Gamut / V-Log",
        "vgamut",
        Curve::VLog,
    ),
    // F-Gamut is Rec.2020.
    space(
        "fgamut-flog",
        "Fujifilm F-Gamut / F-Log",
        "rec2020",
        Curve::FLog,
    ),
    space(
        "fgamut-flog2",
        "Fujifilm F-Gamut / F-Log2",
        "rec2020",
        Curve::FLog2,
    ),
    space(
        "rec2020-nlog",
        "Nikon Rec.2020 / N-Log",
        "rec2020",
        Curve::NLog,
    ),
    space("dgamut-dlog", "DJI D-Gamut / D-Log", "dgamut", Curve::DLog),
    space(
        "bmdwg5-film5",
        "Blackmagic Wide Gamut / Film Gen 5",
        "bmdwg5",
        Curve::BmdFilm5,
    ),
];

impl Colorspace {
    pub fn by_id(id: &str) -> Result<&'static Self> {
        match COLORSPACES.iter().find(|c| c.id == id) {
            Some(space) => Ok(space),
            None => bail!(
                "unknown colorspace {id}; expected one of {}",
                COLORSPACES
                    .iter()
                    .map(|c| c.id)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        }
    }
    pub fn gamut(&self) -> Gamut {
        Gamut::builtin(self.gamut).expect("registered colorspaces name built-in gamuts")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn every_colorspace_resolves_and_ids_are_unique() {
        for (i, space) in COLORSPACES.iter().enumerate() {
            assert_eq!(Colorspace::by_id(space.id).unwrap(), space);
            assert!(
                COLORSPACES[..i]
                    .iter()
                    .all(|c| c.id != space.id && c.label != space.label)
            );
            space.gamut();
        }
        assert!(Colorspace::by_id("srgb").is_err());
    }
    #[test]
    fn gamut_primaries_match_mucolor() {
        // (rx, ry, gx, gy, bx, by, wx, wy) from mucolor.
        for (id, expected) in [
            (
                "ap0",
                [0.7347, 0.2653, 0.0, 1.0, 0.0001, -0.077, 0.32168, 0.33767],
            ),
            (
                "egamut",
                [0.8, 0.3177, 0.18, 0.9, 0.065, -0.0805, 0.3127, 0.329],
            ),
            (
                "sgamut3",
                [0.73, 0.28, 0.14, 0.855, 0.1, -0.05, 0.3127, 0.329],
            ),
            (
                "sgamut3cine",
                [0.766, 0.275, 0.225, 0.8, 0.089, -0.087, 0.3127, 0.329],
            ),
            (
                "rwg",
                [
                    0.780308, 0.304253, 0.121595, 1.493994, 0.095612, -0.084589, 0.3127, 0.329,
                ],
            ),
            (
                "cgamut",
                [0.74, 0.27, 0.17, 1.14, 0.08, -0.1, 0.3127, 0.329],
            ),
            (
                "vgamut",
                [0.73, 0.28, 0.165, 0.84, 0.1, -0.03, 0.3127, 0.329],
            ),
            (
                "dgamut",
                [0.71, 0.31, 0.21, 0.88, 0.09, -0.08, 0.3127, 0.329],
            ),
            (
                "bmdwg5",
                [
                    0.7177215, 0.3171181, 0.228041, 0.861569, 0.1005841, -0.0820452, 0.3127170,
                    0.3290312,
                ],
            ),
        ] {
            let actual = Gamut::builtin(id).unwrap().chromaticities().unwrap();
            assert_eq!(actual, expected, "{id}");
        }
    }
}
