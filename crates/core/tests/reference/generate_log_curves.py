"""Regenerate crates/core/tests/data/log-curves.csv from Jed Smith's mucolor
(/work/color/tools/ociogen/mucolor-main/mucolor.py, MIT).

Run from the repository root with mucolor on the path:

    PYTHONPATH=/work/color/tools/ociogen/mucolor-main python3 crates/core/tests/reference/generate_log_curves.py > crates/core/tests/data/log-curves.csv

Each row is a vkraw curve name, a scene-linear input and mucolor's encoded code value.
Inputs cover negatives, each curve's breaks and up to 2^12 times mid grey.
"""
import mucolor as m

CURVES = {
    'acescct': m.acescct,
    'acescc': m.acescc,
    'tlog': m.filmlight_tlog,
    'tloge': m.filmlight_tloge,
    'davinci-intermediate': m.davinci_intermediate,
    'logc3': m.arri_logc3,
    'logc4': m.arri_logc4,
    'slog3': m.sony_slog3,
    'log3g10': m.red_log3g10,
    'clog2': m.canon_clog2,
    'clog3': m.canon_clog3,
    'vlog': m.panasonic_vlog,
    'flog': m.fujifilm_flog,
    'flog2': m.fujifilm_flog2,
    'nlog': m.nikon_nlog,
    'dlog': m.dji_dlog,
    'bmd-film-gen5': m.blackmagic_film_gen5,
}
INPUTS = [-0.005, -0.001, 0.0, 1e-5, 0.0005, 0.001, 0.0026, 0.005, 0.0078, 0.0105, 0.0112, 0.0126,
          0.02, 0.05, 0.1, 0.18, 0.328, 0.5, 1.0, 2.0] + [0.18 * 2.0**e for e in range(2, 13)]

print('curve,linear,code')
for name, curve in CURVES.items():
    for x in INPUTS:
        print(f'{name},{x!r},{curve.encode(x)!r}')
