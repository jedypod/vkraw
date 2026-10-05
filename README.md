# vkdemosaic

Rust camera-raw development utility. The CPU baseline targets Linux, Windows,
and macOS; Vulkan and log JPEG XL are subsequent milestones.

Processing: decode/normalize -> interpolation transfer -> GDWI -> inverse
transfer -> white balance -> highlight reconstruction -> gamut -> half EXR.

Development proceeds through small, dependent draft pull requests. Branches and
PR records are retained; merging is left to the project owner. Package publishing
is disabled while licensing of the assembled implementation is reviewed. The
repository's existing license is preserved; upstream notices apply to their code.

Agent directions and supporting work live in `/work/dev/image/vkdemosaic/ai/`.
