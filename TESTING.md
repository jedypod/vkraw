# Validation

All tests, synthetic DNG fixtures and reference oracles are committed.

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo check -p vkdemosaic --no-default-features --locked
cargo test --workspace --release --locked
```

Require a real Vulkan adapter and native OpenEXR validation:

```sh
VKDEMOSAIC_REQUIRE_VULKAN=1 VKDEMOSAIC_OPENEXR_PYTHON=python \
  cargo test --workspace --release --locked -- --test-threads=1
```

The configured Python needs OpenEXR 3.5.2 and NumPy 2.5.3. GPU checks include
all Bayer patterns, preserved photosites, signed HDR, flat/ramp/near-singular
guides, fine-line compensated float32 fitting, memory admission, workspace
reuse, fallback, tiling seams, paired arithmetic and on-device transfers.
ARI fixtures and the independent Python oracle cover the extended Sensors
2017 algorithm. Half/float EXR storage and all codecs remain tested.
