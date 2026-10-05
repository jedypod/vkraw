# Attribution and licensing

The initial repository's MIT LICENSE is preserved. Final project licensing is
deferred, and all workspace packages disable publishing. The ART-derived module
has its own GPL-3.0-or-later notice; the assembled program includes that code.

- DWI interpolation (equations 1–13, `post=0`) and GDWI are ported from Jed Smith's demosaic-rs `gdwi.rs`, `mdwi_gf.rs`, and
  `dwi.rs`. Green follows Wang & Jeon (2015), DOI 10.1109/LSP.2015.2458934;
  chroma follows Lu & Tan (2003), DOI 10.1109/TIP.2003.816004. Reference parity
  uses the linear demosaic transfer. The default sRGB wrapper changes the result.
- Highlight Blend is adapted from ART commit
  `d00e12ff8e873939cfa14885294d75bf5f681bda`, `rtengine/rawimagesource.cc`,
  `HLRecovery_blend`, derived from dcraw. The source copyright and GPL notice are
  retained in the module and [license text](licenses/ART-GPL-3.0.txt).
- Robertson isotemperature data was cross-checked against
  [Colour's reference](https://colour.readthedocs.io/en/develop/_modules/colour/temperature/robertson1968.html).
  Copyright 2013 Colour Developers, BSD-3-Clause. Data originates in Robertson
  (1968), as tabulated by Wyszecki & Stiles (2000), table 1(3.11).
- rawler v0.8.0 is LGPL-2.1; exr 1.74.2 is BSD-3-Clause. See the locked upstream
  packages for their license notices and full dependency attribution.

Color references: [DNG specification](https://helpx.adobe.com/camera-raw/desktop/dng-and-file-formats/digital-negative.html),
[ARRI color documentation](https://www.arri.com/en/learn-help/learn-help-camera-system/image-science/color-faq),
[ACEScg](https://docs.acescentral.com/encodings/acescg/),
[extended sRGB](https://www.w3.org/TR/css-color-4/#color-conversion-code).
