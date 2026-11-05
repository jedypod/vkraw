# vkraw

Camera-native RAW development into EXR, with bounded overlapping frame processing.

## Language

**Frame**:
One sensor image developed and encoded as one output image.

**Frame resource plan**:
The memory allowances and encoder concurrency calculated for a frame from its
dimensions, processing options and configured limits. A plan describes resource
requirements; it does not reserve memory.
_Avoid_: Reservation, when referring to calculated requirements alone

**Admission reservation**:
The memory allowance charged for an admitted frame until its output completes or
the frame fails. It includes the frame's own storage and its requirement for the
shared processing workspace.
_Avoid_: Frame resource plan, when referring to a live charge

**Shared processing workspace**:
Processing storage shared by frames whose demosaic execution is serialized. Its
charge covers the largest active requirement or retained idle storage, rather
than a separate copy for each admitted frame.
_Avoid_: Per-frame storage, when referring to shared processing storage

**Processing allowance**:
The part of a frame's admission reservation available to demosaic processing after
the remaining pipeline overhead has been allowed for.
_Avoid_: Free memory, available memory, when referring to this frame-specific limit

**Encoder blocks**:
Concurrent EXR compression work whose storage is included in a frame's resource
plan. The selected concurrency is limited by the available workers and output
work, and automatic selection also considers the configured memory ceiling.

**Decoder demosaic**:
A clip's own decoder interpolating its mosaic, so the clip hands vkraw linear
camera RGB and vkraw's demosaic does not run. It is a decode layout requested
of the clip, not a demosaic algorithm; a clip that cannot honour it gives its
mosaic.
_Avoid_: Bypass demosaic, when the source was stored demosaiced

**Reduced decode**:
A decoder's RGB at half, quarter or eighth of the sensel resolution, decoded
straight from the bitstream. The frame is then a source of the reduced size.
_Avoid_: Downsample, proxy, when referring to the decode itself
