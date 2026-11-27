# Changelog

## 0.1.0

First release.

- Record rigid-body motion from NatNet (OptiTrack Motive) into sessions, inspect them as HTML reports, and replay them deterministically: `auga run`, `auga inspect`, `auga replay`, `auga export`.
- Fuse metric depth frames into a sparse TSDF voxel map on the CPU or a GPU (wgpu), and derive elevation maps whose cells are `Observed`, `Stale` or `Unobserved`.
- Mask motion-tracked bodies out of the map with hull exclusion.
- Accept external depth frames and change hints over Zenoh (`auga.ext.depth/1`, `auga.ext.change/1`) and serve a live elevation map with `auga dem-live`.
- Publish recorded sessions to ROS 2 through Zenoh with `auga publish-replay`.
- Wand-pivot calibration and ground-truth capture for evaluation: `auga calibrate wand-pivot`, `auga capture ground-truth`. `auga config schema` lists every configuration field.
- `auga_core` builds for `wasm32-unknown-unknown` without default features.
