# External depth and change formats

Publish one little-endian record per Zenoh message under `auga/ext/depth/**` or `auga/ext/change/**`, for example `auga/ext/depth/provider/17`. Use the same producer timeline for both timestamps. Each record accepts up to 4096 bytes of UTF-8 provenance, such as a producer version or calibration ID.

## `auga.ext.depth/1`

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 8 bytes | ASCII magic `AUGADEP1` |
| 8 | `u32` | Version, `1` |
| 12 | `u32` | Camera serial |
| 16 | `u64` | Sequence number |
| 24 | `i64` | Capture timestamp, nanoseconds |
| 32 | two `u32` | Raster width, height |
| 40 | four `f64` | `fx`, `fy`, `cx`, `cy`, pixels |
| 72 | nine `f64` | `R_world_from_opt`, row-major |
| 144 | three `f64` | Optical camera centre `C`, metres |
| 168 | `f32` | Frame range standard deviation `sigma_m`, metres |
| 172 | `u32` | Provenance byte count `n` |
| 176 | `n` bytes | UTF-8 provenance |
| `176 + n` | `width × height` `f32` | Row-major axial depth, metres |

World axes follow Motive (Y up). Optical axes point right, down, and forward. Depth measures optical z. Multiply it by the pixel ray `((u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, 1)`, then transform with `p_world = R p_opt + C`. For OpenCV integer-centred intrinsics, add `0.5` to `cx` and `cy`.

- Width and height must be positive. Their product is at most `4096 × 4096`.
- The record must contain exactly `176 + n + 4 × width × height` bytes.
- Focal lengths and `sigma_m` must be finite and positive. The principal point and `C` must be finite. Rotation must be proper and orthonormal within `1e-4`.
- The receiver skips non-finite and non-positive depth samples.

## `auga.ext.change/1`

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 8 bytes | ASCII magic `AUGACHG1` |
| 8 | `u32` | Version, `1` |
| 12 | `u32` | Producer source identifier |
| 16 | `u64` | Sequence number |
| 24 | `i64` | Change timestamp on the depth timeline, nanoseconds |
| 32 | `u32` | Box count `m` |
| 36 | `u32` | Provenance byte count `n` |
| 40 | `n` bytes | UTF-8 provenance |
| `40 + n` | `m × 4` `f64` | Boxes `[x_min, x_max, z_min, z_max]`, metres |

Each box covers a horizontal footprint in Motive X/Z. Map columns use `(x, -z)`. Bounds must be finite and ordered. Send 0–65,536 boxes in exactly `40 + n + 32 × m` bytes.

A hint marks measured cells `Stale` and preserves their height and age. It creates no cells. A strictly later depth observation in the column clears the hint. An older first measurement may therefore appear stale. With `--change-reset`, that later observation also clears earlier TSDF evidence in the column.

## Transport and output

Each input queue holds 64 payloads by default and drops the oldest when full. Set `--queue` to 1–4096. Dropped change hints have no counter and can leave an affected cell marked `Observed`. Depth payloads can reach about 64 MiB. A lower Zenoh message limit applies first. Measured cells publish as `sensor_msgs/msg/PointCloud2` on `/auga/cloud`.
