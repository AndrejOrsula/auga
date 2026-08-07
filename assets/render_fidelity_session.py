"""Render a synthetic depth-fidelity fixture with Blender."""

from __future__ import annotations

import os
import sys

import bpy  # noqa: E402 (provided by Blender's Python)
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Reuse the exact-render plumbing verbatim (one source of truth for the
# deterministic render configuration, the compositor wiring and the EXR
# decode); only the camera rig and the committed pass set differ here.
import render_synthetic_session as rss  # noqa: E402


# Three slightly offset nadir viewpoints (metres). The lateral offsets
# decorrelate per-view pixel-association error so fusing all three averages it
# down, a standard three-view sampling rationale, scaled to this smaller
# imaged patch.
_NADIR_OFFSETS = [(0.0, 0.0), (-0.008, -0.006), (0.006, -0.008)]


def _args():
    argv = sys.argv
    a = argv[argv.index("--") + 1:] if "--" in argv else []

    def opt(name, default=None):
        return a[a.index(name) + 1] if name in a else default

    res = ["160", "160"]
    if "--res" in a:
        i = a.index("--res")
        res = a[i + 1:i + 3]
    return {
        "artifacts": os.path.abspath(
            opt("--artifacts", "artifacts/fidelity-session")),
        "fixture": os.path.abspath(
            opt("--fixture", "crates/auga_bench/fixtures/fidelity_session")),
        "res_x": int(res[0]),
        "res_y": int(res[1]),
        "frames": int(opt("--frames", "3")),
        "height": float(opt("--height", "2.0")),
        "lens": float(opt("--lens", "198.0")),
    }


def make_nadir_camera(scene, lens_mm):
    """A fresh perspective pinhole camera looking straight down (world −Z).

 Blender's camera local frame looks along −Z with +Y up; leaving
 `rotation_euler = (0, 0, 0)` therefore aims it at nadir. The
 `camera_extrinsics` helper then maps it to the optical frame the Rust side
 expects (R_world_from_opt = diag(1, −1, −1) = quaternion (0, 1, 0, 0)),
 which is precisely the analytic `NadirCamera` pose — no convention drift
 between this rendered fixture and the analytic reference.
 """
    cam_data = bpy.data.cameras.new("Cam_Nadir_Fidelity_data")
    cam_data.type = "PERSP"
    cam_data.lens = lens_mm
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "AUTO"
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.0
    obj = bpy.data.objects.new("Cam_Nadir_Fidelity", cam_data)
    obj.rotation_euler = (0.0, 0.0, 0.0)  # nadir: optical axis = world −Z
    bpy.context.collection.objects.link(obj)
    scene.camera = obj
    return obj


def main():
    opts = _args()
    os.makedirs(opts["fixture"], exist_ok=True)
    os.makedirs(opts["artifacts"], exist_ok=True)
    res_x, res_y = opts["res_x"], opts["res_y"]
    n_frames = opts["frames"]
    if n_frames > len(_NADIR_OFFSETS):
        raise RuntimeError(
            f"{n_frames} frames requested but only {len(_NADIR_OFFSETS)} "
            "nadir offsets are defined")

    scene = bpy.context.scene
    cam_obj = make_nadir_camera(scene, opts["lens"])

    rss.configure_exact_render(scene, res_x, res_y)
    exr_dir = os.path.join(opts["artifacts"], "exr")
    os.makedirs(exr_dir, exist_ok=True)
    fo = rss.setup_compositor(scene, exr_dir)

    manifest = ["# twin-fidelity fixture manifest",
                "# nadir rendered depth of the arena heightfield bed; analytic DEM truth",
                "# is fixtures/synthetic_session/dem.f64",
                f"resolution {res_x} {res_y}",
                f"frames {n_frames}"]

    for fi in range(n_frames):
        ox, oy = _NADIR_OFFSETS[fi]
        cam_obj.location = (ox, oy, opts["height"])
        cam_obj.rotation_euler = (0.0, 0.0, 0.0)
        bpy.context.view_layer.update()

        intr = rss.camera_intrinsics(scene, cam_obj, res_x, res_y)
        extr = rss.camera_extrinsics(cam_obj)

        scene.frame_set(fi)
        frame_dir = os.path.join(exr_dir, f"frame_{fi}")
        os.makedirs(frame_dir, exist_ok=True)
        fo.directory = frame_dir
        bpy.ops.render.render(write_still=True)

        import glob as _glob

        hits = sorted(_glob.glob(os.path.join(frame_dir, "*.exr")))
        if not hits:
            raise RuntimeError(f"no multilayer EXR written in {frame_dir}")
        passes = rss.load_multilayer(hits[0])
        depth = passes["depth"][:, :, 0]

        # A primary ray that hit scene geometry (Cycles writes a huge Z at the
        # background/sky). The enclosed nadir patch hits the bed everywhere.
        valid = np.isfinite(depth) & (depth > 0.0) & (depth < 1.0e6)
        depth_out = np.where(valid, depth, 0.0).astype("<f4")
        valid_out = valid.astype(np.uint8)

        # Committed pass set is intentionally lean: the fidelity measurement
        # needs only planar metric depth + validity + the camera model. RGB,
        # normals and the Position pass are NOT committed (they stay in the
        # unversioned EXR); the reprojection/surface checks live in the Rust tests.
        rss.write_bin(
            os.path.join(opts["fixture"], f"frame_{fi}.depth_f32"), depth_out)
        rss.write_bin(
            os.path.join(opts["fixture"], f"frame_{fi}.valid_u8"), valid_out)

        manifest.append(
            f"frame {fi} "
            f"fx {intr['fx']:.17g} fy {intr['fy']:.17g} "
            f"cx {intr['cx']:.17g} cy {intr['cy']:.17g} "
            f"tx {extr['translation'][0]:.17g} ty {extr['translation'][1]:.17g} "
            f"tz {extr['translation'][2]:.17g} "
            f"qw {extr['quaternion'][0]:.17g} qx {extr['quaternion'][1]:.17g} "
            f"qy {extr['quaternion'][2]:.17g} qz {extr['quaternion'][3]:.17g} "
            f"valid_px {int(valid.sum())}")
        d = depth[valid]
        print(f"[fidelity] frame {fi}: valid {int(valid.sum())}/{res_x*res_y} "
              f"depth[min={d.min():.5f} max={d.max():.5f}] "
              f"footprint~{opts['height']/intr['fx']*1e3:.3f} mm/px")

    with open(os.path.join(opts["fixture"], "session.manifest"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print(f"[fidelity] wrote fixture -> {opts['fixture']}")
    print(f"[fidelity] large EXRs -> {exr_dir}")


if __name__ == "__main__":
    main()
