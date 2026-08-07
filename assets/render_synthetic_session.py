"""Render a deterministic synthetic session with Blender."""

from __future__ import annotations

import os
import sys
import math

import bpy  # noqa: E402 (provided by Blender's Python)
import numpy as np  # noqa: E402
from mathutils import Matrix  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import heightfield as hf  # noqa: E402


# --------------------------------------------------------------------------
def _args():
    argv = sys.argv
    a = argv[argv.index("--") + 1:] if "--" in argv else []

    def opt(name, default=None):
        return a[a.index(name) + 1] if name in a else default

    res = ["128", "72"]
    if "--res" in a:
        i = a.index("--res")
        res = a[i + 1:i + 3]
    return {
        "artifacts": os.path.abspath(opt("--artifacts", "artifacts/synthetic-session")),
        "fixture": os.path.abspath(opt("--fixture", "crates/auga_bench/fixtures/synthetic_session")),
        "res_x": int(res[0]),
        "res_y": int(res[1]),
        "frames": int(opt("--frames", "3")),
    }


# --------------------------------------------------------------------------
def configure_exact_render(scene, res_x, res_y):
    """Force a deterministic, single-primary-ray-per-pixel data render."""
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.render.use_motion_blur = False
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    # Point pixel filter: each pixel sampled at its own centre, no area blur,
    # so Depth/Position/Normal are the exact primary-hit values of one ray.
    scene.render.filter_size = 0.01
    # Depth of field off (exact pinhole).
    if scene.camera and scene.camera.data:
        scene.camera.data.dof.use_dof = False

    vl = scene.view_layers[0]
    vl.use_pass_z = True
    vl.use_pass_normal = True
    if hasattr(vl, "use_pass_position"):
        vl.use_pass_position = True
    else:
        raise RuntimeError("this Blender lacks the Cycles Position pass (needs >= 3.0)")


def setup_compositor(scene, out_dir):
    """RenderLayers -> File Output: one OPEN_EXR (full float) per data pass.

 Blender 5.x compositor: a `CompositorNodeTree` assigned to
 `scene.compositing_node_group`; the File Output node exposes
 `file_output_items` (typed sockets) and `directory`/`file_name`.
 """
    ng = bpy.data.node_groups.new("SessionComp", "CompositorNodeTree")
    scene.compositing_node_group = ng
    rl = ng.nodes.new("CompositorNodeRLayers")

    fo = ng.nodes.new("CompositorNodeOutputFile")
    fo.directory = out_dir
    fo.file_name = ""
    # Blender 5.x compositor File Output writes OPEN_EXR_MULTILAYER only; each
    # linked item becomes a named layer in one full-float EXR per frame.
    fo.format.color_depth = "32"
    fo.format.exr_codec = "NONE"
    items = fo.file_output_items
    items.clear()
    specs = [("RGBA", "image", "Image"),
             ("FLOAT", "depth", "Depth"),
             ("VECTOR", "normal", "Normal"),
             ("VECTOR", "position", "Position")]
    for socket_type, name, src in specs:
        it = items.new(socket_type, name)
        if socket_type == "VECTOR":
            it.vector_socket_dimensions = 3
        ng.links.new(rl.outputs[src], fo.inputs[name])
    return fo


# --------------------------------------------------------------------------
def camera_intrinsics(scene, cam_obj, res_x, res_y):
    """Pinhole intrinsics (pixels) from the Blender camera + render settings.

 Blender sensor_fit AUTO fits `sensor_width` to the LARGER pixel dimension.
 Square pixels (pixel_aspect 1:1). Principal point at the image centre
 (shift_x/shift_y assumed 0). No lens distortion (pinhole).
 """
    cam = cam_obj.data
    assert cam.type == "PERSP", "only perspective pinhole cameras are modelled"
    assert cam.sensor_fit in ("AUTO", "HORIZONTAL", "VERTICAL")
    sensor_w = cam.sensor_width
    if cam.sensor_fit == "VERTICAL":
        f_px = cam.lens / cam.sensor_height * res_y
    else:  # AUTO/HORIZONTAL: on a landscape frame the width is the fit axis
        fit_px = max(res_x, res_y) if cam.sensor_fit == "AUTO" else res_x
        f_px = cam.lens / sensor_w * fit_px
    shift_x = getattr(cam, "shift_x", 0.0)
    shift_y = getattr(cam, "shift_y", 0.0)
    max_dim = max(res_x, res_y)
    cx = res_x / 2.0 - shift_x * max_dim
    cy = res_y / 2.0 + shift_y * max_dim
    return {
        "width": res_x,
        "height": res_y,
        "fx": f_px,
        "fy": f_px,
        "cx": cx,
        "cy": cy,
    }


def camera_extrinsics(cam_obj):
    """Pose<Sensor, World> as translation + (w,x,y,z) quaternion.

 Sensor (optical) frame convention matching the Rust side / generate.rs:
 +x right, +y DOWN, +z FORWARD along the optical axis. Blender's camera
 local frame is +x right, +y up, +z BACKWARD, so optical = blendercam
 rotated 180 deg about x (flip y and z): R_bcam_from_opt = diag(1,-1,-1).
 """
    mw = cam_obj.matrix_world
    r_world_from_bcam = mw.to_3x3().normalized()
    flip = Matrix(((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)))
    r_world_from_opt = r_world_from_bcam @ flip
    q = r_world_from_opt.to_quaternion()  # (w, x, y, z)
    t = mw.translation
    return {
        "translation": [t.x, t.y, t.z],
        "quaternion": [q.w, q.x, q.y, q.z],
    }


# --------------------------------------------------------------------------
def load_multilayer(path):
    """Read a Blender multilayer OPEN_EXR into pass arrays via OpenImageIO.

 Returns a dict {pass_name: (H, W, C) float32}. OIIO delivers rows
 top-to-bottom, so row index v increases downward — the standard image /
 intrinsics convention the Rust reprojection assumes. Passes arrive as
 named subimages: `image` (RGBA), `depth` (V), `normal`/`position` (XYZ).
 """
    import OpenImageIO as oiio

    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise RuntimeError(f"OpenImageIO could not open {path}")
    out = {}
    sub = 0
    while True:
        spec = inp.spec()
        name = spec.channelnames[0].split(".")[0]
        pix = inp.read_image(sub, 0, 0, spec.nchannels, oiio.FLOAT)
        out[name] = np.asarray(pix, dtype=np.float32).reshape(
            spec.height, spec.width, spec.nchannels
        )
        if not inp.seek_subimage(sub + 1, 0):
            break
        sub += 1
    inp.close()
    return out


def srgb_u8(linear_rgb):
    """Linear scene-referred RGB -> 8-bit sRGB (display), clamped."""
    a = np.clip(linear_rgb, 0.0, 1.0)
    lo = a <= 0.0031308
    out = np.where(lo, a * 12.92, 1.055 * np.power(np.maximum(a, 1e-12), 1 / 2.4) - 0.055)
    return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)


def write_bin(path, arr):
    with open(path, "wb") as f:
        f.write(arr.tobytes())


# --------------------------------------------------------------------------
def camera_path(cam_obj, n_frames):
    """A short deterministic dolly: n_frames camera poses, always re-aimed at
 the arena centre. Fixed, seed-free arithmetic -> reproducible."""
    base = np.array(cam_obj.location, dtype=np.float64)
    poses = []
    for i in range(n_frames):
        # Small lateral + height steps (metres); deterministic, no randomness.
        loc = base + np.array([0.6 * i, 0.25 * i, -0.15 * i])
        d = np.array([0.0, 0.0, 0.0]) - loc
        d = d / np.linalg.norm(d)
        yaw = math.atan2(d[1], d[0]) - math.pi / 2.0
        pitch = math.acos(max(-1.0, min(1.0, -d[2])))
        poses.append((tuple(loc), (pitch, 0.0, yaw)))
    return poses


def main():
    opts = _args()
    os.makedirs(opts["artifacts"], exist_ok=True)
    os.makedirs(opts["fixture"], exist_ok=True)
    res_x, res_y = opts["res_x"], opts["res_y"]
    n_frames = opts["frames"]

    scene = bpy.context.scene
    cam_obj = scene.camera
    assert cam_obj is not None, "arena.blend has no active scene camera"

    configure_exact_render(scene, res_x, res_y)
    exr_dir = os.path.join(opts["artifacts"], "exr")
    os.makedirs(exr_dir, exist_ok=True)
    fo = setup_compositor(scene, exr_dir)

    # Exact analytic DEM (the ground-truth heightfield the bed was displaced
    # from) — committed once, shared by every frame.
    hm = hf.heightmap("undisturbed")
    dem = hf.dem_from_heightmap(hm)  # (BED_RES_Y, BED_RES_X) f64, metres
    dem_path = os.path.join(opts["fixture"], "dem.f64")
    write_bin(dem_path, dem.astype("<f8"))
    with open(os.path.join(opts["fixture"], "dem.meta"), "w") as f:
        f.write(
            "# exact analytic DEM (heightfield.dem_from_heightmap, undisturbed)\n"
            f"rows {dem.shape[0]}\ncols {dem.shape[1]}\n"
            f"arena_x {hf.ARENA_X}\narena_y {hf.ARENA_Y}\n"
            f"dtype little-endian-f64 row-major\n"
        )

    poses = camera_path(cam_obj, n_frames)
    manifest = ["# synthetic-session fixture manifest",
                f"resolution {res_x} {res_y}",
                f"frames {n_frames}"]

    for fi, (loc, rot) in enumerate(poses):
        cam_obj.location = loc
        cam_obj.rotation_euler = rot
        bpy.context.view_layer.update()

        intr = camera_intrinsics(scene, cam_obj, res_x, res_y)
        extr = camera_extrinsics(cam_obj)

        # Deterministic per-slot filenames: Blender appends the frame number.
        scene.frame_set(fi)
        # Isolate this frame's outputs in their own subdir so the per-pass
        # filenames the OutputFile node picks are trivial to resolve by name.
        frame_dir = os.path.join(exr_dir, f"frame_{fi}")
        os.makedirs(frame_dir, exist_ok=True)
        fo.directory = frame_dir
        bpy.ops.render.render(write_still=True)

        import glob as _glob

        hits = sorted(_glob.glob(os.path.join(frame_dir, "*.exr")))
        if not hits:
            raise RuntimeError(f"no multilayer EXR written in {frame_dir}")
        passes = load_multilayer(hits[0])
        rgb = passes["image"][:, :, :3]
        depth = passes["depth"][:, :, 0]
        position = passes["position"][:, :, :3]

        # Validity: a primary ray that hit scene geometry. Cycles writes a huge
        # Z (~1e10) at background/sky pixels; the enclosed arena means most
        # pixels hit, but we mask honestly rather than read sky as range.
        valid = np.isfinite(depth) & (depth > 0.0) & (depth < 1.0e6)

        # Blender's Z pass is planar optical z-depth already (verified in Rust
        # against the Position pass to float precision). Store f32 metres; at
        # invalid pixels store 0.0 filler (the mask is authoritative).
        depth_out = np.where(valid, depth, 0.0).astype("<f4")
        pos_out = position.astype("<f4")
        rgb_out = srgb_u8(rgb)
        valid_out = valid.astype(np.uint8)

        # The Normal pass stays enabled (it costs nothing and is available in
        # the unversioned EXR) but is NOT committed: the pure-Rust loader never
        # reads normals, so a committed `frame_*.normal_f32` was dead weight.
        # The committed fixture is exactly what the
        # loader consumes — RGB, planar depth, Position, validity.
        write_bin(os.path.join(opts["fixture"], f"frame_{fi}.rgb_u8"), rgb_out)
        write_bin(os.path.join(opts["fixture"], f"frame_{fi}.depth_f32"), depth_out)
        write_bin(os.path.join(opts["fixture"], f"frame_{fi}.position_f32"), pos_out)
        write_bin(os.path.join(opts["fixture"], f"frame_{fi}.valid_u8"), valid_out)

        manifest.append(
            f"frame {fi} "
            f"fx {intr['fx']:.17g} fy {intr['fy']:.17g} "
            f"cx {intr['cx']:.17g} cy {intr['cy']:.17g} "
            f"tx {extr['translation'][0]:.17g} ty {extr['translation'][1]:.17g} "
            f"tz {extr['translation'][2]:.17g} "
            f"qw {extr['quaternion'][0]:.17g} qx {extr['quaternion'][1]:.17g} "
            f"qy {extr['quaternion'][2]:.17g} qz {extr['quaternion'][3]:.17g} "
            f"valid_px {int(valid.sum())}"
        )
        print(f"[render] frame {fi}: valid {int(valid.sum())}/{res_x*res_y} "
              f"depth[min={depth[valid].min():.4f} max={depth[valid].max():.4f}]")

    with open(os.path.join(opts["fixture"], "session.manifest"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print(f"[render] wrote fixture -> {opts['fixture']}")
    print(f"[render] large EXRs -> {exr_dir}")


if __name__ == "__main__":
    main()
