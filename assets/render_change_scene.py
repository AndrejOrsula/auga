"""Render synthetic change-detection fixtures with Blender."""

from __future__ import annotations

import glob
import hashlib
import os
import sys

import bpy  # noqa: E402 (provided by Blender's Python)
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Reuse the machinery verbatim (single source of truth for the bed
# model, the deterministic render configuration, the compositor wiring, the EXR
# decode and the camera-model conventions). None of those files is modified.
import heightfield as hf  # noqa: E402
import render_synthetic_session as rss  # noqa: E402

# Camera stations (world-frame metres).
# `bed`: nadir over a BED-ONLY patch. `arena.blend` also carries a METALLIC
# (specular) rover near (-1.5, +0.8) -- `Rover_Proxy` plus four `Rover_Wheel_*`,
# all `Rover_Mat`; a specular highlight does not transform affinely under an
# illumination change and it clips the 8-bit encode, so keeping it in frame
# confounds the terrain-only illumination comparison. Offset the station to
# (+0.6, -0.6): the imaged footprint is x in [-0.9, +2.1], y in [-1.725, +0.525]
# at z = 0, entirely bed. The rover parts nearest that footprint are the wheels
# (world x up to -0.896, y from +0.505, spanning z in [0, 0.32]), and the
# footprint SHRINKS with height -- half-extents (2.5 - z)/2.5 * (1.5, 1.125) --
# so at z = 0.32 it is only x >= -0.708, y <= +0.381 and no part of the rover is
# in frame at any height it occupies. The `bed` reference has 0 clipped pixels,
# which is the measured corroboration.
#
# `rover`: the SAME optics at (0.00, 0.00), which brings `Rover_Pose` into the
# top-left of frame (footprint x in [-1.5, +1.5], y in [-1.125, +1.125]). This
# is not a "better" framing -- it is the counterfactual that MEASURES how far
# the bed-only gain result is scene-conditional.
CAM_STATION = {
    "bed": (0.60, -0.60),
    "rover": (0.00, 0.00),
}

# The specular body is defined by its MATERIAL, not by its elevation. Every
# mesh carrying `Rover_Mat` (metallic 0.7) is the scene content whose shading
# does not follow a global affine intensity law: `Rover_Proxy` AND the four
# `Rover_Wheel_*` meshes. The material is tagged with `pass_index` and read back
# through the Cycles **Material Index** pass of the reference frame, so the mask
# is renderer-derived (the detector never sees IndexMA -> not circular) and it
# covers the metal exactly rather than the part of it above some height.
SPECULAR_MATERIAL_NAME = "Rover_Mat"
SPECULAR_MASK_PASS_INDEX = 1
# IndexMA is averaged over the pixel's samples like any other pass, so a
# silhouette pixel can land between 0 and 1. "Predominantly the metal" is the
# decision, stated as a constant rather than buried in the expression.
SPECULAR_MASK_COVERAGE = 0.5
# The EMPTY that PLACES the rover. It carries no material and no geometry of its
# own -- `specular_pose_*` in the manifest is its transform, nothing more.
ROVER_POSE_NAME = "Rover_Pose"

# Deformation ground truth (world-frame metres).
# Deliberately OFF-CENTRE (+0.70, -0.60 from the optical axis, i.e. 47 % / 53 %
# of the half-footprint) so a detector that always returns "the middle of the
# image" scores badly on the localisation measure.
CRATER_CX = 1.30
CRATER_CY = -1.20
CRATER_R = 0.25

# Baseline light state.
LIGHT_NAME = "Spot_600W"
LIGHT_BASE_ENERGY = 600.0

# Frame matrix.
# (name, crater amplitude [m], light energy scale, light dx [m], camera dx/dy)
# Frames 0..4 are the main states and camera-moved case; 5..17 sweep
# deformation, illumination, and camera offset.
FRAMES = [
    # Main states.
    ("reference",       0.000, 1.00, 0.00, (0.00, 0.00)),
    ("deform",          0.020, 1.00, 0.00, (0.00, 0.00)),
    ("illum_dim",       0.000, 0.50, 0.00, (0.00, 0.00)),
    ("deform_and_dim",  0.020, 0.50, 0.00, (0.00, 0.00)),
    # Camera-moved control.
    ("camera_moved",    0.000, 1.00, 0.00, (0.20, 0.12)),
    # Sweep A: deformation amplitude, fixed light.
    ("amp_0001",        0.001, 1.00, 0.00, (0.00, 0.00)),
    ("amp_0025",        0.0025, 1.00, 0.00, (0.00, 0.00)),
    ("amp_0050",        0.005, 1.00, 0.00, (0.00, 0.00)),
    ("amp_0100",        0.010, 1.00, 0.00, (0.00, 0.00)),
    ("amp_0400",        0.040, 1.00, 0.00, (0.00, 0.00)),
    # Sweep B: illumination gain, fixed geometry.
    ("gain_090",        0.000, 0.90, 0.00, (0.00, 0.00)),
    ("gain_075",        0.000, 0.75, 0.00, (0.00, 0.00)),
    ("gain_025",        0.000, 0.25, 0.00, (0.00, 0.00)),
    ("gain_010",        0.000, 0.10, 0.00, (0.00, 0.00)),
    # -- sweep C: illumination geometry (the light moves) at fixed geometry
    ("move_005",        0.000, 1.00, 0.05, (0.00, 0.00)),
    ("move_020",        0.000, 1.00, 0.20, (0.00, 0.00)),
    ("move_060",        0.000, 1.00, 0.60, (0.00, 0.00)),
    ("move_180",        0.000, 1.00, 1.80, (0.00, 0.00)),
    # Camera displacement at fixed scene geometry.
    ("cam_005",         0.000, 1.00, 0.00, (0.05, 0.03)),
    ("cam_050",         0.000, 1.00, 0.00, (0.50, 0.30)),
]

# Rover-in-frame group.
# Sweep B and nothing else, at the centred station. Geometry is IDENTICAL in
# every frame (amplitude 0, light dx 0, camera dx/dy 0): the only thing that
# changes is the spot's energy, so every region the detector reports here is a
# false positive by construction and no ground-truth deformation is involved.
# Frame names match the `bed` group; `illum_dim` is the 0.50 gain case.
ROVER_FRAMES = [
    ("reference",       0.000, 1.00, 0.00, (0.00, 0.00)),
    ("gain_090",        0.000, 0.90, 0.00, (0.00, 0.00)),
    ("gain_075",        0.000, 0.75, 0.00, (0.00, 0.00)),
    ("illum_dim",       0.000, 0.50, 0.00, (0.00, 0.00)),
    ("gain_025",        0.000, 0.25, 0.00, (0.00, 0.00)),
    ("gain_010",        0.000, 0.10, 0.00, (0.00, 0.00)),
]

GROUP_FRAMES = {"bed": FRAMES, "rover": ROVER_FRAMES}


def _args():
    argv = sys.argv
    a = argv[argv.index("--") + 1:] if "--" in argv else []

    def opt(name, default=None):
        return a[a.index(name) + 1] if name in a else default

    res = ["192", "144"]
    if "--res" in a:
        i = a.index("--res")
        res = a[i + 1:i + 3]
    group = opt("--group", "bed")
    if group not in GROUP_FRAMES:
        raise SystemExit(f"--group must be one of {sorted(GROUP_FRAMES)}, got {group!r}")
    return {
        "group": group,
        "artifacts": os.path.abspath(
            opt("--artifacts", "artifacts/change-scene")),
        "fixture": os.path.abspath(
            opt("--fixture", "crates/auga_fusion/fixtures/change_scene")),
        "res_x": int(res[0]),
        "res_y": int(res[1]),
        "height": float(opt("--height", "2.5")),
        "lens": float(opt("--lens", "30.0")),
        "samples": int(opt("--samples", "1024")),
        "gain": float(opt("--gain", "12.0")),
        "threads": int(opt("--threads", "8")),
        "only": opt("--only"),   # comma-separated frame names, for probing
    }


def crater_heightmap(amplitude_m: float):
    """`undisturbed` bed + a raised-cosine crater of known world footprint.

 Returns `(heightmap in [0,1], peak clip error [m])`. The clip error is
 reported so a silently clamped (i.e. not-actually-applied) deformation can
 never masquerade as a measured one.
 """
    base = hf.heightmap("undisturbed")
    if amplitude_m == 0.0:
        return base, 0.0
    # Bed grid -> world. `author_arena.build_terrain_bed` scales a unit grid by
    # (ARENA_X, ARENA_Y) about the origin and uses UV texture coords, so
    # u in [0,1] maps to x in [-ARENA_X/2, +ARENA_X/2] and v likewise in y.
    u = np.linspace(0.0, 1.0, hf.BED_RES_X, dtype=np.float64)
    v = np.linspace(0.0, 1.0, hf.BED_RES_Y, dtype=np.float64)
    xs = u * hf.ARENA_X - hf.ARENA_X / 2.0
    ys = v * hf.ARENA_Y - hf.ARENA_Y / 2.0
    xx, yy = np.meshgrid(xs, ys)
    r = np.hypot(xx - CRATER_CX, yy - CRATER_CY)
    prof = np.where(r <= CRATER_R, 0.5 * (1.0 + np.cos(np.pi * r / CRATER_R)), 0.0)
    dz = -amplitude_m * prof                     # a pit: material removed
    raw = base + dz / hf.DISPLACE_STRENGTH
    out = np.clip(raw, 0.0, 1.0)
    clip_err = float(np.max(np.abs(raw - out)) * hf.DISPLACE_STRENGTH)
    return out, clip_err


def apply_heightmap(hm):
    """Overwrite packed heightmap pixels and reevaluate the displacement modifier."""
    img = bpy.data.images.get(hf.HEIGHTMAP_IMAGE_NAME)
    if img is None:
        raise RuntimeError("arena_heightfield image not found in .blend")
    flat = hm.astype(np.float32).ravel()
    rgba = np.empty((flat.size, 4), dtype=np.float32)
    rgba[:, 0] = rgba[:, 1] = rgba[:, 2] = flat
    rgba[:, 3] = 1.0
    img.pixels.foreach_set(rgba.ravel())
    img.update()
    img.pack()
    bpy.data.objects[hf.BED_OBJECT_NAME].update_tag()
    bpy.context.view_layer.update()


def make_nadir_camera(scene, lens_mm):
    """A fixed perspective pinhole camera looking straight down (world -Z).

 Blender's camera local frame looks along -Z with +Y up, so
 `rotation_euler = 0` aims it at nadir; `rss.camera_extrinsics` then maps it
 to the optical frame the Rust side expects (R_world_from_opt =
 diag(1,-1,-1), quaternion (w,x,y,z) = (0,1,0,0)).
 """
    cam_data = bpy.data.cameras.new("Cam_Nadir_Change_data")
    cam_data.type = "PERSP"
    cam_data.lens = lens_mm
    cam_data.sensor_width = 36.0
    cam_data.sensor_fit = "AUTO"
    cam_data.shift_x = 0.0
    cam_data.shift_y = 0.0
    obj = bpy.data.objects.new("Cam_Nadir_Change", cam_data)
    obj.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.collection.objects.link(obj)
    scene.camera = obj
    return obj


def configure_noise_free_render(scene, samples, threads):
    """Raise `configure_exact_render`'s 1 spp to a variance-free direct render.

 The data passes (Depth/Position) are exact at 1 spp, but the change-detection
 fixture needs the **Combined** pass, which at 1 spp carries Monte-Carlo noise that a
 temporal differencer would read as change. Three changes make the shading
 deterministic *and* essentially noise-free without touching the committed scene file:
 * `shadow_soft_size = 0` -- the spot becomes a delta light (hard shadows),
 which is also the better sun-sim analogue;
 * adaptive sampling OFF and a fixed thread count -- the per-pixel sample
 count and accumulation order do not depend on the machine's load;
 * `samples` raised so residual indirect-bounce variance sits far below one
 8-bit level (verified).
 """
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.seed = 0
    scene.render.threads_mode = "FIXED"
    scene.render.threads = threads
    light = bpy.data.objects.get(LIGHT_NAME)
    if light is None:
        raise RuntimeError(f"{LIGHT_NAME} not found in .blend")
    light.data.shadow_soft_size = 0.0
    return light


def tag_specular_material(scene):
    """Tag `Rover_Mat` for the Material Index pass and return what it is.

 Returns `(material, metallic, roughness, [object names carrying it])`. The
 metallic/roughness values are READ FROM THE MATERIAL's Principled BSDF --
 the manifest must not restate hand-copied literals, and the objects the
 material actually lives on are enumerated rather than attributed to the
 `Rover_Pose` EMPTY, which has no material at all.
 """
    mat = bpy.data.materials.get(SPECULAR_MATERIAL_NAME)
    if mat is None or mat.node_tree is None:
        raise RuntimeError(f"{SPECULAR_MATERIAL_NAME} (node-based) not found in .blend")
    bsdf = next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        raise RuntimeError(f"{SPECULAR_MATERIAL_NAME} has no Principled BSDF to read")
    metallic = float(bsdf.inputs["Metallic"].default_value)
    roughness = float(bsdf.inputs["Roughness"].default_value)

    mat.pass_index = SPECULAR_MASK_PASS_INDEX
    holders = sorted(
        o.name for o in bpy.data.objects
        if o.type == "MESH" and any(m is mat for m in o.data.materials)
    )
    if not holders:
        raise RuntimeError(f"no mesh carries {SPECULAR_MATERIAL_NAME}")
    scene.view_layers[0].use_pass_material_index = True
    return mat, metallic, roughness, holders


def add_material_index_output(scene, fo):
    """Route the RenderLayers `IndexMA` socket into the existing File Output.

 `rss.setup_compositor` owns the node group; this adds one typed item and link for the
 `rover` group only; the `bed` render is unchanged.
 """
    ng = scene.compositing_node_group
    rl = next(n for n in ng.nodes if n.bl_idname == "CompositorNodeRLayers")
    fo.file_output_items.new("FLOAT", "material_index")
    ng.links.new(rl.outputs["Material Index"], fo.inputs["material_index"])


def mono8(linear_rgb, gain):
    """Linear scene-referred RGB -> fixed-gain 8-bit sRGB luminance (Mono8).

 Rec.709 luminance, one constant gain for every frame, no auto-exposure --
 a dimmed scene really does come back darker, so the illumination test is
 not vacuous.
 """
    y = (0.2126 * linear_rgb[:, :, 0]
         + 0.7152 * linear_rgb[:, :, 1]
         + 0.0722 * linear_rgb[:, :, 2])
    return rss.srgb_u8(np.clip(y * gain, 0.0, 1.0))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def render_frame(scene, cam_obj, light, fo, opts, exr_dir, fi, spec):
    name, amp, lscale, ldx, (cdx, cdy) = spec
    cam_base_x, cam_base_y = CAM_STATION[opts["group"]]

    hm, clip_err = crater_heightmap(amp)
    apply_heightmap(hm)

    light.data.energy = LIGHT_BASE_ENERGY * lscale
    light.location = (3.5 + ldx, -3.0, 5.5)

    cam_obj.location = (cam_base_x + cdx, cam_base_y + cdy, opts["height"])
    cam_obj.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.view_layer.update()

    intr = rss.camera_intrinsics(scene, cam_obj, opts["res_x"], opts["res_y"])
    extr = rss.camera_extrinsics(cam_obj)

    scene.frame_set(fi)
    frame_dir = os.path.join(exr_dir, f"frame_{fi}")
    os.makedirs(frame_dir, exist_ok=True)
    for stale in glob.glob(os.path.join(frame_dir, "*.exr")):
        os.remove(stale)
    fo.directory = frame_dir
    bpy.ops.render.render(write_still=True)

    hits = sorted(glob.glob(os.path.join(frame_dir, "*.exr")))
    if not hits:
        raise RuntimeError(f"no multilayer EXR written in {frame_dir}")
    passes = rss.load_multilayer(hits[0])
    return {
        "name": name,
        "amp": amp,
        "lscale": lscale,
        "ldx": ldx,
        "cam": (cdx, cdy),
        "clip_err": clip_err,
        "intr": intr,
        "extr": extr,
        "mono": mono8(passes["image"][:, :, :3], opts["gain"]),
        "position": passes["position"][:, :, :3],
        "depth": passes["depth"][:, :, 0],
        "material_index": (passes["material_index"][:, :, 0]
                           if "material_index" in passes else None),
    }


def main():
    opts = _args()
    os.makedirs(opts["fixture"], exist_ok=True)
    os.makedirs(opts["artifacts"], exist_ok=True)
    res_x, res_y = opts["res_x"], opts["res_y"]

    group = opts["group"]
    wanted = None
    if opts["only"]:
        wanted = set(opts["only"].split(","))
    frames = [(i, s) for i, s in enumerate(GROUP_FRAMES[group])
              if wanted is None or s[0] in wanted]

    scene = bpy.context.scene
    cam_obj = make_nadir_camera(scene, opts["lens"])
    rss.configure_exact_render(scene, res_x, res_y)
    exr_dir = os.path.join(opts["artifacts"], "exr")
    os.makedirs(exr_dir, exist_ok=True)
    # `bpy.ops.render.render(write_still=True)` also writes the *render result*
    # to `scene.render.filepath`, which defaults to `/tmp/` -- i.e. every frame
    # silently clobbered `/tmp/Untitled.png`. Point it at the artifacts tree so
    # the script has no side effect outside its own output directories. The
    # committed fixture comes from the compositor's EXRs, never from this file.
    scene.render.filepath = os.path.join(opts["artifacts"], "render_still", "still_")
    specular = None
    if group == "rover":
        # Enable the pass BEFORE the compositor is built: the RenderLayers node
        # only exposes `IndexMA` once the view layer asks for it.
        specular = tag_specular_material(scene)
    fo = rss.setup_compositor(scene, exr_dir)
    if group == "rover":
        add_material_index_output(scene, fo)
    light = configure_noise_free_render(scene, opts["samples"], opts["threads"])

    rendered = []
    for fi, spec in frames:
        r = render_frame(scene, cam_obj, light, fo, opts, exr_dir, fi, spec)
        r["index"] = fi
        rendered.append(r)
        m = r["mono"]
        print(f"[change] frame {fi} {r['name']}: mono8 mean={m.mean():.2f} "
              f"std={m.std():.2f} min={m.min()} max={m.max()} "
              f"clip_err={r['clip_err']:.2e} m")

    # Both groups derive their mask from a Cycles data pass of the REFERENCE
    # frame, so neither is circular (the detector sees only the mono plane).
    # `bed`: truth = the crater disc, from the Position pass (the primary
    # ray's world hit point) — the deformation to be localised.
    # `rover`: specular = every pixel showing `Rover_Mat`, from the Material
    # Index pass — the scene content whose shading does not follow
    # the global affine intensity law. There IS no deformation in
    # that group; every reported region is a false positive and this
    # mask is what the "off the metal" fraction is measured against.
    ref = next((r for r in rendered if r["name"] == "reference"), None)
    mask_px = -1
    if ref is not None:
        finite = np.isfinite(ref["depth"]) & (ref["depth"] < 1.0e6)
        if group == "rover":
            mi = ref["material_index"]
            if mi is None:
                raise RuntimeError("the rover group needs the Material Index pass")
            on = np.isfinite(mi) & (
                np.abs(mi - SPECULAR_MASK_PASS_INDEX) < 1.0 - SPECULAR_MASK_COVERAGE)
            mask = (finite & on).astype(np.uint8)
            mask_name = "specular.mask_u8"
            what = (f"showing {SPECULAR_MATERIAL_NAME} "
                    f"(IndexMA == {SPECULAR_MASK_PASS_INDEX}, the specular body)")
        else:
            pos = ref["position"]
            rr = np.hypot(pos[:, :, 0] - CRATER_CX, pos[:, :, 1] - CRATER_CY)
            mask = (finite & np.isfinite(rr) & (rr <= CRATER_R)).astype(np.uint8)
            mask_name = "truth.mask_u8"
            what = f"inside the crater disc (r <= {CRATER_R} m)"
        mask_px = int(mask.sum())
        rss.write_bin(os.path.join(opts["fixture"], mask_name), mask)
        print(f"[change] {mask_name}: {mask_px}/{res_x * res_y} px {what}")

    header = {
        "bed": [
            "# change-scene fixture manifest",
            "# Fixed nadir camera over the synthetic arena bed; a known raised-cosine",
            "# crater and two independent illumination perturbation axes.",
            "# Produced by assets/render_change_scene.py -- see that file's",
            "# docstring for the exact render command.",
        ],
        "rover": [
            "# change-scene fixture manifest -- group `rover`",
            "# The SAME pure-gain illumination sweep as the `bed` group's sweep B,",
            "# re-rendered from a centred station so the metallic rover",
            "# (`Rover_Proxy` + four `Rover_Wheel_*`, all `Rover_Mat`) enters frame.",
            "# Geometry is identical in every frame: no deformation,",
            "# no light translation, no camera motion. Every region the detector",
            "# reports over this group is therefore a false positive, and its",
            "# measured area is the scene-content axis of the operating envelope.",
            "# Produced by assets/render_change_scene.py -- see that file's",
            "# docstring for the exact render command.",
        ],
    }[group]

    lines = header + [
        f"blender {bpy.app.version_string}",
        f"blender_build_hash {bpy.app.build_hash.decode() if isinstance(bpy.app.build_hash, bytes) else bpy.app.build_hash}",
        "blend_asset assets/arena.blend",
        f"blend_sha256 {sha256_file(bpy.data.filepath)}" if bpy.data.filepath else "blend_sha256 unknown",
        f"resolution {res_x} {res_y}",
        "plane_format mono8",
        "plane_order row_major_top_down",
        f"imager_gain {opts['gain']:.17g}",
        "imager_transform rec709_luminance_then_srgb_encode_no_autoexposure",
        f"cycles_samples {opts['samples']}",
        "cycles_seed 0",
        "cycles_device CPU",
        f"cycles_threads {opts['threads']}",
        "cycles_adaptive_sampling off",
        "cycles_denoising off",
        "pixel_filter_size 0.01",
        "light_shadow_soft_size 0",
        f"camera_height {opts['height']:.17g}",
        f"camera_lens_mm {opts['lens']:.17g}",
        "camera_sensor_width_mm 36",
        f"bed arena_x {hf.ARENA_X:.17g} arena_y {hf.ARENA_Y:.17g} "
        f"res_x {hf.BED_RES_X} res_y {hf.BED_RES_Y} "
        f"displace_strength {hf.DISPLACE_STRENGTH:.17g} "
        f"displace_midlevel {hf.DISPLACE_MIDLEVEL:.17g}",
        "deform_shape raised_cosine_pit",
        f"deform_center_x {CRATER_CX:.17g} deform_center_y {CRATER_CY:.17g} "
        f"deform_radius {CRATER_R:.17g}",
        f"light_base x 3.5 y -3 z 5.5 energy {LIGHT_BASE_ENERGY:.17g}",
    ]

    if group == "rover":
        pose = bpy.data.objects.get(ROVER_POSE_NAME)
        loc = tuple(pose.location) if pose is not None else (float("nan"),) * 3
        _, metallic, roughness, holders = specular
        lines += [
            "group rover",
            "station_note centred_so_the_rover_is_in_frame",
            # `Rover_Pose` is an EMPTY: it places the rover and carries no
            # material. The material lives on the meshes below, and its
            # metallic/roughness are READ from its Principled BSDF, not typed
            # in here.
            f"specular_placement_empty {ROVER_POSE_NAME}",
            f"specular_pose_x {loc[0]:.17g} specular_pose_y {loc[1]:.17g} "
            f"specular_pose_z {loc[2]:.17g}",
            f"specular_material {SPECULAR_MATERIAL_NAME} "
            f"metallic {metallic:.17g} roughness {roughness:.17g}",
            f"specular_material_objects {','.join(holders)}",
            f"specular_mask_source cycles_material_index_pass "
            f"pass_index {SPECULAR_MASK_PASS_INDEX} "
            f"coverage_min {SPECULAR_MASK_COVERAGE:.17g}",
            f"specular_mask specular.mask_u8 pixels {mask_px} "
            f"sha256 {sha256_file(os.path.join(opts['fixture'], 'specular.mask_u8'))}"
            if ref is not None else "specular_mask absent",
        ]
    else:
        lines.append(
            f"truth_mask truth.mask_u8 pixels {mask_px} "
            f"sha256 {sha256_file(os.path.join(opts['fixture'], 'truth.mask_u8'))}"
            if ref is not None else "truth_mask absent")

    lines.append(f"frames {len(rendered)}")

    for r in rendered:
        path = os.path.join(opts["fixture"], f"frame_{r['index']}.mono_u8")
        rss.write_bin(path, r["mono"])
        i, e = r["intr"], r["extr"]
        lines.append(
            f"frame {r['index']} name {r['name']} "
            f"file frame_{r['index']}.mono_u8 "
            f"sha256 {sha256_file(path)} "
            f"deform_amplitude {r['amp']:.17g} deform_clip_error {r['clip_err']:.3e} "
            f"light_scale {r['lscale']:.17g} light_dx {r['ldx']:.17g} "
            f"cam_dx {r['cam'][0]:.17g} cam_dy {r['cam'][1]:.17g} "
            f"fx {i['fx']:.17g} fy {i['fy']:.17g} cx {i['cx']:.17g} cy {i['cy']:.17g} "
            f"tx {e['translation'][0]:.17g} ty {e['translation'][1]:.17g} "
            f"tz {e['translation'][2]:.17g} "
            f"qw {e['quaternion'][0]:.17g} qx {e['quaternion'][1]:.17g} "
            f"qy {e['quaternion'][2]:.17g} qz {e['quaternion'][3]:.17g} "
            f"mono_mean {float(r['mono'].mean()):.6f} "
            f"mono_std {float(r['mono'].std()):.6f}")

    with open(os.path.join(opts["fixture"], "session.manifest"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[change] wrote fixture -> {opts['fixture']}")
    print(f"[change] large EXRs -> {exr_dir}")


if __name__ == "__main__":
    main()
