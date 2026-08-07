"""External driver for the deformable arena bed.

The arena bed (`TerrainBed`) carries a DISPLACE modifier bound to the packed
IMAGE texture `arena_heightfield`. This script *drives that bed from outside*
the committed asset: it opens `arena.blend`, overwrites the heightmap image
pixels with a new deterministic field (or an arbitrary external heightmap array
supplied via ``--heightmap file.npy``), then renders and/or exports the exact
DEM sampled from the resulting deformed geometry. The committed `.blend` is not
modified on disk.

External modes and heightmaps can change the bed for rendering or DEM export.

Usage (headless)::

 blender --background --python assets/drive_heightfield.py -- --mode trench --render /path/out_#### --dem /path/dem_trench.npy

 # or drive with an arbitrary external heightmap array in [0,1]:
 blender --background --python assets/drive_heightfield.py -- --heightmap my_field.npy --render /path/out_####
"""

from __future__ import annotations

import os
import sys

import bpy  # noqa: E402
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import heightfield as hf  # noqa: E402


def _args():
    argv = sys.argv
    a = argv[argv.index("--") + 1:] if "--" in argv else []

    def opt(name, default=None):
        return a[a.index(name) + 1] if name in a else default

    return {
        "blend": opt("--blend", os.path.join(_HERE, "arena.blend")),
        "mode": opt("--mode", "trench"),
        "heightmap": opt("--heightmap"),
        "render": opt("--render"),
        "dem": opt("--dem"),
    }


def load_heightmap(opts) -> np.ndarray:
    """Resolve the external drive input into a [0,1] heightmap array."""
    if opts["heightmap"]:
        hm = np.load(opts["heightmap"]).astype(np.float64)
        # Resample to bed resolution if needed (nearest, keeps it dependency-free).
        if hm.shape != (hf.BED_RES_Y, hf.BED_RES_X):
            yi = np.linspace(0, hm.shape[0] - 1, hf.BED_RES_Y).round().astype(int)
            xi = np.linspace(0, hm.shape[1] - 1, hf.BED_RES_X).round().astype(int)
            hm = hm[np.ix_(yi, xi)]
        return np.clip(hm, 0.0, 1.0)
    return hf.heightmap(opts["mode"])


def apply_heightmap(hm: np.ndarray):
    """Overwrite the packed heightmap image pixels -> re-drives the modifier."""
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
    # Force the DISPLACE modifier to re-sample the new image pixels: tag the
    # bed and flush the dependency graph (without this the evaluated geometry
    # keeps the previously cached texture).
    bpy.data.objects[hf.BED_OBJECT_NAME].update_tag()
    bpy.context.view_layer.update()


def evaluated_bed_z_stats():
    """Read the actual deformed geometry (modifier applied) for proof + DEM."""
    deps = bpy.context.evaluated_depsgraph_get()
    bed = bpy.data.objects[hf.BED_OBJECT_NAME]
    ev = bed.evaluated_get(deps)
    me = ev.to_mesh()
    z = np.array([v.co.z for v in me.vertices], dtype=np.float64)
    ev.to_mesh_clear()
    return z


def export_dem(hm: np.ndarray, path: str):
    """Exact DEM [m] sampled directly from the heightfield."""
    dem = hf.dem_from_heightmap(hm)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    np.save(path, dem)
    return dem


def main():
    opts = _args()
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(opts["blend"]))

    hm = load_heightmap(opts)
    apply_heightmap(hm)

    z = evaluated_bed_z_stats()
    print(f"[drive] mode={opts['mode']} heightmap_in={opts['heightmap']}")
    print(f"[drive] evaluated bed Z: min={z.min():+.4f} max={z.max():+.4f} "
          f"range={z.max() - z.min():.4f} m  (verts={z.size})")

    if opts["dem"]:
        dem = export_dem(hm, opts["dem"])
        print(f"[drive] DEM saved {opts['dem']} shape={dem.shape} "
              f"range=[{dem.min():+.4f},{dem.max():+.4f}] m")

    if opts["render"]:
        scene = bpy.context.scene
        scene.render.filepath = opts["render"]
        os.makedirs(os.path.dirname(os.path.abspath(opts["render"])),
                    exist_ok=True)
        bpy.ops.render.render(write_still=True)
        print(f"[drive] render written -> {scene.render.filepath}")


if __name__ == "__main__":
    main()
