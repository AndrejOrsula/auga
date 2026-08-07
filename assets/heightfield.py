"""Shared heightfield model for the arena twin.

This module is the single source of truth for the deformable bed. It is
imported by both the authoring script (`author_arena.py`) and the external
driver (`drive_heightfield.py`) so that the *same* deterministic function
produces the displacement heightmap in every context.

The bed is a subdivided grid carrying a Blender ``DISPLACE`` modifier bound to
an IMAGE texture. Deforming the bed from outside is therefore just: regenerate
the heightmap image pixels and reload the texture. A texture value of 0.5 maps
to zero vertical displacement (the modifier ``mid_level``); values above/below
0.5 raise/lower the surface by up to ``strength`` metres.

No third-party deps beyond numpy (bundled with Blender 5.2.0).
"""

from __future__ import annotations

import numpy as np

# Arena and bed constants
ARENA_X = 11.0            # arena length [m]
ARENA_Y = 7.0             # arena width [m]
WALL_H = 1.0              # enclosing wall height [m]
WALL_T = 0.10            # wall thickness [m]

BED_RES_X = 220           # heightmap columns (grid subdivisions + 1)
BED_RES_Y = 140           # heightmap rows
DISPLACE_STRENGTH = 0.18  # peak-to-mid vertical relief [m]
DISPLACE_MIDLEVEL = 0.5   # texture value that means "no displacement"

HEIGHTMAP_IMAGE_NAME = "arena_heightfield"
DISPLACE_TEX_NAME = "arena_heightfield_tex"
DISPLACE_MOD_NAME = "HeightfieldDisplace"
BED_OBJECT_NAME = "TerrainBed"


def _grid(res_x: int = BED_RES_X, res_y: int = BED_RES_Y):
    """Return normalised (u, v) coordinate grids in [0, 1]."""
    u = np.linspace(0.0, 1.0, res_x, dtype=np.float64)
    v = np.linspace(0.0, 1.0, res_y, dtype=np.float64)
    return np.meshgrid(u, v)


def heightmap(mode: str = "undisturbed",
              res_x: int = BED_RES_X,
              res_y: int = BED_RES_Y) -> np.ndarray:
    """Deterministic scalar field in [0, 1] (0.5 == flat) for the given mode.

 Modes:
 * ``undisturbed`` — the committed default bed: gentle regolith undulation.
 * ``trench`` — undisturbed bed with a cut trench + spoil berm,
 emulating an excavation pass (cut/fill).

 Deterministic: fixed seed, pure function of (mode, res).
 """
    uu, vv = _grid(res_x, res_y)
    rng = np.random.default_rng(20260807)

    # Base regolith undulation: a few fixed low-frequency sinusoids + mild,
    # seeded value noise. Amplitudes chosen to stay well inside [0, 1].
    field = (
        0.06 * np.sin(2.0 * np.pi * (1.5 * uu + 0.3))
        + 0.05 * np.sin(2.0 * np.pi * (2.1 * vv + 0.15))
        + 0.03 * np.sin(2.0 * np.pi * (3.3 * uu + 2.0 * vv))
    )
    # Seeded smooth value noise (bilinear-upsampled coarse grid).
    coarse = rng.standard_normal((9, 13))
    yi = np.linspace(0, coarse.shape[0] - 1, res_y)
    xi = np.linspace(0, coarse.shape[1] - 1, res_x)
    y0 = np.floor(yi).astype(int); x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, coarse.shape[0] - 1)
    x1 = np.minimum(x0 + 1, coarse.shape[1] - 1)
    fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    noise = (
        coarse[np.ix_(y0, x0)] * (1 - fy) * (1 - fx)
        + coarse[np.ix_(y0, x1)] * (1 - fy) * fx
        + coarse[np.ix_(y1, x0)] * fy * (1 - fx)
        + coarse[np.ix_(y1, x1)] * fy * fx
    )
    field = field + 0.04 * noise

    if mode == "trench":
        # A straight cut trench across the bed (in v), with raised spoil berms
        # on both sides — an unmistakable excavation signature (cut + fill).
        cut_center = 0.42
        w = 0.06
        d = np.exp(-((uu - cut_center) ** 2) / (2 * w * w))
        berm = (
            np.exp(-((uu - (cut_center - 2.2 * w)) ** 2) / (2 * w * w))
            + np.exp(-((uu - (cut_center + 2.2 * w)) ** 2) / (2 * w * w))
        )
        # Only across the central band in v (a finite-length trench).
        band = np.clip(1.0 - np.abs(vv - 0.5) / 0.42, 0.0, 1.0)
        field = field - 0.85 * d * band + 0.45 * berm * band
    elif mode != "undisturbed":
        raise ValueError(f"unknown heightfield mode: {mode!r}")

    # Map relief into [0, 1] with 0.5 == flat, clamped for safety.
    return np.clip(0.5 + field, 0.0, 1.0)


def dem_from_heightmap(hm: np.ndarray,
                       strength: float = DISPLACE_STRENGTH,
                       midlevel: float = DISPLACE_MIDLEVEL) -> np.ndarray:
    """Convert a [0,1] heightmap to metric bed elevation [m] (the exact DEM).

 Mirrors Blender's DISPLACE modifier: z = (value - mid_level) * strength.
 """
    return (hm.astype(np.float64) - midlevel) * strength
