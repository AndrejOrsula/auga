"""Create the procedural synthetic arena scene with Blender."""

from __future__ import annotations

import os
import sys
import math

import bpy  # noqa: E402 (provided by Blender's Python)
import numpy as np  # noqa: E402

# Make the sibling heightfield module importable regardless of CWD.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import heightfield as hf  # noqa: E402


def _argv_after_ddash():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def parse_out():
    args = _argv_after_ddash()
    out = os.path.join(_HERE, "arena.blend")
    if "--out" in args:
        out = args[args.index("--out") + 1]
    return os.path.abspath(out)


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 48
    scene.cycles.device = "CPU"
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    # World: dim ambient so the spot does the lighting (lunar-analogue dark).
    world = bpy.data.worlds.new("ArenaWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.02, 0.02, 0.025, 1.0)
        bg.inputs[1].default_value = 0.15
    scene.world = world
    return scene


def make_basalt_material():
    mat = bpy.data.materials.new("Basalt_PBR")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    # Albedo ~0.10 (0.08-0.12); rough surface.
    bsdf.inputs["Base Color"].default_value = (0.10, 0.095, 0.09, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.92
    bsdf.inputs["Metallic"].default_value = 0.0
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.25
    return mat


def make_wall_material():
    mat = bpy.data.materials.new("Arena_Wall")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.30, 0.30, 0.32, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.8
    return mat


def build_arena_shell(wall_mat):
    hx, hy = hf.ARENA_X / 2.0, hf.ARENA_Y / 2.0

    # Floor slab (slightly below the bed, so the bed sits inside the shell).
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, -0.05))
    floor = bpy.context.active_object
    floor.name = "Arena_Floor"
    floor.scale = (hf.ARENA_X, hf.ARENA_Y, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    floor.data.materials.append(wall_mat)

    t, h = hf.WALL_T, hf.WALL_H
    walls = [
        ("Arena_Wall_N", (0, hy, h / 2), (hf.ARENA_X + 2 * t, t, h)),
        ("Arena_Wall_S", (0, -hy, h / 2), (hf.ARENA_X + 2 * t, t, h)),
        ("Arena_Wall_E", (hx, 0, h / 2), (t, hf.ARENA_Y, h)),
        ("Arena_Wall_W", (-hx, 0, h / 2), (t, hf.ARENA_Y, h)),
    ]
    for name, loc, dim in walls:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
        w = bpy.context.active_object
        w.name = name
        w.scale = dim
        bpy.ops.object.transform_apply(location=False, rotation=False,
                                       scale=True)
        w.data.materials.append(wall_mat)


def build_terrain_bed(basalt_mat):
    # Subdivided grid at bed resolution, scaled to the arena footprint.
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=hf.BED_RES_X,
        y_subdivisions=hf.BED_RES_Y,
        size=1.0,
        location=(0, 0, 0.0),
    )
    bed = bpy.context.active_object
    bed.name = hf.BED_OBJECT_NAME
    bed.scale = (hf.ARENA_X, hf.ARENA_Y, 1.0)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    bed.data.materials.append(basalt_mat)

    # Pack the heightmap for standalone renders.
    img = bpy.data.images.new(
        hf.HEIGHTMAP_IMAGE_NAME,
        width=hf.BED_RES_X, height=hf.BED_RES_Y, float_buffer=True,
    )
    write_heightmap_to_image(img, hf.heightmap("undisturbed"))

    tex = bpy.data.textures.new(hf.DISPLACE_TEX_NAME, type="IMAGE")
    tex.image = img
    tex.extension = "EXTEND"

    mod = bed.modifiers.new(hf.DISPLACE_MOD_NAME, type="DISPLACE")
    mod.texture = tex
    mod.texture_coords = "UV"
    mod.direction = "Z"
    mod.strength = hf.DISPLACE_STRENGTH
    mod.mid_level = hf.DISPLACE_MIDLEVEL
    return bed


def write_heightmap_to_image(img, hm):
    """Fill a Blender float image from a [0,1] heightmap array (grayscale)."""
    h, w = hm.shape
    assert (w, h) == (img.size[0], img.size[1]), "heightmap/image size mismatch"
    flat = hm.astype(np.float32).ravel()
    rgba = np.empty((flat.size, 4), dtype=np.float32)
    rgba[:, 0] = flat
    rgba[:, 1] = flat
    rgba[:, 2] = flat
    rgba[:, 3] = 1.0
    img.pixels.foreach_set(rgba.ravel())
    img.pack()
    img.update()


def build_light():
    light_data = bpy.data.lights.new("Spot_600W_data", type="SPOT")
    # 600 W emitter analogue; Cycles light power in watts (radiometric).
    light_data.energy = 600.0
    light_data.spot_size = math.radians(55.0)
    light_data.spot_blend = 0.25
    light_data.color = (1.0, 0.945, 0.878)  # ~5600 K daylight tint
    light_data.shadow_soft_size = 0.15
    obj = bpy.data.objects.new("Spot_600W", light_data)
    obj.location = (3.5, -3.0, 5.5)
    # Aim at arena centre.
    d = np.array([0, 0, 0]) - np.array(obj.location)
    obj.rotation_euler = _look_rotation(d)
    bpy.context.collection.objects.link(obj)
    return obj


def _look_rotation(direction):
    d = np.asarray(direction, dtype=np.float64)
    d = d / np.linalg.norm(d)
    # Blender lights/cameras look down -Z. Build yaw/pitch.
    yaw = math.atan2(d[1], d[0]) - math.pi / 2.0
    pitch = math.acos(max(-1.0, min(1.0, -d[2])))
    return (pitch, 0.0, yaw)


def build_cameras(scene):
    cams = []
    specs = [
        ("Cam_Overview", (0.0, -7.5, 6.5), 35.0),
        ("Cam_Oblique", (6.5, -5.0, 4.0), 28.0),
    ]
    for name, loc, focal in specs:
        cam_data = bpy.data.cameras.new(name + "_data")
        cam_data.lens = focal            # mm; intrinsics, no sensor effects
        cam_data.sensor_width = 36.0
        obj = bpy.data.objects.new(name, cam_data)
        obj.location = loc
        d = np.array([0, 0, 0.0]) - np.array(loc)
        obj.rotation_euler = _look_rotation(d)
        bpy.context.collection.objects.link(obj)
        cams.append(obj)
    scene.camera = cams[0]
    return cams


def build_rover_proxy():
    # Rover pose parent.
    pose = bpy.data.objects.new("Rover_Pose", None)
    pose.empty_display_type = "ARROWS"
    pose.empty_display_size = 0.6
    pose.location = (-1.5, 0.8, 0.0)
    pose.rotation_euler = (0.0, 0.0, math.radians(25.0))
    bpy.context.collection.objects.link(pose)

    # Simple parametric chassis (box body + 4 wheel cylinders).
    mat = bpy.data.materials.new("Rover_Mat")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.6, 0.55, 0.15, 1.0)
    bsdf.inputs["Metallic"].default_value = 0.7
    bsdf.inputs["Roughness"].default_value = 0.4

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 0, 0.35))
    body = bpy.context.active_object
    body.name = "Rover_Proxy"
    body.scale = (0.9, 0.6, 0.35)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    body.data.materials.append(mat)

    wheels = []
    for i, (sx, sy) in enumerate([(0.32, 0.34), (0.32, -0.34),
                                  (-0.32, 0.34), (-0.32, -0.34)]):
        bpy.ops.mesh.primitive_cylinder_add(
            radius=0.16, depth=0.12, location=(sx, sy, 0.16),
            rotation=(math.pi / 2, 0, 0), vertices=20,
        )
        wh = bpy.context.active_object
        wh.name = f"Rover_Wheel_{i}"
        wh.data.materials.append(mat)
        wheels.append(wh)

    for ob in [body, *wheels]:
        ob.parent = pose
    return pose, body


def make_saved_paths_portable(scene):
    """Keep paths in the saved scene portable."""
    scene.render.filepath = "//render_"
    for screen in bpy.data.screens:
        for area in screen.areas:
            for space in area.spaces:
                if space.type == "FILE_BROWSER":
                    space.params.directory = b"//"
                    for collection_name in ("system_folders", "system_bookmarks"):
                        for entry in getattr(space, collection_name):
                            entry.path = "/"
                elif space.type == "VIEW_3D":
                    shading = space.shading
                    shading.type = "SOLID"
                    shading.light = "STUDIO"
                    shading.studio_light = "Default"


def main():
    out = parse_out()
    scene = reset_scene()

    basalt = make_basalt_material()
    wall_mat = make_wall_material()

    build_arena_shell(wall_mat)
    build_terrain_bed(basalt)
    build_light()
    build_cameras(scene)
    build_rover_proxy()

    os.makedirs(os.path.dirname(out), exist_ok=True)
    # Pack external data so the saved scene is self-contained.
    bpy.ops.file.pack_all()
    make_saved_paths_portable(scene)
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
    print(f"[author_arena] saved {out}")
    print(f"[author_arena] objects: {sorted(o.name for o in scene.objects)}")


if __name__ == "__main__":
    main()
