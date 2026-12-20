"""Run by Blender, not imported by the tool:

    blender -b --factory-startup --python blender_scene.py -- <asset.obj|.glb|.ply> <out.blend>

The finished asset as a saved scene, for the Results card's Blender button: the OBJ imported with
its vertex normals and every face smooth (the shading the finish stage bakes the normal map for:
finish/normal_bake.py), its material with colour.png into Base Color and normal.png (non-colour)
through a tangent-space Normal Map node. Saved as a .blend that the button then opens: a scene
built by a start-up script (--python-expr) is undone by the first transform, a saved file isn't.

Lit for inspection (last-fixes, 2026-12-15: with no light in the scene the asset read far too
dark): an even white world of strength 1 and no lamps, the Standard view transform, so a matte
surface shows about its own colour map's brightness with no cast shadows; the 3D view opens in
Material Preview on that world, framed on the asset. Prints one "scene:" line with what it
connected.

Built only here, in a background Blender with factory settings (blender-button, 2026-12-15: an
import run inside the user's own Blender failed its poll under their add-ons and start-up file
and left an empty "(Unsaved)" scene). After saving, it opens the saved file again and writes one
"check:" line of what the file holds (meshes, faces, maps, smooth, light) to <out.blend>.check;
the button opens the file only when that line says it holds the mesh (app/results.py
scene_problem).
"""

import os
import sys

# in the saved scene's file name (app/results.py scene_path), so a scene an older version of this
# script built is built again: 2 = even light, Material Preview; 3 = the "check:" line
# (2026-12-15)
SCENE_VERSION = 3

IMPORTERS = {".obj": "obj_import", ".ply": "ply_import"}  # bpy.ops.wm.<name>; glTF below


def _image(nodes, path, colour):
    import bpy

    img = bpy.data.images.load(path, check_existing=True)
    img.colorspace_settings.name = colour
    node = nodes.new("ShaderNodeTexImage")
    node.image = img
    return node


def _material(mat, folder):
    """Colour into Base Color, normal.png through a Normal Map node. Returns what it connected."""
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    bsdf = next((n for n in nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if bsdf is None:
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        out = next((n for n in nodes if n.bl_idname == "ShaderNodeOutputMaterial"), None)
        out = out or nodes.new("ShaderNodeOutputMaterial")
        links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    done = []
    colour = os.path.join(folder, "colour.png")
    if not bsdf.inputs["Base Color"].is_linked and os.path.isfile(colour):
        tex = _image(nodes, colour, "sRGB")
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if bsdf.inputs["Base Color"].is_linked:
        done.append("colour")
    normal = os.path.join(folder, "normal.png")
    if os.path.isfile(normal):
        for link in list(bsdf.inputs["Normal"].links):
            links.remove(link)
        tex = _image(nodes, normal, "Non-Color")
        nm = nodes.new("ShaderNodeNormalMap")
        nm.space = "TANGENT"
        links.new(tex.outputs["Color"], nm.inputs["Color"])
        links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
        tex.location = (bsdf.location.x - 600, bsdf.location.y - 350)
        nm.location = (bsdf.location.x - 250, bsdf.location.y - 350)
        done.append("normal")
    return done


def _light(scene):
    """Even light: a uniform white world (strength 1, no lamps) and the Standard view transform
    (the default one, AgX, darkens mid-tones)."""
    import bpy

    world = bpy.data.worlds.new("even light")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    scene.world = world
    vs = scene.view_settings
    vs.view_transform = "Standard"
    vs.look = "None"
    vs.exposure = 0.0
    vs.gamma = 1.0


def _views(objects):
    """Every 3D view: Material Preview lit by the scene's world, framed on the objects."""
    import bpy
    from mathutils import Vector

    pts = [o.matrix_world @ Vector(c) for o in objects for c in o.bound_box]
    if not pts:
        return 0
    centre = sum(pts, Vector()) / len(pts)
    size = max((p - centre).length for p in pts)
    n = 0
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type != "VIEW_3D":
                continue
            for space in area.spaces:
                if space.type != "VIEW_3D":
                    continue
                sh = space.shading
                sh.type = "MATERIAL"
                sh.use_scene_world = True
                sh.use_scene_lights = True
                r3 = space.region_3d
                if r3 is not None:
                    r3.view_location = centre
                    r3.view_distance = size * 2.6
                space.clip_end = max(space.clip_end, size * 30)
                n += 1
    return n


def main():
    import bpy  # Blender's own module: this file runs inside Blender only

    obj, out = sys.argv[sys.argv.index("--") + 1 :][:2]
    folder = os.path.dirname(os.path.abspath(obj))
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ext = os.path.splitext(obj)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=obj)
    else:
        getattr(bpy.ops.wm, IMPORTERS.get(ext, "obj_import"))(filepath=obj)
    connected = set()
    smooth = custom = 0
    for ob in bpy.context.selected_objects:
        if ob.type != "MESH":
            continue
        me = ob.data
        for p in me.polygons:
            p.use_smooth = True
        smooth += len(me.polygons)
        custom += int(me.has_custom_normals)
        for mat in me.materials:
            if mat is not None:
                connected.update(_material(mat, folder))
        bpy.context.view_layer.objects.active = ob
    _light(bpy.context.scene)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    views = _views(meshes)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    tmp = out + ".tmp.blend"
    bpy.ops.wm.save_as_mainfile(filepath=tmp, check_existing=False)
    os.replace(tmp, out)
    print(
        f"scene: {', '.join(sorted(connected)) or 'no textures'} connected; {smooth} faces "
        f"smooth; custom normals {'kept' if custom else 'none'}; even light, {views} 3D "
        f"view(s) in Material Preview; saved {out}",
        flush=True,
    )
    line = check(out)
    print(line, flush=True)
    # also in a file of its own: the snap's Blender loses output sent straight to a file
    with open(out + ".check", "w") as fh:
        fh.write(line + "\n")


def check(path):
    """The saved file read back: one "check:" line of key=value counts."""
    import bpy

    bpy.ops.wm.open_mainfile(filepath=path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    faces = sum(len(o.data.polygons) for o in meshes)
    smooth = all(p.use_smooth for o in meshes for p in o.data.polygons) if meshes else False
    colour = normal = 0
    for o in meshes:
        for mat in o.data.materials:
            if mat is None or not mat.use_nodes:
                continue
            for n in mat.node_tree.nodes:
                if n.bl_idname != "ShaderNodeBsdfPrincipled":
                    continue
                colour |= int(any(lk.from_node.bl_idname == "ShaderNodeTexImage"
                                  for lk in n.inputs["Base Color"].links))  # fmt: skip
                normal |= int(any(lk.from_node.bl_idname == "ShaderNodeNormalMap"
                                  for lk in n.inputs["Normal"].links))  # fmt: skip
    w = bpy.context.scene.world
    bg = w.node_tree.nodes.get("Background") if w is not None and w.use_nodes else None
    light = int(bg is not None and bg.inputs["Strength"].default_value == 1.0)
    return (f"check: meshes={len(meshes)} faces={faces} colour={colour} normal={normal} "
            f"smooth={int(smooth)} light={light} file={os.path.basename(path)}")  # fmt: skip


if __name__ == "__main__":
    main()
