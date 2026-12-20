"""Run by Blender, not imported by the tool:

    blender -b --factory-startup --python normal_bake.py -- \
        <low.obj> <high.ply|obj> <out.png> <size> <cage> <max_ray>

Bakes a tangent-space normal map from the full mesh (high) onto the working mesh's UVs (low),
Cycles on the CPU, selected-to-active. The tangent space is Blender's (MikkTSpace), which glTF and
most renderers read the same way. Distances are in the meshes' own units; both meshes are imported
without axis conversion so they stay aligned.
"""

import sys


def _import(path):
    import bpy

    kw = {"filepath": path, "forward_axis": "Y", "up_axis": "Z"}
    if path.lower().endswith(".ply"):
        bpy.ops.wm.ply_import(**kw)
    else:
        bpy.ops.wm.obj_import(**kw)
    return bpy.context.selected_objects[0]


def main():
    import bpy  # Blender's own module: this file runs inside Blender only

    a = sys.argv[sys.argv.index("--") + 1 :]
    low, high, out, size, cage, max_ray = a[0], a[1], a[2], int(a[3]), float(a[4]), float(a[5])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    hi = _import(high)
    lo = _import(low)
    for ob in (hi, lo):
        for p in ob.data.polygons:
            p.use_smooth = True
    img = bpy.data.images.new("normal", size, size, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    mat = lo.data.materials[0] if lo.data.materials else bpy.data.materials.new("m")
    if not lo.data.materials:
        lo.data.materials.append(mat)
    mat.use_nodes = True
    node = mat.node_tree.nodes.new("ShaderNodeTexImage")
    node.image = img
    mat.node_tree.nodes.active = node
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    b = sc.render.bake
    b.use_selected_to_active, b.cage_extrusion, b.max_ray_distance = True, cage, max_ray
    b.margin, b.normal_space = 8, "TANGENT"
    bpy.ops.object.select_all(action="DESELECT")
    hi.select_set(True)
    lo.select_set(True)
    bpy.context.view_layer.objects.active = lo
    bpy.ops.object.bake(type="NORMAL")
    img.filepath_raw, img.file_format = out, "PNG"
    img.save()
    print("baked", out, flush=True)


if __name__ == "__main__":
    main()
