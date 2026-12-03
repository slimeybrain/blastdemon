import sys
import os
import bpy

argv = sys.argv
if "--" not in argv:
    print("Usage: blender -b --factory-startup --python test_blender_ply.py -- <file1.ply> [file2.ply ...]")
    sys.exit(1)

ply_files = argv[argv.index("--") + 1:]
if not ply_files:
    print("No PLY files provided.")
    sys.exit(1)

for p in ply_files:
    assert os.path.exists(p), f"Missing PLY file: {p}"
    bpy.ops.wm.ply_import(filepath=p, import_attributes=True)
    obj = bpy.context.selected_objects[0]
    mesh = obj.data
    nv = len(mesh.vertices)
    np_cnt = len(mesh.polygons)
    attrs = [a.name for a in mesh.attributes]
    cattrs = [c.name for c in mesh.color_attributes]
    print(f"[Blender OK] {os.path.basename(p)}: verts={nv}, polys={np_cnt}, color_attrs={cattrs}, attrs={attrs}")
    assert nv > 0, f"Imported 0 vertices from {p}"

print("ALL BLENDER PLY IMPORTS SUCCEEDED")
