import sys
import os

print(f"Platform: {sys.platform}")

if sys.platform.startswith("linux"):
    os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
    print("Set PYOPENGL_PLATFORM=osmesa")

try:
    import pyrender
    print("✓ pyrender OK")
except Exception as e:
    print(f"✗ pyrender ERRO: {e}")

try:
    import trimesh
    print("✓ trimesh OK")
except Exception as e:
    print(f"✗ trimesh ERRO: {e}")
