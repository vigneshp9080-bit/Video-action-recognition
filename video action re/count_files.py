import os, sys
root = "dataset/train"
if not os.path.exists(root):
    print("ERROR: folder not found:", root); sys.exit(1)
for cls in sorted(os.listdir(root)):
    p = os.path.join(root, cls)
    if os.path.isdir(p):
        n = len([f for f in os.listdir(p) if os.path.isfile(os.path.join(p,f))])
        print(f"{cls} -> {n} files")
