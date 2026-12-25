"""Inspect CESNET HDF5 dataset structure."""

from pathlib import Path
import tables

files = list(Path("data/raw").rglob("*.h5"))

print("HDF5 files found:", len(files))

for path in files:
    print("\nFile:", path)
    print("Size (MB):", round(path.stat().st_size / 1024**2, 2))

    with tables.open_file(str(path), mode="r") as h5:
        print("\n=== ROOT STRUCTURE ===")
        print(h5)

        print("\n=== DATASET NODES ===")

        for node in h5.walk_nodes("/"):
            print(
                node._v_pathname,
                "| type:", type(node).__name__,
                "| shape:", getattr(node, "shape", None)
            )

            if isinstance(node, tables.Table):
                print("Columns:", node.colnames)
                print("Rows:", node.nrows)
                print("Sample:", node.read(0, min(3, node.nrows)))

