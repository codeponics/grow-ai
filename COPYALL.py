#!/usr/bin/env python3
"""
bundle_py_sources.py
--------------------------------------------------------------------
Recursively gathers every *.py file under the directory that contains
this script (excluding the script itself) and writes them all into a
single UTF-8 text file – filename header, source, one blank line.

Usage
-----
    python bundle_py_sources.py [output.txt]

Example
-------
    python bundle_py_sources.py sources_snapshot.txt
--------------------------------------------------------------------
"""
from __future__ import annotations
import sys
from pathlib import Path

def main() -> None:
    # Output file path (default: ./all_python_sources.txt)
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("all_python_sources.txt")

    root_dir   = Path(__file__).resolve().parent
    this_file  = Path(__file__).resolve()

    with out_path.open("w", encoding="utf-8") as bundle:
        for luau_file in sorted(root_dir.rglob("*.luau")):
            if luau_file.resolve() == this_file:
                continue  # skip this bundling script
            #if "tests" in luau_file.parts: # ignore test files
            #    continue

            # Header: relative path (POSIX style) followed by a colon
            rel_name = luau_file.relative_to(root_dir).as_posix()
            bundle.write(f"{rel_name}:\n")

            # File contents
            bundle.write(luau_file.read_text(encoding="utf-8", errors="replace"))

            # Separator = one blank line
            bundle.write("\n\n")

    print(f"✔  Wrote {out_path} containing all Python sources (except itself).")

if __name__ == "__main__":
    main()
