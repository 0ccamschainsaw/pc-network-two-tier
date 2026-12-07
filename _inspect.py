from pathlib import Path

ROOT = Path(
    r"D:\BITS\Year4\SOP2\onhw-chars\onhw-chars_2021-06-30"
)

print("=" * 80)
print("ROOT")
print(ROOT)
print("=" * 80)

if not ROOT.exists():
    print("ERROR: root directory does not exist")
    raise SystemExit

# Show immediate contents
print("\nIMMEDIATE CONTENTS:")
for p in sorted(ROOT.iterdir()):
    kind = "DIR " if p.is_dir() else "FILE"
    print(f"{kind}  {p.name}")

# Count files by extension
print("\nFILE EXTENSIONS:")

extensions = {}

for p in ROOT.rglob("*"):
    if p.is_file():
        ext = p.suffix.lower() or "[no extension]"
        extensions[ext] = extensions.get(ext, 0) + 1

for ext, count in sorted(extensions.items()):
    print(f"{ext:15s} {count}")

# Show first 50 files
print("\nFIRST 50 FILES:")

files = [p for p in ROOT.rglob("*") if p.is_file()]

for p in sorted(files)[:50]:
    print(p.relative_to(ROOT))

print(f"\nTOTAL FILES: {len(files)}")