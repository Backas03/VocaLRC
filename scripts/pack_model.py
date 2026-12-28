import argparse
import shutil
import zipfile
from pathlib import Path

from vocalrc import hub
from vocalrc import songs as catalog

STAMP = (2026, 1, 1, 0, 0, 0)


def pack(folder, archive, files):
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as bundle:
        for name in files:
            path = Path(folder) / name
            entry = zipfile.ZipInfo(name, STAMP)
            entry.create_system = 0
            entry.external_attr = 0o600 << 16
            entry.file_size = path.stat().st_size
            with open(path, "rb") as source, bundle.open(entry, "w") as target:
                shutil.copyfileobj(source, target)
    return hub.digest(archive)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", default=list(hub.FILES), metavar="model")
    parser.add_argument("--out", default=str(catalog.RESULTS / "release"))
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    unknown = [name for name in args.names if name not in hub.FILES]
    if unknown:
        parser.error(f"unknown model: {', '.join(unknown)}")
    changed = 0
    for name in args.names:
        archive = out / f"{name}.zip"
        found = pack(catalog.MODELS / name, archive, hub.FILES[name])
        print(f"{found}  {archive}")
        if found != hub.SHA256[name]:
            print(f"vocalrc/hub.py expects another {name}.zip")
            changed = 1
    return changed


if __name__ == "__main__":
    raise SystemExit(main())
