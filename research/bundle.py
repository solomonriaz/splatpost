"""Package a reproducible set of checkpoints, split archives and run histories."""

import hashlib
import json
import zipfile
from pathlib import Path


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def bundle():
    scores = json.loads(Path("results/benchmark.json").read_text())
    logs = json.loads(Path("results/training.json").read_text())
    items = [Path("NOTICE.md"), Path("LICENSE"), Path("research/PROTOCOL.md")]
    for key, scene in scores["scenes"].items():
        for split in ["train", "validation", "test"]:
            pack = Path(f"work/packs/{key}-{split}.posttrain")
            if split != "validation":
                frozen = (
                    Path(f"docs/examples/{key}.posttrain")
                    if split == "train"
                    else Path(f"research/heldout/{pack.name}")
                )
                if pack.read_bytes() != frozen.read_bytes():
                    raise ValueError(f"Regenerate the published {key} {split} pack before bundling")
            items.append(pack)
        for tag, profile in scene["profiles"].items():
            base = Path(f"work/study/{tag}-{key}")
            weights = base.with_suffix(".float")
            report = base.with_suffix(".json")
            if sha256(weights.read_bytes()) != profile["sha256"]:
                raise ValueError(f"Checkpoint mismatch: {base}")
            if json.loads(report.read_text()) != logs[f"{key}-{tag}"]:
                raise ValueError(f"Training log mismatch: {base}")
            items.extend([weights, report])
    output = Path("dist/Splatpost-replay.zip")
    output.parent.mkdir(exist_ok=True)
    manifest = []
    with zipfile.ZipFile(output, "w") as archive:

        def add(name, data):
            info = zipfile.ZipInfo(name)
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)

        for path in sorted(items):
            data = path.read_bytes()
            name = path.as_posix()
            add(name, data)
            manifest.append(f"{sha256(data)}  {name}\n")
        add("work/REPLAY-SHA256SUMS", "".join(manifest).encode())
    print(f"Packaged {len(items)} files in {output} ({output.stat().st_size:,} bytes)")


if __name__ == "__main__":
    bundle()
