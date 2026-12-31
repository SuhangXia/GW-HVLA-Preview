"""Fetch exact public dependencies. Private preview bundles can be used offline."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil

HERE = Path(__file__).parent
CONFIG = json.loads((HERE / "gw_config.json").read_text())


def verify(path, expected):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {path}")


def fetch(repo, revision, key, dest, kind="model"):
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id=repo, repo_type=kind, filename=key, revision=revision, local_dir=dest
        )
    )


def base_weights(dest):
    base = CONFIG["base"]
    for key, digest in base["sha256"].items():
        verify(fetch(base["repo"], base["revision"], key, dest), digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--revision", help="Published 40-character GewuAI Hub commit")
    group.add_argument("--bundle", type=Path, help="Unpacked local preview")
    group.add_argument("--base-only", action="store_true")
    group.add_argument(
        "--verify", action="store_true", help="Check an assembled v11 checkpoint offline"
    )
    args = parser.parse_args()
    dest = args.destination.resolve()
    if args.verify:
        for key, digest in {**CONFIG["dictionary_sha256"], **CONFIG["base"]["sha256"]}.items():
            verify(dest / key, digest)
        print("Verified 50 dictionaries and 6 Hi3R-VLA assets")
        return
    if args.revision and not re.fullmatch("[0-9a-f]{40}", args.revision):
        parser.error("--revision must be the published HF commit SHA")
    if not args.base_only:
        for key, digest in CONFIG["dictionary_sha256"].items():
            if args.bundle:
                path = args.bundle / key
                verify(path, digest)
                (dest / key).parent.mkdir(parents=True, exist_ok=True)
                if path.resolve() != (dest / key).resolve():
                    shutil.copyfile(path, dest / key)
            else:
                path = fetch("SuhangXia/GW-HVLA-Preview", args.revision, key, dest)
                verify(path, digest)
        if (HERE / "gw_config.json").resolve() != (dest / "gw_config.json").resolve():
            shutil.copyfile(HERE / "gw_config.json", dest / "gw_config.json")
    base_weights(dest)


if __name__ == "__main__":
    main()
