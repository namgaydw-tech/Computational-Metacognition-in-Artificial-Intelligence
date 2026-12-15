"""Download a pinned official checkpoint in verified, retryable HTTP ranges."""

import argparse
import hashlib
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
SIZE = 3_087_467_144
SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
URL = f"https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/{REVISION}/model.safetensors"
CHUNK = 16 * 1024**2


def download(start, folder):
    end = min(start + CHUNK, SIZE) - 1
    expected = end - start + 1
    path = folder / f"{start:010d}.part"
    if path.exists() and path.stat().st_size == expected:
        return path
    temp = path.with_suffix(".tmp")
    for attempt in range(8):
        try:
            request = Request(f"{URL}?download=true&part={start}",
                              headers={"Range": f"bytes={start}-{end}"})
            with urlopen(request, timeout=30) as response, temp.open("wb") as handle:
                if (response.status != 206 or
                        response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}"):
                    raise OSError("Unexpected range response")
                shutil.copyfileobj(response, handle)
            if temp.stat().st_size != expected:
                raise OSError("Incomplete range")
            os.replace(temp, path)
            print(f"verified range {start}-{end}", flush=True)
            return path
        except (OSError, URLError) as error:
            print(f"range {start}, attempt {attempt + 1}: {error}", flush=True)
            if attempt == 7:
                raise
            time.sleep(min(15, 2**attempt))
    raise RuntimeError("Range retries exhausted")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=Path("data/cache/models/Qwen2.5-1.5B-Instruct"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    output = args.cache / "model.safetensors"
    if output.exists():
        if digest(output) != SHA256:
            raise ValueError("Existing checkpoint failed the pinned SHA-256")
        print(f"Verified {output}")
        return
    chunks = args.cache / "phase4_ranges"
    chunks.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        paths = list(pool.map(lambda start: download(start, chunks), range(0, SIZE, CHUNK)))
    assembled = args.cache / "phase4-model.assembly"
    with assembled.open("wb") as handle:
        for part in paths:
            with part.open("rb") as source:
                shutil.copyfileobj(source, handle)
    if assembled.stat().st_size != SIZE or digest(assembled) != SHA256:
        raise ValueError("Assembled checkpoint failed pinned size or SHA-256")
    os.replace(assembled, output)
    print(f"Verified {output} {SHA256}", flush=True)


if __name__ == "__main__":
    main()
