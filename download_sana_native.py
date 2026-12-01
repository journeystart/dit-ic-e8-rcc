"""
Download ONLY the native pretrained transformer + vae + scheduler of
Efficient-Large-Model/Sana_600M_1024px_diffusers (skipping the 5GB Gemma text_encoder!)
into E:\AI\models\0_modles_parameter\Sana_600M_1024px_native using multi-threaded resume.
"""

import os
import json
import time
import argparse
import threading
import requests

REPO = "Efficient-Large-Model/Sana_600M_1024px_diffusers"
MIRROR = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
OUT_ROOT = r"E:\AI\models\0_modles_parameter\Sana_600M_1024px_native"
HEADERS = {"User-Agent": "Mozilla/5.0 SanaDownloader/1.0"}


def fetch_json(url):
    r = requests.get(url, headers=HEADERS, timeout=20, allow_redirects=True)
    r.raise_for_status()
    return r.json()


def download_seg(url, seg_path, start, end, lock, state, errors, sid):
    exp_len = end - start + 1
    existing = os.path.getsize(seg_path) if os.path.exists(seg_path) else 0
    if existing > exp_len:
        existing = 0
        open(seg_path, "wb").close()
    if existing > 0:
        with lock:
            state["dl"] += existing
    if existing == exp_len:
        return
    cur = start + existing
    retries = 0
    while cur <= end:
        prev = cur
        try:
            with requests.get(
                url,
                headers={**HEADERS, "Range": f"bytes={cur}-{end}"},
                stream=True,
                timeout=30,
                allow_redirects=True,
            ) as resp:
                resp.raise_for_status()
                mode = "ab" if cur > start else "wb"
                with open(seg_path, mode) as f:
                    for buf in resp.iter_content(chunk_size=262144):
                        if not buf:
                            continue
                        rem = end - cur + 1
                        if len(buf) > rem:
                            buf = buf[:rem]
                        f.write(buf)
                        cur += len(buf)
                        with lock:
                            state["dl"] += len(buf)
                        if cur > end:
                            break
            if cur > prev:
                retries = 0
            if cur <= end:
                raise RuntimeError("early close")
        except Exception as e:
            if cur > prev:
                retries = 0
            else:
                retries += 1
            if retries > 25:
                with lock:
                    errors.append(f"seg {sid}: {e}")
                return
            time.sleep(min(2 * max(retries, 1), 10))
            cur = start + (os.path.getsize(seg_path) if os.path.exists(seg_path) else 0)


def download_file(rel_path, size_bytes, num_threads=8):
    dest = os.path.join(OUT_ROOT, rel_path.replace("/", os.sep))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and (size_bytes is None or os.path.getsize(dest) == size_bytes):
        print(f"[Skip] {rel_path} already exists ({os.path.getsize(dest)} bytes).", flush=True)
        return

    url = f"{MIRROR}/{REPO}/resolve/main/{rel_path}"
    if size_bytes is None or size_bytes < 8 * 1024 * 1024:
        print(f"[DL] {rel_path} ...", flush=True)
        r = requests.get(url, headers=HEADERS, timeout=60, allow_redirects=True)
        r.raise_for_status()
        with open(dest, "wb") as f:
            f.write(r.content)
        print(f"[OK] {rel_path} ({os.path.getsize(dest)} bytes)", flush=True)
        return

    print(f"[DL-MT] {rel_path} ({size_bytes/(1024**3):.2f} GiB, {num_threads} threads) ...", flush=True)
    part = size_bytes // num_threads
    lock = threading.Lock()
    state = {"dl": 0}
    errors, threads, segs = [], [], []
    for i in range(num_threads):
        s = i * part
        e = (size_bytes - 1) if i == num_threads - 1 else (i + 1) * part - 1
        sp = f"{dest}.seg{i:02d}"
        segs.append(sp)
        threads.append(threading.Thread(target=download_seg, args=(url, sp, s, e, lock, state, errors, i), daemon=True))
    init_b = sum(os.path.getsize(p) for p in segs if os.path.exists(p))
    t0 = time.time()
    for t in threads:
        t.start()
    while any(t.is_alive() for t in threads):
        time.sleep(5.0)
        with lock:
            dl = state["dl"]
            ec = len(errors)
        if ec:
            break
        el = max(time.time() - t0, 1e-3)
        spd = max(dl - init_b, 0) / el / (1024 ** 2)
        eta = (size_bytes - dl) / max((dl - init_b) / el, 1.0)
        print(f"  [{os.path.basename(rel_path)}] {dl*100/size_bytes:5.1f}% ({dl/(1024**3):.2f}/{size_bytes/(1024**3):.2f} GiB) @ {spd:.2f} MB/s, ETA {int(eta)}s", flush=True)
    for t in threads:
        t.join()
    if errors:
        raise RuntimeError("; ".join(errors))
    tmp = dest + ".merging"
    with open(tmp, "wb") as out_f:
        for sp in segs:
            with open(sp, "rb") as in_f:
                while True:
                    b = in_f.read(4 * 1024 * 1024)
                    if not b:
                        break
                    out_f.write(b)
    if os.path.getsize(tmp) != size_bytes:
        raise RuntimeError(f"Size mismatch for {rel_path}: {os.path.getsize(tmp)} != {size_bytes}")
    os.replace(tmp, dest)
    for sp in segs:
        try:
            os.remove(sp)
        except OSError:
            pass
    print(f"[Verified] {rel_path} complete ({size_bytes} bytes).", flush=True)


def main():
    global MIRROR, OUT_ROOT
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default=OUT_ROOT)
    parser.add_argument("--endpoint", type=str, default=MIRROR, help="https://huggingface.co (Colab) or https://hf-mirror.com (CN)")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()
    OUT_ROOT = args.out_dir
    MIRROR = args.endpoint.rstrip("/")

    api_url = f"{MIRROR}/api/models/{REPO}/tree/main"
    print(f"Querying {REPO} file tree from {MIRROR} ...", flush=True)
    try:
        _ = fetch_json(f"{api_url}/scheduler")
    except Exception:
        if "huggingface.co" in MIRROR:
            MIRROR = "https://hf-mirror.com"
            api_url = f"{MIRROR}/api/models/{REPO}/tree/main"
            print(f"[Fallback] Switched to mirror {MIRROR}", flush=True)
    wanted_dirs = ["transformer", "vae", "scheduler"]
    files = []
    for sub in wanted_dirs:
        items = fetch_json(f"{api_url}/{sub}")
        for it in items:
            if it.get("type") == "file":
                rpath = it["path"]
                # Prefer fp16 safetensors if available? Wait: load standard safetensors (or fp16 if only fp16 exists)
                # Skip duplicate non-bf16/fp16 variants if standard safetensors exists, or prefer fp16 to save bandwidth!
                sz = it.get("lfs", {}).get("size") or it.get("size")
                files.append((rpath, sz))

    # Print all discovered files first
    print("Discovered files in transformer/vae/scheduler:")
    for rp, sz in files:
        print(f"  {rp} ({(sz or 0)/(1024**2):.1f} MB)")

    # Filter: for each subfolder, if fp16 safetensors exists, pick fp16/bf16 variant + config.json to save download time!
    # Wait: check whether transformer has diffusion_pytorch_model.fp16.safetensors vs diffusion_pytorch_model.safetensors
    selected = []
    for sub in wanted_dirs:
        sub_files = [(rp, sz) for rp, sz in files if rp.startswith(sub + "/")]
        has_fp16 = any(".fp16.safetensors" in rp for rp, _ in sub_files)
        has_bf16 = any(".bf16.safetensors" in rp for rp, _ in sub_files)
        for rp, sz in sub_files:
            if rp.endswith(".json"):
                selected.append((rp, sz))
            elif rp.endswith(".safetensors"):
                if has_bf16:
                    if ".bf16.safetensors" in rp:
                        selected.append((rp, sz))
                elif has_fp16:
                    if ".fp16.safetensors" in rp:
                        selected.append((rp, sz))
                else:
                    if ".fp16." not in rp and ".bf16." not in rp:
                        selected.append((rp, sz))

    total_gb = sum((sz or 0) for _, sz in selected) / (1024 ** 3)
    print(f"\nSelected {len(selected)} files (total {total_gb:.2f} GiB):", flush=True)
    for rp, sz in selected:
        print(f"  -> {rp} ({(sz or 0)/(1024**2):.1f} MB)", flush=True)

    os.makedirs(OUT_ROOT, exist_ok=True)
    for rp, sz in selected:
        download_file(rp, sz, num_threads=args.threads)
    print(f"\nALL NATIVE SANA-600M WEIGHTS READY AT: {OUT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
