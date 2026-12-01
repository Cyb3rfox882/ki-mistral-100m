"""Lädt deutsche Wikipedia von Hugging Face und erzeugt eine Rohtext-Trainingsdatei (~250 MB)."""
import argparse
import time

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

FILE = "20231101.de/train-00003-of-00020.parquet"
TARGET = 250 * 1024 * 1024


def main():
    p = argparse.ArgumentParser(description="250 MB deutsche Wikipedia als Trainingsdaten laden")
    p.add_argument("--out", type=str, default="data/train_raw.txt")
    p.add_argument("--target-mb", type=int, default=250)
    args = p.parse_args()

    print("Lade Wikipedia-Datei von Hugging Face (~290 MB) ...")
    src = hf_hub_download(
        repo_id="wikimedia/wikipedia",
        filename=FILE,
        repo_type="dataset",
    )
    pf = pq.ParquetFile(src)

    target = args.target_mb * 1024 * 1024
    written = 0
    articles = 0
    t0 = time.time()
    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for rg in range(pf.num_row_groups):
            if written >= target:
                break
            tbl = pf.read_row_group(rg, columns=["title", "text"])
            for title, text in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
                text = text.strip()
                if not text or len(text) < 200:
                    continue
                chunk = f"{title}\n\n{text}\n\n"
                size = len(chunk.encode("utf-8"))
                if written + size > target:
                    break
                f.write(chunk)
                written += size
                articles += 1
    print(f"Fertig: {written/1e6:.1f} MB, {articles} Artikel, {time.time()-t0:.0f}s -> {args.out}")


if __name__ == "__main__":
    main()
