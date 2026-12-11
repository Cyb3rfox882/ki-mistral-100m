"""Lädt deutsche Wikipedia von Hugging Face und erzeugt eine Rohtext-Trainingsdatei (~250 MB).

Artikel über Orte (Gemeinden, Städte, Ortsteile, Landkreise ...) und "Liste ..."-Artikel
werden standardmäßig herausgefiltert, damit das Modell nicht nur Ortsbeschreibungen lernt.
Mit --keep-places bleiben sie drin.
"""
import argparse
import os
import re
import time

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

REPO = "wikimedia/wikipedia"
SHARD = "20231101.de/train-{:05d}-of-00020.parquet"
FIRST_SHARD = 3
N_SHARDS = 20

# Ortsbegriffe, auch als Wortende ("Ortsgemeinde", "Kreisstadt", "Hansestadt" ...)
_PLACE_NOUN = (
    r"\w*(?:gemeinde|stadt|dorf|ortsteil|ortschaft|landkreis|stadtteil|stadtbezirk|"
    r"stadtkreis|weiler|wüstung|siedlung|kommune|verwaltungsgemeinschaft)"
)
# Einleitungssatz in den ersten Zeichen: "X ist eine (kleine) Gemeinde im Landkreis ..."
LEAD_RE = re.compile(rf"\b(?:ist|sind|war|waren)\s+(?:\w+\s+){{0,4}}?{_PLACE_NOUN}\b", re.IGNORECASE)
# Typische Wörter aus Ortsartikeln, für die Dichte im ganzen Text
DENSITY_RE = re.compile(
    r"\b(?:Einwohner\w*|Gemeinde\w*|Ortsteil\w*|Landkreis\w*|Bürgermeister\w*|Stadtteil\w*|"
    r"Ortsgemeinde\w*|Verwaltungsgemeinschaft|Postleitzahl|Kfz-Kennzeichen|Eingemeindung\w*)",
    re.IGNORECASE,
)


def is_place_article(title, text):
    if title.startswith("Liste "):
        return True
    if LEAD_RE.search(text[:300]):
        return True
    hits = len(DENSITY_RE.findall(text))
    return hits >= 3 and hits * 1000 / len(text) >= 3.0


def main():
    p = argparse.ArgumentParser(description="250 MB deutsche Wikipedia als Trainingsdaten laden")
    p.add_argument("--out", type=str, default="data/train_raw.txt")
    p.add_argument("--target-mb", type=int, default=250)
    p.add_argument("--keep-places", action="store_true", help="Orts- und Listenartikel NICHT herausfiltern")
    args = p.parse_args()

    target = args.target_mb * 1024 * 1024
    written = 0
    articles = 0
    skipped = 0
    done = False
    t0 = time.time()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        # Ein Shard hat ~290 MB Parquet (deutlich mehr Rohtext); reicht er nach dem Filtern
        # nicht für das Ziel, geht es automatisch mit dem nächsten Shard weiter.
        for shard_no in range(FIRST_SHARD, N_SHARDS):
            if done:
                break
            print(f"Lade Wikipedia-Shard {shard_no} von Hugging Face (~250-300 MB) ...")
            src = hf_hub_download(repo_id=REPO, filename=SHARD.format(shard_no), repo_type="dataset")
            pf = pq.ParquetFile(src)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["title", "text"])
                for title, text in zip(tbl.column("title").to_pylist(), tbl.column("text").to_pylist()):
                    text = text.strip()
                    if len(text) < 200:
                        continue
                    if not args.keep_places and is_place_article(title, text):
                        skipped += 1
                        continue
                    chunk = f"{title}\n\n{text}\n\n"
                    size = len(chunk.encode("utf-8"))
                    if written + size > target:
                        done = True
                        break
                    f.write(chunk)
                    written += size
                    articles += 1
                if done:
                    break
    total = articles + skipped
    share = 100 * skipped / total if total else 0
    print(
        f"Fertig: {written/1e6:.1f} MB, {articles} Artikel behalten, "
        f"{skipped} Orts-/Listenartikel übersprungen ({share:.0f} % der geprüften), "
        f"{time.time()-t0:.0f}s -> {args.out}"
    )


if __name__ == "__main__":
    main()
