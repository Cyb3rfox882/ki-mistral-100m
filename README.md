# ki-mistral-100m

GPT-artiges Sprachmodell mit **103M Parametern** (reines PyTorch) inkl. Trainer und Datenaufbereitung.

## Architektur
- 9 Layer, d_model 768, 12 Attention-Köpfe, Kontextlänge 1024
- GPT-2-Tokenizer (tiktoken), Vokabular 50257
- Embeddings mit Ausgabeschicht geteilt

## Installation
```bash
pip install torch numpy tiktoken pyarrow huggingface_hub
```

## 1. Trainingsdaten (~250 MB deutsche Wikipedia)
```bash
python prepare_data.py
```
Erzeugt `data/train_raw.txt` (~250 MB). Artikel über Orte (Gemeinden, Städte, Landkreise, Ortsteile …)
und „Liste …"-Artikel werden herausgefiltert; mit `--keep-places` bleiben sie drin. Reicht ein
Wikipedia-Shard nach dem Filtern nicht für das Ziel, wird automatisch der nächste geladen.

## 2. Training
```bash
python train.py --data data/train_raw.txt --batch-size 8 --max-steps 10000
```
- Checkpoints landen in `checkpoints/` (`--out-dir`), geschrieben wird atomar (erst `.tmp`, dann Umbenennen)
- **Resume:** Liegt dort ein `checkpoint.pt`, geht das Training automatisch bei dessen Step weiter
  (Modell, Optimizer und Step werden geladen). `--max-steps` ist die Gesamtzahl der Steps.
  `--fresh` ignoriert den Checkpoint und startet bei Step 0.
- Bei Abbruch (Strg+C / „Ausführung unterbrechen" in Colab) wird vor dem Beenden gespeichert
- Alle `--save-every` Steps wird zusätzlich der Validation-Loss auf den letzten 5 % der Daten ausgegeben
- Zeigt `--out-dir` nach `/content/drive` und die Drive ist nicht eingebunden, bricht das Skript ab
- Auf NVIDIA-GPU wird automatisch Mixed Precision (bf16) genutzt
- Mit `--prompt "Einstiegstext"` generiert das Modell nach dem Training weiter

## Selbsttest ohne Daten
```bash
python train.py
```
