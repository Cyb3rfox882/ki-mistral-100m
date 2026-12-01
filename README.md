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
Erzeugt `data/train_raw.txt` (~250 MB, ~67.000 Artikel).

## 2. Training
```bash
python train.py --data data/train_raw.txt --batch-size 8 --max-steps 10000
```
- Checkpoints landen in `checkpoints/`
- Auf NVIDIA-GPU wird automatisch Mixed Precision (bf16) genutzt
- Mit `--prompt "Einstiegstext"` generiert das Modell nach dem Training weiter

## Selbsttest ohne Daten
```bash
python train.py
```
