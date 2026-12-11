"""Trainer: Datenvorbereitung, Trainingsschleife, Checkpoints (mit Resume), Sampling."""
import argparse
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from model import build_model


class TextDataset(Dataset):
    def __init__(self, token_file, seq_len):
        data = torch.from_numpy(np.fromfile(token_file, dtype=np.uint16).astype(np.int64))
        n = max(0, (len(data) - 1) // seq_len * seq_len)
        self.x = data[:n].view(-1, seq_len)
        self.y = data[1 : n + 1].view(-1, seq_len)

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def encode_text(text, vocab_size):
    try:
        import tiktoken

        enc = tiktoken.get_encoding("gpt2")
        ids = enc.encode_ordinary(text)
        assert max(ids) < vocab_size
        return enc, ids
    except Exception:
        chars = sorted(set(text))
        stoi = {c: i for i, c in enumerate(chars)}
        return None, [stoi[c] for c in text]


def check_drive(out_dir):
    """Verhindert, dass Checkpoints still auf der lokalen Colab-Platte landen,
    obwohl der Zielpfad auf Google Drive zeigt, die Drive aber nicht eingebunden ist."""
    path = os.path.abspath(out_dir)
    if path.startswith("/content/drive") and not os.path.ismount("/content/drive"):
        raise SystemExit(
            "FEHLER: Google Drive ist NICHT eingebunden (/content/drive ist kein Mount). "
            "Zelle 1 erneut ausführen und die Anmeldung bis zum Ende bestätigen."
        )


class Trainer:
    def __init__(self, args, resume=True):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        check_drive(args.out_dir)
        os.makedirs(args.out_dir, exist_ok=True)
        self.ckpt_path = os.path.join(args.out_dir, "checkpoint.pt")
        self.model = build_model({"dropout": args.dropout}).to(self.device)
        n_total = self.model.num_params(non_embedding=False)
        print(
            f"Modell: {n_total/1e6:.1f}M Parameter | "
            f"Device: {self.device} | SeqLen: {args.seq_len}"
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
        )
        self.step = 0  # nächster auszuführender Step
        self.avg_loss = float("nan")
        self.saved_step = -1
        if resume:
            self.load_checkpoint()

    def model_config(self):
        return {
            "vocab_size": self.model.tok_emb.num_embeddings,
            "d_model": self.model.tok_emb.embedding_dim,
            "n_layers": len(self.model.blocks),
            "n_heads": self.model.blocks[0].attn.n_heads,
            "max_seq_len": self.model.max_seq_len,
        }

    def load_checkpoint(self):
        if not os.path.exists(self.ckpt_path):
            print("Kein Checkpoint gefunden – Training startet bei Step 0.")
            return
        ckpt = torch.load(self.ckpt_path, map_location=self.device, weights_only=True)
        mine = self.model_config()
        diff = {k: (v, mine[k]) for k, v in ckpt.get("config", {}).items() if k in mine and mine[k] != v}
        if diff:
            raise SystemExit(
                f"Checkpoint passt nicht zum Modell (Checkpoint, Modell): {diff}. "
                "Mit --fresh ohne Checkpoint neu starten."
            )
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step = int(ckpt["step"])
        self.saved_step = self.step
        loss = float(ckpt.get("loss", float("nan")))
        self.avg_loss = loss if loss > 0 else float("nan")
        print(f"Checkpoint geladen: {self.ckpt_path} -> weiter bei Step {self.step} (Loss damals {loss:.4f})")

    def lr_at(self, step):
        args = self.args
        decay = args.cosine_steps if args.cosine_steps > 0 else max(1, args.max_steps - args.warmup_steps)
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        if step >= args.warmup_steps + decay:
            return args.lr * 0.1
        progress = (step - args.warmup_steps) / decay
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    def _autocast(self):
        return torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda")

    def train(self, loader, val_loader=None):
        """Trainiert bis max_steps (Gesamtzahl inkl. bereits geladener Steps). True, wenn trainiert wurde."""
        args = self.args
        if self.step >= args.max_steps:
            print(
                f"Checkpoint steht schon bei Step {self.step} (max-steps {args.max_steps}). "
                "Nichts zu tun – für mehr Training --max-steps erhöhen."
            )
            return False
        if len(loader) == 0:
            raise SystemExit("Zu wenig Trainingsdaten für diese Batch-Size/SeqLen.")
        self.model.train()
        try:
            while self.step < args.max_steps:
                for x, y in loader:
                    if self.step >= args.max_steps:
                        break
                    lr = self.lr_at(self.step)
                    for g in self.optimizer.param_groups:
                        g["lr"] = lr
                    x, y = x.to(self.device), y.to(self.device)
                    with self._autocast():
                        _, loss = self.model(x, y)
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    self.optimizer.step()
                    if self.step % args.log_every == 0:
                        cur = loss.item()
                        self.avg_loss = cur if not self.avg_loss > 0 else 0.9 * self.avg_loss + 0.1 * cur
                        print(
                            f"step {self.step:6d} | loss {cur:.4f} | avg {self.avg_loss:.4f} | "
                            f"lr {lr:.2e} | {time.strftime('%H:%M:%S')}"
                        )
                    self.step += 1
                    if self.step % args.save_every == 0:
                        self.checkpoint(val_loader)
        except KeyboardInterrupt:
            print("\nAbbruch erkannt – speichere Checkpoint, bevor beendet wird ...")
            self.checkpoint(val_loader)
            raise SystemExit(0)
        return True

    @torch.no_grad()
    def evaluate(self, val_loader, max_batches=50):
        self.model.eval()
        total, n = 0.0, 0
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            with self._autocast():
                _, loss = self.model(x.to(self.device), y.to(self.device))
            total += loss.item()
            n += 1
        self.model.train()
        return total / n if n else float("nan")

    def checkpoint(self, val_loader=None):
        self.save()
        if val_loader is not None:
            print(f"Validation-Loss (Step {self.step}): {self.evaluate(val_loader):.4f}")

    def save(self):
        # Erst in eine temporäre Datei schreiben, dann umbenennen: bricht die Verbindung
        # mitten im Speichern ab, bleibt der alte Checkpoint heil.
        tmp = self.ckpt_path + ".tmp"
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": self.step,
                "loss": self.avg_loss,
                "config": self.model_config(),
            },
            tmp,
        )
        os.replace(tmp, self.ckpt_path)
        self.saved_step = self.step
        print(f"Checkpoint gespeichert: {self.ckpt_path} (step {self.step}, avg loss {self.avg_loss:.4f})")

    @torch.no_grad()
    def sample(self, prompt_ids, max_new_tokens=200, temperature=0.8, top_k=50):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
        return out[0].tolist()


def main():
    p = argparse.ArgumentParser(description="Trainer für das 100M-Parameter-Sprachmodell")
    p.add_argument("--data", type=str, help="Pfad zu einer .txt-Trainingsdatei")
    p.add_argument("--out-dir", type=str, default="checkpoints", help="Ordner für checkpoint.pt")
    p.add_argument("--token-dir", type=str, default="data", help="Lokaler Ordner für die Token-Dateien")
    p.add_argument("--fresh", action="store_true", help="Checkpoint ignorieren und bei Step 0 starten")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--cosine-steps", type=int, default=0, help="0 = bis max-steps")
    p.add_argument("--max-steps", type=int, default=10000, help="Gesamtzahl der Steps inkl. Resume")
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prompt", type=str, default="", help="Text zum Weiterschreiben nach dem Training")
    args = p.parse_args()

    trainer = Trainer(args, resume=bool(args.data) and not args.fresh)

    if not args.data:
        print("Kein --data angegeben: nur Selbsttest mit Zufallsdaten (1 Step).")
        x = torch.randint(0, 50257, (2, 32))
        _, loss = trainer.model(x, x)
        print(f"Selbsttest OK, Loss: {loss.item():.4f}")
        return

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    enc, ids = encode_text(text, 50257)
    if enc is None:
        raise SystemExit("tiktoken nicht installiert (pip install tiktoken) – wird für echte Daten benötigt.")
    tokens = np.asarray(ids, dtype=np.uint16)
    del text, ids

    os.makedirs(args.token_dir, exist_ok=True)
    split = int(0.95 * len(tokens))
    train_file = os.path.join(args.token_dir, "train.bin")
    val_file = os.path.join(args.token_dir, "val.bin")
    tokens[:split].tofile(train_file)
    tokens[split:].tofile(val_file)
    print(f"{len(tokens):,} Tokens codiert -> {train_file} (95 %) und {val_file} (5 %)")

    pin = trainer.device == "cuda"
    loader = DataLoader(
        TextDataset(train_file, args.seq_len), batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=pin, drop_last=True,
    )
    val_loader = DataLoader(
        TextDataset(val_file, args.seq_len), batch_size=args.batch_size, shuffle=False,
        num_workers=0, pin_memory=pin, drop_last=True,
    )
    print(f"{len(loader):,} Batches pro Epoche (Batch-Size {args.batch_size})")

    trained = trainer.train(loader, val_loader)
    if trained and trainer.saved_step != trainer.step:
        trainer.checkpoint(val_loader)

    if args.prompt:
        out_ids = trainer.sample(enc.encode_ordinary(args.prompt))
        print("Generiert:", enc.decode(out_ids))


if __name__ == "__main__":
    main()
