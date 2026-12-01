"""Trainer: Datenvorbereitung, Trainingsschleife, Checkpoints, Sampling."""
import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader, Dataset

from model import build_model


class TextDataset(Dataset):
    def __init__(self, token_file, seq_len):
        data = torch.tensor(
            __import__("numpy").fromfile(token_file, dtype=np_dtype()), dtype=torch.long
        )
        n = (len(data) - 1) // seq_len * seq_len
        self.x = data[:n].view(-1, seq_len)
        self.y = data[1 : n + 1].view(-1, seq_len)

    def __len__(self):
        return self.x.size(0)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def np_dtype():
    import numpy

    return numpy.uint16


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


class Trainer:
    def __init__(self, args):
        self.args = args
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        os.makedirs(args.out_dir, exist_ok=True)
        self.model = build_model({"dropout": args.dropout}).to(self.device)
        n_total = self.model.num_params(non_embedding=False)
        print(
            f"Modell: {n_total/1e6:.1f}M Parameter | "
            f"Device: {self.device} | SeqLen: {args.seq_len}"
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=args.weight_decay
        )

    def lr_at(self, step):
        args = self.args
        if step < args.warmup_steps:
            return args.lr * (step + 1) / args.warmup_steps
        if step > args.max_steps - args.cosine_steps:
            return args.lr * 0.1
        progress = (step - args.warmup_steps) / max(1, args.cosine_steps)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))

    def train_epoch(self, loader, epoch):
        self.model.train()
        for step, (x, y) in enumerate(loader):
            step += epoch * len(loader)
            if step >= self.args.max_steps:
                return
            lr = self.lr_at(step)
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            x, y = x.to(self.device), y.to(self.device)
            with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
                _, loss = self.model(x, y)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            if step % self.args.log_every == 0:
                print(
                    f"step {step:6d} | loss {loss.item():.4f} | lr {lr:.2e} | "
                    f"{time.strftime('%H:%M:%S')}"
                )
            if step > 0 and step % self.args.save_every == 0:
                self.save(step, loss.item())

    def save(self, step, loss):
        path = os.path.join(self.args.out_dir, "checkpoint.pt")
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "step": step,
                "loss": loss,
                "config": {
                    "vocab_size": self.model.tok_emb.num_embeddings,
                    "d_model": self.model.tok_emb.embedding_dim,
                    "n_layers": len(self.model.blocks),
                    "n_heads": self.model.blocks[0].attn.n_heads,
                    "max_seq_len": self.model.max_seq_len,
                },
            },
            path,
        )
        print(f"Checkpoint gespeichert: {path} (step {step}, loss {loss:.4f})")

    @torch.no_grad()
    def sample(self, prompt_ids, max_new_tokens=200, temperature=0.8, top_k=50):
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        out = self.model.generate(idx, max_new_tokens, temperature=temperature, top_k=top_k)
        return out[0].tolist()


def main():
    p = argparse.ArgumentParser(description="Trainer für das 100M-Parameter-Sprachmodell")
    p.add_argument("--data", type=str, help="Pfad zu einer .txt-Trainingsdatei")
    p.add_argument("--out-dir", type=str, default="checkpoints")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--cosine-steps", type=int, default=5000)
    p.add_argument("--max-steps", type=int, default=10000)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prompt", type=str, default="", help="Text zum Weiterschreiben nach dem Training")
    args = p.parse_args()

    trainer = Trainer(args)

    if not args.data:
        print("Kein --data angegeben: nur Selbsttest mit Zufallsdaten (1 Step).")
        x = torch.randint(0, 50257, (2, 32))
        _, loss = trainer.model(x, x)
        print(f"Selbsttest OK, Loss: {loss.item():.4f}")
        return

    import numpy

    with open(args.data, "r", encoding="utf-8") as f:
        text = f.read()
    enc, ids = encode_text(text, 50257)
    if enc is None:
        raise SystemExit("tiktoken nicht installiert (pip install tiktoken) – wird für echte Daten benötigt.")
    tokens = numpy.asarray(ids, dtype=numpy.uint16)
    token_file = os.path.join(args.out_dir, "train.bin")
    tokens.tofile(token_file)
    print(f"{len(ids):,} Tokens codiert -> {token_file}")

    split = int(0.95 * len(tokens))
    numpy.asarray(ids[:split], dtype=numpy.uint16).tofile(os.path.join(args.out_dir, "val.bin"))
    dataset = TextDataset(token_file, args.seq_len)
    loader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True,
    )
    print(f"{len(dataset):,} Sequenzen pro Epoche (Batch-Size {args.batch_size})")

    for epoch in range(args.epochs):
        trainer.train_epoch(loader, epoch)
    trainer.save(trainer.args.max_steps, 0.0)

    if args.prompt:
        enc2 = enc
        out_ids = trainer.sample(enc2.encode_ordinary(args.prompt))
        print("Generiert:", enc2.decode(out_ids))


if __name__ == "__main__":
    main()
