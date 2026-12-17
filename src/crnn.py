"""CRNN + CTC handwritten word recogniser (trained from scratch on the supplied data).

Targets are case-folded (evaluation is case-insensitive and annotator
capitalisation is inconsistent). CTC gives the exact likelihood of any string,
so lexicon candidates are rescored with the same model.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.model import OCRResult
from src.preprocessing import to_line_tensor

H, W = 64, 256


class Charset:
    def __init__(self, chars: str):
        self.chars = chars
        self.idx = {c: i + 1 for i, c in enumerate(chars)}  # 0 = blank

    def __len__(self):
        return len(self.chars) + 1

    def encode(self, text: str) -> list[int]:
        return [self.idx[c] for c in text.casefold() if c in self.idx]

    def decode(self, ids) -> str:
        return "".join(self.chars[i - 1] for i in ids if 0 < i <= len(self.chars))


def _block(cin, cout, pool):
    layers = [nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool2d(pool))
    return layers


class CRNN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.cnn = nn.Sequential(
            *_block(1, 64, (2, 2)),          # 32x128
            *_block(64, 128, (2, 2)),        # 16x64
            *_block(128, 256, None),
            *_block(256, 256, (2, 1)),       # 8x64
            *_block(256, 384, None),
            *_block(384, 384, (2, 1)),       # 4x64
            *_block(384, 384, (4, 1)),       # 1x64
        )
        self.drop = nn.Dropout(dropout)
        self.rnn = nn.LSTM(384, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(2 * hidden, n_classes)

    def forward(self, x):  # x: B,1,H,W -> logits B,T,C
        f = self.cnn(x).squeeze(2).transpose(1, 2)  # B,T,384
        f, _ = self.rnn(self.drop(f))
        return self.fc(self.drop(f))


def ctc_prefix_beam_search(logp: np.ndarray, beam: int = 5, prune: float = -12.0):
    """logp: T x C natural-log probabilities (blank=0). Returns [(ids, logp)]."""
    beams = {(): (0.0, -math.inf)}  # prefix -> (log p_blank, log p_nonblank)

    def lse(*xs):
        m = max(xs)
        return m if m == -math.inf else m + math.log(sum(math.exp(x - m) for x in xs))

    for t in range(logp.shape[0]):
        nxt: dict = {}
        row = logp[t]
        cand_c = [c for c in range(len(row)) if row[c] > prune]
        for prefix, (pb, pnb) in beams.items():
            for c in cand_c:
                p = row[c]
                if c == 0:
                    b, nb = nxt.get(prefix, (-math.inf, -math.inf))
                    nxt[prefix] = (lse(b, pb + p, pnb + p), nb)
                    continue
                last = prefix[-1] if prefix else None
                np_ = prefix + (c,)
                b, nb = nxt.get(np_, (-math.inf, -math.inf))
                if c == last:
                    nxt[np_] = (b, lse(nb, pb + p))
                    b2, nb2 = nxt.get(prefix, (-math.inf, -math.inf))
                    nxt[prefix] = (b2, lse(nb2, pnb + p))
                else:
                    nxt[np_] = (b, lse(nb, pb + p, pnb + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -lse(*kv[1]))[:beam])
    return [(list(k), lse(*v)) for k, v in beams.items()]


class CRNNModel:
    name = "crnn"

    def __init__(self, checkpoint: str | Path, device=None, num_beams: int = 5):
        checkpoint = Path(checkpoint)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        meta = json.loads((checkpoint / "crnn_meta.json").read_text(encoding="utf-8"))
        self.charset = Charset(meta["charset"])
        self.model = CRNN(len(self.charset), hidden=meta.get("hidden", 256))
        state = torch.load(checkpoint / "crnn.pt", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval().to(self.device)
        self.num_beams = num_beams

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _logp(self, images: list[Image.Image]) -> torch.Tensor:
        x = torch.from_numpy(np.stack([to_line_tensor(im, H, W) for im in images]))[:, None]
        return F.log_softmax(self.model(x.to(self.device)).float(), -1)  # B,T,C

    def _nll(self, logp_tc: torch.Tensor, texts: list[str]) -> list[float]:
        """Exact -log P(text | image) under CTC for each text (one image)."""
        T = logp_tc.shape[0]
        tg = [self.charset.encode(t) for t in texts]
        ok = [len(t) > 0 for t in tg]
        lp = logp_tc[:, None, :].expand(T, len(texts), -1)
        targets = torch.tensor([i for t in tg for i in (t or [1])], dtype=torch.long)
        tl = torch.tensor([max(1, len(t)) for t in tg], dtype=torch.long)
        il = torch.full((len(texts),), T, dtype=torch.long)
        nll = F.ctc_loss(lp.cpu(), targets, il, tl, blank=0, reduction="none", zero_infinity=False)
        return [float(v) if o else float("inf") for v, o in zip(nll.tolist(), ok)]

    @torch.no_grad()
    def recognize(self, images: list[Image.Image]) -> list[OCRResult]:
        logp = self._logp(images).cpu()
        out = []
        for b in range(len(images)):
            hyps = ctc_prefix_beam_search(logp[b].numpy(), beam=self.num_beams)
            texts = [self.charset.decode(ids) for ids, _ in hyps]
            texts = list(dict.fromkeys(t for t in texts if t)) or [""]
            nll = self._nll(logp[b], texts) if texts[0] else [float("inf")]
            beams = sorted(
                ((t, -n / (len(self.charset.encode(t)) + 1)) for t, n in zip(texts, nll)),
                key=lambda kv: -kv[1],
            )
            best_t, best_s = beams[0]
            out.append(OCRResult(best_t, float(math.exp(best_s)) if math.isfinite(best_s) else 0.0, beams))
        return out

    @torch.no_grad()
    def score_candidates(self, image: Image.Image, texts: list[str]) -> list[dict]:
        if not texts:
            return []
        logp = self._logp([image])[0].cpu()
        nll = self._nll(logp, texts)
        res = []
        for t, n in zip(texts, nll):
            L = len(self.charset.encode(t)) + 1
            res.append({"text": t, "logprob": -n, "mean_logprob": -n / L, "n_tokens": L})
        return res
