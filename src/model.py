"""OCR model wrappers with a common interface.

Every wrapper exposes
    recognize(images) -> list[OCRResult]
    score_candidates(image, texts) -> list[float]   (sum log P(text | image))  [if supported]

Confidence = exp(mean token log-prob of the best beam), i.e. the geometric-mean
token probability. This is a *model likelihood*, not a calibrated probability of
correctness; calibration is measured separately (ECE) and thresholds are fit on
validation data only.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image


@dataclass
class OCRResult:
    text: str
    confidence: float  # geometric-mean token prob of best hypothesis (nan if unavailable)
    beams: list[tuple[str, float]] = field(default_factory=list)  # (text, mean token logprob)
    min_token_prob: float = float("nan")


def _local_only(path: Path) -> bool:
    return Path(path).exists()


def configure_trocr_special_tokens(model, tok) -> None:
    """Pretrained TrOCR generates [</s>, text..., </s>] (start=eos=2, no <s>).

    We keep exactly that layout for fine-tuning and candidate scoring so the
    pretrained decoder prior is preserved.
    """
    gen = model.generation_config
    start = gen.decoder_start_token_id if gen.decoder_start_token_id is not None else tok.eos_token_id
    model.config.decoder_start_token_id = start
    model.config.pad_token_id = tok.pad_token_id
    model.config.eos_token_id = tok.eos_token_id
    gen.decoder_start_token_id = start
    gen.pad_token_id = tok.pad_token_id
    gen.eos_token_id = tok.eos_token_id


def trocr_label_ids(tok, texts: list[str], max_len: int = 32) -> list[list[int]]:
    """Target ids in generation layout: text tokens + eos (no bos)."""
    ids = tok(texts, add_special_tokens=False).input_ids
    return [x[: max_len - 1] + [tok.eos_token_id] for x in ids]


class TrOCRModel:
    """microsoft/trocr-* (VisionEncoderDecoder) — pretrained or fine-tuned."""

    name = "trocr"

    def __init__(self, checkpoint: str | Path, device=None, fp16: bool = False, num_beams: int = 5,
                 max_new_tokens: int = 24):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        from transformers.utils import logging as hf_logging

        hf_logging.set_verbosity_error()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        local = _local_only(Path(checkpoint))
        self.processor = TrOCRProcessor.from_pretrained(str(checkpoint), local_files_only=local)
        # low_cpu_mem_usage is NOT used: trocr-small leaves some weights on the meta device.
        self.model = VisionEncoderDecoderModel.from_pretrained(str(checkpoint), local_files_only=local)
        self.model.eval()
        self.fp16 = bool(fp16 and self.device.type == "cuda")
        if self.fp16:
            self.model.half()
        self.model.to(self.device)
        self.tok = self.processor.tokenizer
        configure_trocr_special_tokens(self.model, self.tok)
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens

    def n_params(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def _pixels(self, images: list[Image.Image]) -> torch.Tensor:
        px = self.processor(images=images, return_tensors="pt").pixel_values.to(self.device)
        return px.half() if self.fp16 else px

    @torch.no_grad()
    def recognize(self, images: list[Image.Image]) -> list[OCRResult]:
        px = self._pixels(images)
        nb = self.num_beams
        out = self.model.generate(
            px,
            num_beams=nb,
            num_return_sequences=nb,
            max_new_tokens=self.max_new_tokens,
            early_stopping=True,
            output_scores=True,
            return_dict_in_generate=True,
            length_penalty=1.0,
        )
        texts = self.tok.batch_decode(out.sequences, skip_special_tokens=True)
        scores = out.sequences_scores.float().cpu().numpy() if nb > 1 else None
        results = []
        for i in range(len(images)):
            beams = []
            for j in range(nb):
                k = i * nb + j
                s = float(scores[k]) if scores is not None else float("nan")
                beams.append((texts[k].strip(), s))
            # merge duplicate strings (different token paths) keeping best score
            seen: dict[str, float] = {}
            for t, s in beams:
                if t not in seen or s > seen[t]:
                    seen[t] = s
            beams = sorted(seen.items(), key=lambda kv: -kv[1])
            best_text, best_s = beams[0]
            results.append(OCRResult(best_text, float(np.exp(best_s)), beams))
        return results

    @torch.no_grad()
    def score_candidates(self, image: Image.Image, texts: list[str]) -> list[dict]:
        """Teacher-forced log-likelihood of each candidate text given the image."""
        if not texts:
            return []
        px = self._pixels([image])
        enc = self.model.encoder(pixel_values=px)
        hid = enc.last_hidden_state.expand(len(texts), -1, -1)
        ids = trocr_label_ids(self.tok, texts)
        L = max(len(x) for x in ids)
        pad = self.tok.pad_token_id
        lab = torch.tensor([x + [pad] * (L - len(x)) for x in ids], device=self.device)
        start = self.model.config.decoder_start_token_id
        dec_in = torch.cat([torch.full((len(texts), 1), start, device=self.device), lab[:, :-1]], 1)
        dec_in = dec_in.masked_fill(dec_in == -100, pad)
        logits = self.model.decoder(input_ids=dec_in, encoder_hidden_states=hid).logits.float()
        lp = torch.log_softmax(logits, -1).gather(-1, lab.unsqueeze(-1)).squeeze(-1)
        mask = torch.tensor([[1.0] * len(x) + [0.0] * (L - len(x)) for x in ids], device=self.device)
        tot = (lp * mask).sum(1)
        n = mask.sum(1)
        return [
            {"text": t, "logprob": float(a), "mean_logprob": float(a / b), "n_tokens": int(b),
             "min_token_prob": float(torch.exp((lp[i] + (1 - mask[i]) * 1e4).min()))}
            for i, (t, a, b) in enumerate(zip(texts, tot.cpu(), n.cpu()))
        ]


def gpu_mem_peak_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 2**20
    return float("nan")


def reset_gpu_peak() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


class Timer:
    def __enter__(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.dt = time.perf_counter() - self.t0
