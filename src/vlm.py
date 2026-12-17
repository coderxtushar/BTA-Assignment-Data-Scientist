"""Open-weight vision-language model wrappers (zero-shot) for the comparison.

Both produce a single constrained line of text. Confidence = exp(mean token
log-prob) of the greedy output. No candidate rescoring is implemented for the
VLMs (lexicon matching for them falls back to edit distance only).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image

from src.model import OCRResult

_CLEAN = re.compile(r"^[\s\"'`*.:-]+|[\s\"'`*]+$")


def clean_vlm_output(text: str) -> str:
    """Constrain free-form VLM output to one medicine-name line."""
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = re.sub(r"(?i)^(the )?(handwritten )?(text|word|medicine( name)?)( is| reads)?\s*[:\-]?\s*", "", line)
    return _CLEAN.sub("", line).strip()


def _mean_logprob(model, out, n_prompt: int) -> float:
    scores = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
    s = scores[torch.isfinite(scores)]
    return float(s.mean()) if s.numel() else float("-inf")


class Florence2Model:
    """microsoft/Florence-2-base with the <OCR> task prompt (trust_remote_code)."""

    name = "florence2"

    def __init__(self, checkpoint: str | Path, device=None):
        from transformers import AutoModelForCausalLM, AutoProcessor
        from transformers.dynamic_module_utils import get_imports

        def _no_flash(filename):
            imps = get_imports(filename)
            return [i for i in imps if i != "flash_attn"]

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        with patch("transformers.dynamic_module_utils.get_imports", _no_flash):
            self.model = AutoModelForCausalLM.from_pretrained(
                str(checkpoint), trust_remote_code=True, local_files_only=True,
                attn_implementation="eager", torch_dtype=torch.float32,
            ).eval().to(self.device)
        self.proc = AutoProcessor.from_pretrained(str(checkpoint), trust_remote_code=True, local_files_only=True)

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def recognize(self, images: list[Image.Image]) -> list[OCRResult]:
        res = []
        for img in images:
            inp = self.proc(text="<OCR>", images=img, return_tensors="pt").to(self.device)
            out = self.model.generate(
                input_ids=inp["input_ids"], pixel_values=inp["pixel_values"], max_new_tokens=24,
                num_beams=1, do_sample=False, output_scores=True, return_dict_in_generate=True,
            )
            txt = self.proc.batch_decode(out.sequences, skip_special_tokens=True)[0]
            txt = clean_vlm_output(txt)
            lp = _mean_logprob(self.model, out, 0)
            res.append(OCRResult(txt, math.exp(lp) if math.isfinite(lp) else 0.0, [(txt, lp)]))
        return res


class Qwen2VLModel:
    """Qwen/Qwen2-VL-2B-Instruct, 4-bit NF4 (bitsandbytes) to fit a 4 GB GPU."""

    name = "qwen2vl"
    PROMPT = (
        "This image is a crop of one handwritten medicine name from a prescription, "
        "possibly followed by a strength or dosage form. Transcribe exactly what is written. "
        "Answer with the transcription only, on one line, no explanation."
    )

    def __init__(self, checkpoint: str | Path, device=None, max_pixels: int = 448 * 448):
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

        self.device = device or torch.device("cuda")
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                   bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            str(checkpoint), quantization_config=quant, device_map={"": 0}, local_files_only=True,
            torch_dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation="eager",
        ).eval()
        self.proc = AutoProcessor.from_pretrained(str(checkpoint), local_files_only=True,
                                                  min_pixels=128 * 28 * 28, max_pixels=max_pixels)

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def recognize(self, images: list[Image.Image]) -> list[OCRResult]:
        res = []
        for img in images:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.PROMPT}]}]
            prompt = self.proc.apply_chat_template(msgs, add_generation_prompt=True)
            inp = self.proc(text=[prompt], images=[img], return_tensors="pt").to(self.model.device)
            out = self.model.generate(**inp, max_new_tokens=16, do_sample=False, num_beams=1,
                                      output_scores=True, return_dict_in_generate=True)
            gen = out.sequences[:, inp["input_ids"].shape[1]:]
            txt = clean_vlm_output(self.proc.batch_decode(gen, skip_special_tokens=True)[0])
            lp = _mean_logprob(self.model, out, inp["input_ids"].shape[1])
            res.append(OCRResult(txt, math.exp(lp) if math.isfinite(lp) else 0.0, [(txt, lp)]))
        return res
