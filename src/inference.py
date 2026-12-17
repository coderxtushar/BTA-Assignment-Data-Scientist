"""End-to-end inference pipeline used by predict.py."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from src.data import IMAGE_EXTS
from src.decoding import DecodingPolicy, SampleFeatures, generate_candidates, surface_forms
from src.lexicon import Lexicon, normalize_name
from src.preprocessing import apply_variant, load_image

log = logging.getLogger("medscript")


def load_ocr_model(checkpoint: Path, device, num_beams: int = 5):
    checkpoint = Path(checkpoint)
    if (checkpoint / "crnn_meta.json").exists():
        from src.crnn import CRNNModel

        return CRNNModel(checkpoint, device=device, num_beams=num_beams)
    if (checkpoint / "config.json").exists():
        from src.model import TrOCRModel

        return TrOCRModel(checkpoint, device=device, num_beams=num_beams)
    raise FileNotFoundError(
        f"No model found at {checkpoint}. Download/extract the released checkpoint there "
        "(see README 'Model weights') or pass --checkpoint."
    )


@dataclass
class PredictionRow:
    filename: str
    prediction: str          # '' = abstain / unreadable
    p_correct: float
    source: str              # lexicon | raw | abstain | unreadable
    raw: str


class Predictor:
    def __init__(self, checkpoint: Path, lexicon: Lexicon, device, policy: DecodingPolicy | None = None,
                 variant: str = "gray", num_beams: int = 5, k: int = 5, allow_abstain: bool = True,
                 operating_point: str | None = None):
        self.model = load_ocr_model(checkpoint, device, num_beams)
        self.lexicon = lexicon
        self.variant = variant
        self.k = k
        self.operating_point = "explicit"
        self.selector = None          # learned linear candidate selector (rl/bandit.py)
        self.train_freq: dict[str, int] = {}
        self.allow_abstain = allow_abstain
        if policy is None:
            pf = Path(checkpoint) / "decoding_policy.json"
            if pf.exists():
                payload = json.loads(pf.read_text(encoding="utf-8"))
                ops = payload.get("operating_points", {})
                op = operating_point or payload.get("default")
                if op and op in ops:
                    spec, self.operating_point = ops[op], op
                elif operating_point:
                    raise ValueError(f"operating point '{operating_point}' not in {sorted(ops)}")
                else:
                    spec, self.operating_point = payload["policy"], "policy"
                if spec.get("type") == "linear_selector":
                    from rl.bandit import LinearSoftmaxPolicy

                    self.selector = LinearSoftmaxPolicy.from_json(spec)
                    cf = Path(checkpoint) / "name_counts.json"
                    self.train_freq = json.loads(cf.read_text(encoding="utf-8")) if cf.exists() else {}
                    policy = DecodingPolicy(snap_margin=float("-inf"))  # unused by the selector path
                else:
                    policy = DecodingPolicy.from_json(spec)
            else:
                log.warning("no decoding_policy.json next to checkpoint; using raw OCR output, no abstention")
                policy, self.operating_point = DecodingPolicy(snap_margin=float("-inf")), "raw(default)"
        if not allow_abstain:
            policy = DecodingPolicy(policy.snap_margin, 0.0, policy.calibrator_coef, policy.calibrator_intercept, None)
        self.policy = policy

    def record(self, img) -> dict:
        """Beams + model-scored lexicon candidates for one image (no labels involved)."""
        res = self.model.recognize([img])[0]
        names = generate_candidates([b[0] for b in res.beams], self.lexicon, k=self.k)
        forms, owner = [], []
        for n in names:
            for s in surface_forms(n, self.lexicon):
                forms.append(s)
                owner.append(n)
        best: dict[str, float] = {}
        if forms and hasattr(self.model, "score_candidates"):
            for o, sc in zip(owner, self.model.score_candidates(img, forms)):
                best[o] = max(best.get(o, -1e9), sc["mean_logprob"])
        return {"beams": res.beams, "cands": sorted(best.items(), key=lambda kv: -kv[1]),
                "raw_in_lexicon": normalize_name(res.text) in self.lexicon.canonical}

    def features(self, img) -> SampleFeatures:
        return SampleFeatures.from_record(self.record(img))

    def _select(self, name: str, rec: dict) -> tuple[str, float, str]:
        """Learned selector decision -> (display prediction or '', P(action), source)."""
        from rl.environment import episode_from_record, episode_observation

        ep = episode_from_record({"filename": name, **rec}, self.lexicon)
        obs = episode_observation(ep, self.train_freq)
        probs = self.selector.probs(obs)
        if not self.allow_abstain:
            probs[-1] = 0.0
        a = int(probs.argmax())
        if a >= len(ep.candidates):
            return "", float(probs[a]), "abstain"
        cand = ep.candidates[a]
        if cand in self.lexicon.canonical:
            return self.lexicon.display(cand), float(probs[a]), "selector:lexicon"
        surface = next((t for t, _ in rec["beams"] if normalize_name(t) == cand), cand)
        return surface, float(probs[a]), "selector:raw"

    def predict_path(self, path: Path) -> PredictionRow:
        img = load_image(path)
        if img is None:
            log.warning("unreadable image: %s -> empty prediction", path.name)
            return PredictionRow(path.name, "", 0.0, "unreadable", "")
        rec = self.record(apply_variant(img, self.variant))
        raw = rec["beams"][0][0] if rec["beams"] else ""
        if self.selector is not None:
            pred, p, src = self._select(path.name, rec)
        else:
            pred, p, src = self.policy.decode(SampleFeatures.from_record(rec), self.lexicon)
        return PredictionRow(path.name, pred, p, src, raw)


def list_input_images(folder: Path) -> tuple[list[Path], list[Path]]:
    """(image files, skipped non-image files), sorted by filename, non-recursive."""
    files = sorted((p for p in Path(folder).iterdir() if p.is_file()), key=lambda p: p.name)
    imgs = [p for p in files if p.suffix.lower() in IMAGE_EXTS]
    other = [p for p in files if p.suffix.lower() not in IMAGE_EXTS]
    return imgs, other
