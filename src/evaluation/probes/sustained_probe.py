"""Sustained Attention Probe — performance vs context length."""
from __future__ import annotations
from typing import List, Dict
import numpy as np


def token_f1(prediction: str, ground_truth: str) -> float:
    pred = set(prediction.lower().split())
    gold = set(ground_truth.lower().split())
    if not pred or not gold:
        return 0.0
    common = pred & gold
    if not common:
        return 0.0
    p, r = len(common) / len(pred), len(common) / len(gold)
    return 2 * p * r / (p + r)


CONTEXT_SCALES = [256, 512, 1024, 2048]  # in words


class SustainedAttentionProbe:

    def build_stimulus(
        self,
        core_passage: str,
        question: str,
        target_fact: str,
        target_scale_words: int,
        filler_pool: List[str],
    ) -> Dict:
        core_words = core_passage.split()
        C = len(core_words)
        pad_needed = max(0, target_scale_words - C)

        # Build filler from pool
        filler_words: List[str] = []
        pool_words = " ".join(filler_pool).split()
        while len(filler_words) < pad_needed and pool_words:
            filler_words.extend(pool_words)
        filler_words = filler_words[:pad_needed]

        half = pad_needed // 2
        pre = filler_words[:half]
        post = filler_words[half:]

        all_words = pre + core_words + post
        t_start = len(pre)
        t_end = t_start + C

        prompt = (
            f"The following is a long document. Read carefully.\n\n"
            f"{' '.join(all_words)}\n\n"
            f"Based only on the document above, answer:\n{question}\nAnswer:"
        )

        return {
            "prompt": prompt,
            "tokens": all_words,
            "target_indices": list(range(t_start, t_end)),
            "context_length": len(all_words),
            "target_scale": target_scale_words,
        }

    def score_response(
        self,
        response: str,
        target_fact: str,
        attribution: np.ndarray,
        stimulus: Dict,
    ) -> Dict:
        exact = int(response.strip().lower() == target_fact.strip().lower())
        f1 = token_f1(response, target_fact)
        task_score = 0.5 * exact + 0.5 * f1

        t_idx = [i for i in stimulus["target_indices"] if i < len(attribution)]
        t_attr = float(np.mean(attribution[t_idx])) if t_idx else 0.0

        return {
            "task_score": task_score,
            "context_length": stimulus["context_length"],
            "target_attribution_mean": t_attr,
            "exact_match": exact,
            "f1": f1,
        }
