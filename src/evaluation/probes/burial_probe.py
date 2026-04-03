"""Burial Robustness Probe — critical fact buried at 8 positions in noise."""
from __future__ import annotations
from typing import List, Dict
import numpy as np


BURIAL_POSITIONS = [0.0, 0.14, 0.28, 0.42, 0.56, 0.70, 0.86, 1.0]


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


class BurialRobustnessProbe:

    def build_stimulus(
        self,
        critical_fact: str,
        question: str,
        noise_pool: List[str],
        target_length_words: int,
        burial_position: float,
    ) -> Dict:
        fact_words = critical_fact.split()
        F = len(fact_words)
        noise_needed = max(0, target_length_words - F)

        # Build noise from pool
        pool_words = " ".join(noise_pool).split()
        noise_words: List[str] = []
        while len(noise_words) < noise_needed and pool_words:
            noise_words.extend(pool_words)
        noise_words = noise_words[:noise_needed]

        # Insert fact at burial position
        bury_at = int(burial_position * len(noise_words))
        all_words = noise_words[:bury_at] + fact_words + noise_words[bury_at:]

        fact_indices = list(range(bury_at, bury_at + F))

        prompt = (
            f"Read the document below and answer the question. "
            f"The answer is contained somewhere in the document.\n\n"
            f"Document:\n{' '.join(all_words)}\n\n"
            f"Question: {question}\nAnswer:"
        )

        return {
            "prompt": prompt,
            "tokens": all_words,
            "fact_indices": fact_indices,
            "burial_position": burial_position,
            "context_length": len(all_words),
        }

    def score_response(
        self,
        response: str,
        target_answer: str,
        attribution: np.ndarray,
        stimulus: Dict,
    ) -> Dict:
        exact = int(response.strip().lower() == target_answer.strip().lower())
        f1 = token_f1(response, target_answer)
        task_score = 0.5 * exact + 0.5 * f1

        f_idx = [i for i in stimulus["fact_indices"] if i < len(attribution)]
        fact_attr = float(np.mean(attribution[f_idx])) if f_idx else 0.0

        return {
            "task_score": task_score,
            "burial_position": stimulus["burial_position"],
            "context_length": stimulus["context_length"],
            "fact_attribution_mean": fact_attr,
            "exact_match": exact,
            "f1": f1,
        }
