"""Selective Attention Probe — distractor injection at 4 positions."""
from __future__ import annotations
from typing import List, Dict


def token_f1(prediction: str, ground_truth: str) -> float:
    pred = set(prediction.lower().split())
    gold = set(ground_truth.lower().split())
    if not pred or not gold:
        return 0.0
    common = pred & gold
    if not common:
        return 0.0
    p = len(common) / len(pred)
    r = len(common) / len(gold)
    return 2 * p * r / (p + r)


POSITIONS = ["beginning", "one_third", "two_thirds", "end"]


class SelectiveAttentionProbe:

    def build_stimulus(
        self,
        base_passage: str,
        target_fact: str,
        question: str,
        distractors: List[str],
        position: str = "beginning",
    ) -> Dict:
        words = base_passage.split()
        N = len(words)
        distractor_text = " ".join(distractors)
        d_words = distractor_text.split()

        idx_map = {
            "beginning": 0,
            "one_third": N // 3,
            "two_thirds": 2 * N // 3,
            "end": N,
        }
        inject_at = idx_map.get(position, 0)

        combined = words[:inject_at] + d_words + words[inject_at:]
        d_start = inject_at
        d_end = inject_at + len(d_words)

        # Find target fact word positions in combined
        target_words = target_fact.split()
        t_indices = []
        for ci in range(len(combined) - len(target_words) + 1):
            if combined[ci:ci + len(target_words)] == target_words:
                t_indices = list(range(ci, ci + len(target_words)))
                break
        if not t_indices:
            # Fallback: mark center region of original passage
            t_indices = list(range(inject_at + len(d_words),
                                   min(inject_at + len(d_words) + 20, len(combined))))

        prompt = (
            f"Read the following passage and answer the question.\n\n"
            f"Passage:\n{' '.join(combined)}\n\n"
            f"Question: {question}\n"
            f"Answer only with the specific fact requested.\nAnswer:"
        )

        return {
            "prompt": prompt,
            "tokens": combined,
            "distractor_indices": list(range(d_start, d_end)),
            "target_indices": t_indices,
            "position": position,
            "n_tokens": len(combined),
        }

    def score_response(
        self,
        response: str,
        target_fact: str,
        attribution: "np.ndarray",
        stimulus: Dict,
    ) -> Dict:
        import numpy as np
        exact = int(response.strip().lower() == target_fact.strip().lower())
        f1 = token_f1(response, target_fact)
        task_score = 0.5 * exact + 0.5 * f1

        d_idx = stimulus["distractor_indices"]
        t_idx = stimulus["target_indices"]
        N = len(attribution)
        d_idx = [i for i in d_idx if i < N]
        t_idx = [i for i in t_idx if i < N]

        d_attr = float(np.mean(attribution[d_idx])) if d_idx else 0.0
        t_attr = float(np.mean(attribution[t_idx])) if t_idx else 1e-8
        distractor_pull = d_attr / (t_attr + 1e-8)

        return {
            "task_score": task_score,
            "distractor_pull": distractor_pull,
            "exact_match": exact,
            "f1": f1,
            "position": stimulus["position"],
        }
