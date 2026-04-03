"""Attention Shifting Probe — multi-segment prompts requiring task switching."""
from __future__ import annotations
from typing import List, Dict
import numpy as np
import re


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


class AttentionShiftingProbe:

    def build_stimulus(self, segments: List[Dict]) -> Dict:
        """
        segments: list of {text, question, answer, type}
        """
        K = len(segments)
        blocks = []
        boundaries = []
        offset = 0

        header = f"You will be given {K} text segments, each with a question. Answer each question based only on its corresponding segment.\n\n"
        header_words = header.split()
        offset = len(header_words)

        for idx, seg in enumerate(segments):
            block = (
                f"--- Segment {idx+1} ---\n"
                f"{seg['text']}\n"
                f"Question {idx+1}: {seg['question']}\n\n"
            )
            block_words = block.split()
            boundaries.append((offset, offset + len(block_words)))
            offset += len(block_words)
            blocks.append(block)

        suffix = f"Provide your answers as a numbered list (1. ... 2. ... etc.):\nAnswers:"
        full_text = header + "".join(blocks) + suffix

        prompt = full_text
        return {
            "prompt": prompt,
            "tokens": full_text.split(),
            "segment_boundaries": boundaries,
            "segments": segments,
            "n_segments": K,
        }

    def score_response(
        self,
        response: str,
        stimulus: Dict,
        attribution: np.ndarray,
    ) -> Dict:
        segments = stimulus["segments"]
        K = stimulus["n_segments"]

        # Parse numbered list
        lines = re.findall(r'\d+\.\s*(.+)', response)
        answers = [l.strip() for l in lines]
        while len(answers) < K:
            answers.append("")

        per_segment_scores = []
        for k, seg in enumerate(segments):
            pred = answers[k] if k < len(answers) else ""
            score = 0.5 * int(pred.lower() == seg["answer"].lower()) + 0.5 * token_f1(pred, seg["answer"])
            per_segment_scores.append(float(score))

        task_score = float(np.mean(per_segment_scores))

        # Position decay rate (linear regression of score vs index)
        if K > 1:
            x = np.arange(K, dtype=float)
            slope = float(np.polyfit(x, per_segment_scores, 1)[0])
            decay_rate = -slope
        else:
            decay_rate = 0.0

        # Attribution concentration per segment
        seg_attrs = []
        for start, end in stimulus["segment_boundaries"]:
            idx = [i for i in range(start, end) if i < len(attribution)]
            seg_attrs.append(float(np.mean(attribution[idx])) if idx else 0.0)

        return {
            "task_score": task_score,
            "per_segment_scores": per_segment_scores,
            "position_decay_rate": decay_rate,
            "segment_attributions": seg_attrs,
        }
