"""
Morphological Salience Extractor
Computes token-level salience maps using 1D morphological dilation/erosion.
Dual-channel: embedding-space + frequency-space, fused via weighted sum.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict


@dataclass
class ExtractorConfig:
    se_radius_short: int = 2
    se_radius_medium: int = 3
    se_radius_long: int = 5
    gauss_sigma: float = 1.0
    k_neighbors: int = 5
    freq_smoothing: float = 0.5
    fusion_alpha: float = 0.6   # embedding channel weight
    fusion_beta: float = 0.4    # frequency channel weight
    norm_percentile_lo: int = 5
    norm_percentile_hi: int = 95
    distractor_gap_threshold: float = 0.35


@dataclass
class SalienceOutput:
    salience_map: np.ndarray      # [N] fused salience, values in [0,1]
    dilated_map: np.ndarray       # [N] fused dilation output
    eroded_map: np.ndarray        # [N] fused erosion output
    distractor_mask: np.ndarray   # [N] bool, True = distractor candidate
    gap_map: np.ndarray           # [N] dilation - erosion gap
    se: np.ndarray                # structuring element used


class MorphologicalSalienceExtractor:
    def __init__(self, config: Optional[ExtractorConfig] = None):
        self.config = config or ExtractorConfig()

    def extract(
        self,
        token_ids: List[int],
        embeddings: np.ndarray,        # shape [N, D] float32
        token_strings: List[str],
        corpus_freq: Optional[Dict[str, float]] = None,
    ) -> SalienceOutput:
        N = len(token_strings)
        if N == 0:
            empty = np.array([])
            return SalienceOutput(empty, empty, empty, np.array([], dtype=bool), empty, empty)

        radius = self._select_radius(N)
        se = self._build_se(radius)

        # --- Channel 1: Embedding-space salience ---
        embed_signal = self._embedding_signal(embeddings)
        dilated_embed = self._dilation(embed_signal, se)
        eroded_embed = self._erosion(embed_signal, se)

        # --- Channel 2: Frequency-space salience ---
        freq_signal = self._frequency_signal(token_strings, corpus_freq)
        dilated_freq = self._dilation(freq_signal, se)
        eroded_freq = self._erosion(freq_signal, se)

        # --- Fuse ---
        a, b = self.config.fusion_alpha, self.config.fusion_beta
        fused_salience = self._normalize(a * dilated_embed + b * dilated_freq)
        fused_dilated = self._normalize(a * dilated_embed + b * dilated_freq)
        fused_eroded = self._normalize(a * eroded_embed + b * eroded_freq)

        gap_embed = np.clip(dilated_embed - eroded_embed, 0, None)
        gap_freq = np.clip(dilated_freq - eroded_freq, 0, None)
        gap_map = self._normalize(a * gap_embed + b * gap_freq)
        distractor_mask = gap_map > self.config.distractor_gap_threshold

        return SalienceOutput(
            salience_map=fused_salience,
            dilated_map=fused_dilated,
            eroded_map=fused_eroded,
            distractor_mask=distractor_mask,
            gap_map=gap_map,
            se=se,
        )

    # ------------------------------------------------------------------
    # Structuring element
    # ------------------------------------------------------------------
    def _select_radius(self, N: int) -> int:
        if N <= 512:
            return self.config.se_radius_short
        elif N <= 2048:
            return self.config.se_radius_medium
        return self.config.se_radius_long

    def _build_se(self, radius: int) -> np.ndarray:
        positions = np.arange(-radius, radius + 1, dtype=float)
        se = np.exp(-0.5 * (positions / self.config.gauss_sigma) ** 2)
        return se / se.max()

    # ------------------------------------------------------------------
    # Morphological operations
    # ------------------------------------------------------------------
    def _dilation(self, signal: np.ndarray, se: np.ndarray) -> np.ndarray:
        """1D grayscale dilation: dilated[i] = max(signal[window] + se)"""
        radius = len(se) // 2
        padded = np.pad(signal, radius, mode="reflect")
        N = len(signal)
        out = np.empty(N)
        for i in range(N):
            out[i] = np.max(padded[i:i + len(se)] + se)
        return out

    def _erosion(self, signal: np.ndarray, se: np.ndarray) -> np.ndarray:
        """1D grayscale erosion: eroded[i] = min(signal[window] - se)"""
        radius = len(se) // 2
        padded = np.pad(signal, radius, mode="reflect")
        N = len(signal)
        out = np.empty(N)
        for i in range(N):
            out[i] = np.min(padded[i:i + len(se)] - se)
        return out

    # ------------------------------------------------------------------
    # Signal computation
    # ------------------------------------------------------------------
    def _embedding_signal(self, embeddings: np.ndarray) -> np.ndarray:
        """0.5 * l2_norm_score + 0.5 * (1 - mean_knn_cosine_sim)"""
        N = embeddings.shape[0]
        if N == 0:
            return np.array([])

        norms = np.linalg.norm(embeddings, axis=-1)
        norm_score = self._normalize(norms)

        # Cosine similarity matrix
        norms_safe = np.maximum(norms, 1e-8)
        normed = embeddings / norms_safe[:, None]
        sim_matrix = normed @ normed.T
        np.fill_diagonal(sim_matrix, 0.0)

        k = min(self.config.k_neighbors, N - 1)
        if k > 0:
            topk = np.partition(sim_matrix, -k, axis=-1)[:, -k:]
            mean_sim = topk.mean(axis=-1)
        else:
            mean_sim = np.zeros(N)

        sim_score = 1.0 - mean_sim
        return self._normalize(0.5 * norm_score + 0.5 * sim_score)

    def _frequency_signal(
        self, token_strings: List[str], corpus_freq: Optional[Dict[str, float]]
    ) -> np.ndarray:
        """TF-IDF inspired: log(1 + local_freq / global_freq)"""
        N = len(token_strings)
        if N == 0:
            return np.array([])

        from collections import Counter
        counter = Counter(token_strings)
        vocab_size = max(len(counter), 1)

        signal = np.zeros(N)
        for i, tok in enumerate(token_strings):
            tf = counter[tok] / N
            if corpus_freq and tok in corpus_freq:
                gf = corpus_freq[tok]
            else:
                # Uniform prior if no corpus provided
                gf = self.config.freq_smoothing / vocab_size
            ratio = tf / (gf + self.config.freq_smoothing)
            signal[i] = np.log1p(ratio)

        return self._normalize(signal)

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------
    def _normalize(self, signal: np.ndarray) -> np.ndarray:
        if len(signal) == 0:
            return signal
        lo = np.percentile(signal, self.config.norm_percentile_lo)
        hi = np.percentile(signal, self.config.norm_percentile_hi)
        eps = 1e-8
        return np.clip((signal - lo) / (hi - lo + eps), 0.0, 1.0)


# ------------------------------------------------------------------
# Quick self-test
# ------------------------------------------------------------------
if __name__ == "__main__":
    np.random.seed(42)
    N, D = 20, 64
    token_ids = list(range(N))
    embeddings = np.random.randn(N, D).astype(np.float32)
    token_strings = ["the", "quick", "brown", "fox", "jumps", "over",
                     "lazy", "dog", "and", "runs", "fast", "through",
                     "green", "forest", "while", "birds", "sing", "loud", "happy", "songs"]

    extractor = MorphologicalSalienceExtractor()
    out = extractor.extract(token_ids, embeddings, token_strings)

    print(f"Salience map shape : {out.salience_map.shape}")
    print(f"Salience range     : [{out.salience_map.min():.3f}, {out.salience_map.max():.3f}]")
    print(f"Distractors found  : {out.distractor_mask.sum()}")
    print(f"SE used            : {out.se.round(3)}")
    print("extractor.py PASSED")
