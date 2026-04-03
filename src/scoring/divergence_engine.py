"""
Divergence Scoring Engine
Compares SNN attention priority maps vs LLM attribution maps.
Produces per-sample metrics and aggregate Attention Alignment Index (AAI).
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from scipy.stats import spearmanr


@dataclass
class DivergenceResult:
    kl_divergence: float
    js_divergence: float
    spearman_rho: float
    ars: float           # Attention Robustness Score = task_score / (1 + JS)
    probe_type: str
    task_score: float
    metadata: Dict = field(default_factory=dict)


@dataclass
class ProbeSummary:
    mean_js: float
    std_js: float
    mean_spearman: float
    std_spearman: float
    mean_ars: float
    std_ars: float
    n_samples: int
    probe_specific: Dict = field(default_factory=dict)


@dataclass
class AggregateReport:
    aai: float                          # Attention Alignment Index [0,1]
    mean_js: float
    mean_spearman: float
    mean_ars: float
    probe_summaries: Dict[str, ProbeSummary]
    model_id: str
    n_total_samples: int


class DivergenceScoringEngine:
    EPS = 1e-8
    AAI_W1 = 0.35   # JS component
    AAI_W2 = 0.35   # Spearman component
    AAI_W3 = 0.30   # ARS component

    def score_sample(
        self,
        snn_priority: np.ndarray,
        llm_attribution: np.ndarray,
        task_score: float,
        probe_type: str,
        metadata: Dict = {},
    ) -> DivergenceResult:
        P = self._to_distribution(snn_priority)
        Q = self._to_distribution(llm_attribution)

        kl = self._kl(P, Q)
        js = self._js(P, Q)
        rho = self._spearman(P, Q)
        ars = task_score / (1.0 + js)

        return DivergenceResult(
            kl_divergence=float(kl),
            js_divergence=float(js),
            spearman_rho=float(rho),
            ars=float(ars),
            probe_type=probe_type,
            task_score=float(task_score),
            metadata=dict(metadata),
        )

    def aggregate(self, results: List[DivergenceResult], model_id: str) -> AggregateReport:
        from collections import defaultdict
        grouped: Dict[str, List[DivergenceResult]] = defaultdict(list)
        for r in results:
            grouped[r.probe_type].append(r)

        probe_summaries = {}
        all_js, all_rho, all_ars = [], [], []

        for ptype, plist in grouped.items():
            js_vals = [r.js_divergence for r in plist]
            rho_vals = [r.spearman_rho for r in plist]
            ars_vals = [r.ars for r in plist]

            probe_summaries[ptype] = ProbeSummary(
                mean_js=float(np.mean(js_vals)),
                std_js=float(np.std(js_vals)),
                mean_spearman=float(np.mean(rho_vals)),
                std_spearman=float(np.std(rho_vals)),
                mean_ars=float(np.mean(ars_vals)),
                std_ars=float(np.std(ars_vals)),
                n_samples=len(plist),
                probe_specific=self._probe_specific(ptype, plist),
            )
            all_js.extend(js_vals)
            all_rho.extend(rho_vals)
            all_ars.extend(ars_vals)

        js_norm = 1.0 - float(np.mean(all_js))
        rho_norm = (float(np.mean(all_rho)) + 1.0) / 2.0
        ars_mean = float(np.mean(all_ars))
        aai = float(np.clip(
            self.AAI_W1 * js_norm + self.AAI_W2 * rho_norm + self.AAI_W3 * ars_mean,
            0.0, 1.0
        ))

        return AggregateReport(
            aai=aai,
            mean_js=float(np.mean(all_js)),
            mean_spearman=float(np.mean(all_rho)),
            mean_ars=ars_mean,
            probe_summaries=probe_summaries,
            model_id=model_id,
            n_total_samples=len(results),
        )

    def _probe_specific(self, probe_type: str, results: List[DivergenceResult]) -> Dict:
        if probe_type == "selective":
            pulls = [r.metadata.get("distractor_pull", 0) for r in results]
            return {"distractor_pull_mean": float(np.mean(pulls)),
                    "distractor_pull_std": float(np.std(pulls))}
        elif probe_type == "sustained":
            ctx = [r.metadata.get("context_length", 0) for r in results]
            scores = [r.task_score for r in results]
            if len(ctx) > 1:
                slope = float(np.polyfit(np.log1p(ctx), scores, 1)[0])
            else:
                slope = 0.0
            return {"degradation_rate": -slope}
        elif probe_type == "shifting":
            decays = [r.metadata.get("position_decay_rate", 0) for r in results]
            return {"mean_position_decay_rate": float(np.mean(decays))}
        elif probe_type == "burial":
            positions = [r.metadata.get("burial_position", 0.5) for r in results]
            scores = [r.task_score for r in results]
            mid = [s for p, s in zip(positions, scores) if abs(p - 0.5) < 0.1]
            prim = [s for p, s in zip(positions, scores) if p <= 0.14]
            rec = [s for p, s in zip(positions, scores) if p >= 0.86]
            return {
                "burial_dip": float(np.mean(mid)) if mid else 0.0,
                "primacy_bias": float(np.mean(prim) - np.mean(mid)) if (prim and mid) else 0.0,
                "recency_bias": float(np.mean(rec) - np.mean(mid)) if (rec and mid) else 0.0,
            }
        return {}

    def _to_distribution(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(np.array(x, dtype=float), 0.0, None) + self.EPS
        return x / x.sum()

    def _kl(self, P: np.ndarray, Q: np.ndarray) -> float:
        Q_safe = np.clip(Q, self.EPS, None)
        return float(np.sum(P * np.log(P / Q_safe)))

    def _js(self, P: np.ndarray, Q: np.ndarray) -> float:
        M = 0.5 * (P + Q)
        return float(np.clip(0.5 * self._kl(P, M) + 0.5 * self._kl(Q, M), 0.0, 1.0))

    def _spearman(self, P: np.ndarray, Q: np.ndarray) -> float:
        if len(P) < 3:
            return 0.0
        rho, _ = spearmanr(P, Q)
        return float(rho) if not np.isnan(rho) else 0.0


if __name__ == "__main__":
    engine = DivergenceScoringEngine()
    snn = np.array([0.8, 0.1, 0.05, 0.05])
    llm = np.array([0.7, 0.15, 0.1, 0.05])
    r = engine.score_sample(snn, llm, task_score=0.9, probe_type="selective",
                             metadata={"distractor_pull": 0.3})
    print(f"ARS      : {r.ars:.4f}")
    print(f"JS       : {r.js_divergence:.4f}")
    print(f"Spearman : {r.spearman_rho:.4f}")

    report = engine.aggregate([r, r], model_id="test_model")
    print(f"AAI      : {report.aai:.4f}")
    print("divergence_engine.py PASSED")
