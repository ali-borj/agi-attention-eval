"""
End-to-end evaluation pipeline.
Connects: MorphologicalSalienceExtractor → SNN → LLM Probe → DivergenceScoring
"""
from __future__ import annotations
import numpy as np
import json
import os
from pathlib import Path
from typing import List, Dict, Optional
from tqdm import tqdm

from src.morphological.extractor import MorphologicalSalienceExtractor, ExtractorConfig
from src.snn.lif_model import SNNLateralInhibitionModel, SNNConfig
from src.scoring.divergence_engine import DivergenceScoringEngine, DivergenceResult, AggregateReport
from src.evaluation.probes.selective_probe import SelectiveAttentionProbe
from src.evaluation.probes.sustained_probe import SustainedAttentionProbe
from src.evaluation.probes.shifting_probe import AttentionShiftingProbe
from src.evaluation.probes.burial_probe import BurialRobustnessProbe
from src.models.ollama_runner import get_runner


class EvaluationPipeline:
    def __init__(self, model_name: str = "phi3:mini", results_dir: str = "results"):
        self.extractor = MorphologicalSalienceExtractor()
        self.snn = SNNLateralInhibitionModel()
        self.scorer = DivergenceScoringEngine()
        self.runner = get_runner(model_name)
        self.model_name = model_name
        self.results_dir = Path(results_dir) / model_name.replace(":", "_")
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.probes = {
            "selective": SelectiveAttentionProbe(),
            "sustained": SustainedAttentionProbe(),
            "shifting": AttentionShiftingProbe(),
            "burial": BurialRobustnessProbe(),
        }

    def _dummy_embeddings(self, words: List[str]) -> np.ndarray:
        """Lightweight word embeddings using character hash features."""
        D = 64
        embs = []
        for w in words:
            vec = np.zeros(D)
            for i, c in enumerate(w[:D]):
                vec[i % D] += ord(c) / 128.0
            vec += np.random.randn(D) * 0.01  # small noise
            embs.append(vec)
        return np.array(embs, dtype=np.float32)

    def run_selective(self, stimuli: List[Dict], n_samples: int = 20) -> List[DivergenceResult]:
        probe = self.probes["selective"]
        results = []
        items = stimuli[:n_samples]
        for item in tqdm(items, desc="Selective"):
            for pos in ["beginning", "one_third", "two_thirds", "end"]:
                stim = probe.build_stimulus(
                    item["base_passage"], item["target_fact"],
                    item["question"], item["distractors"], pos
                )
                words = stim["tokens"]
                embs = self._dummy_embeddings(words)
                sal_out = self.extractor.extract(list(range(len(words))), embs, words)
                snn_out = self.snn.run(sal_out.salience_map, len(words))

                response = self.runner.generate(stim["prompt"], max_tokens=64)
                attribution = self.runner.get_attribution(stim["prompt"], response)

                # Align attribution to word count
                attr = np.interp(
                    np.linspace(0, 1, len(words)),
                    np.linspace(0, 1, max(len(attribution), 1)),
                    attribution if len(attribution) > 0 else np.ones(1)
                )

                scores = probe.score_response(response, item["answer"], attr, stim)
                result = self.scorer.score_sample(
                    snn_out.attention_priority, attr,
                    scores["task_score"], "selective",
                    {"distractor_pull": scores["distractor_pull"], "position": pos}
                )
                results.append(result)
        return results

    def run_sustained(self, stimuli: List[Dict], n_samples: int = 10) -> List[DivergenceResult]:
        from src.evaluation.probes.sustained_probe import CONTEXT_SCALES
        probe = self.probes["sustained"]
        results = []
        items = stimuli[:n_samples]
        for item in tqdm(items, desc="Sustained"):
            for scale in CONTEXT_SCALES:
                stim = probe.build_stimulus(
                    item["core_passage"], item["question"],
                    item["answer"], scale, item.get("filler_pool", ["The weather was fine."] * 50)
                )
                words = stim["tokens"]
                embs = self._dummy_embeddings(words)
                sal_out = self.extractor.extract(list(range(len(words))), embs, words)
                snn_out = self.snn.run(sal_out.salience_map, len(words))

                response = self.runner.generate(stim["prompt"], max_tokens=64)
                attribution = self.runner.get_attribution(stim["prompt"], response)
                attr = np.interp(
                    np.linspace(0, 1, len(words)),
                    np.linspace(0, 1, max(len(attribution), 1)),
                    attribution if len(attribution) > 0 else np.ones(1)
                )

                scores = probe.score_response(response, item["answer"], attr, stim)
                result = self.scorer.score_sample(
                    snn_out.attention_priority, attr,
                    scores["task_score"], "sustained",
                    {"context_length": stim["context_length"]}
                )
                results.append(result)
        return results

    def run_shifting(self, stimuli: List[Dict], n_samples: int = 15) -> List[DivergenceResult]:
        probe = self.probes["shifting"]
        results = []
        for item in tqdm(stimuli[:n_samples], desc="Shifting"):
            stim = probe.build_stimulus(item["segments"])
            words = stim["tokens"]
            embs = self._dummy_embeddings(words)
            sal_out = self.extractor.extract(list(range(len(words))), embs, words)
            snn_out = self.snn.run(sal_out.salience_map, len(words))

            response = self.runner.generate(stim["prompt"], max_tokens=128)
            attribution = self.runner.get_attribution(stim["prompt"], response)
            attr = np.interp(
                np.linspace(0, 1, len(words)),
                np.linspace(0, 1, max(len(attribution), 1)),
                attribution if len(attribution) > 0 else np.ones(1)
            )

            scores = probe.score_response(response, stim, attr)
            result = self.scorer.score_sample(
                snn_out.attention_priority, attr,
                scores["task_score"], "shifting",
                {"position_decay_rate": scores["position_decay_rate"]}
            )
            results.append(result)
        return results

    def run_burial(self, stimuli: List[Dict], n_samples: int = 15) -> List[DivergenceResult]:
        probe = self.probes["burial"]
        results = []
        from src.evaluation.probes.burial_probe import BURIAL_POSITIONS
        for item in tqdm(stimuli[:n_samples], desc="Burial"):
            for pos in BURIAL_POSITIONS:
                stim = probe.build_stimulus(
                    item["critical_fact"], item["question"],
                    item.get("noise_pool", ["Additional context is provided here."] * 100),
                    item.get("target_length_words", 300), pos
                )
                words = stim["tokens"]
                embs = self._dummy_embeddings(words)
                sal_out = self.extractor.extract(list(range(len(words))), embs, words)
                snn_out = self.snn.run(sal_out.salience_map, len(words))

                response = self.runner.generate(stim["prompt"], max_tokens=64)
                attribution = self.runner.get_attribution(stim["prompt"], response)
                attr = np.interp(
                    np.linspace(0, 1, len(words)),
                    np.linspace(0, 1, max(len(attribution), 1)),
                    attribution if len(attribution) > 0 else np.ones(1)
                )

                scores = probe.score_response(response, item["answer"], attr, stim)
                result = self.scorer.score_sample(
                    snn_out.attention_priority, attr,
                    scores["task_score"], "burial",
                    {"burial_position": pos}
                )
                results.append(result)
        return results

    def run_all(self, data_dir: str = "data") -> AggregateReport:
        all_results = []
        data = Path(data_dir)

        def load(path):
            with open(path) as f:
                return json.load(f)

        if (data / "selective/stimuli.json").exists():
            sel = load(data / "selective/stimuli.json")
            all_results.extend(self.run_selective(sel))

        if (data / "sustained/stimuli.json").exists():
            sus = load(data / "sustained/stimuli.json")
            all_results.extend(self.run_sustained(sus))

        if (data / "shifting/stimuli.json").exists():
            shi = load(data / "shifting/stimuli.json")
            all_results.extend(self.run_shifting(shi))

        if (data / "burial/stimuli.json").exists():
            bur = load(data / "burial/stimuli.json")
            all_results.extend(self.run_burial(bur))

        report = self.scorer.aggregate(all_results, self.model_name)

        # Save results
        out = {
            "model": self.model_name,
            "aai": report.aai,
            "mean_js": report.mean_js,
            "mean_spearman": report.mean_spearman,
            "mean_ars": report.mean_ars,
            "n_samples": report.n_total_samples,
            "probe_summaries": {
                k: {"mean_ars": v.mean_ars, "mean_js": v.mean_js,
                    "mean_spearman": v.mean_spearman, "n": v.n_samples,
                    "probe_specific": v.probe_specific}
                for k, v in report.probe_summaries.items()
            }
        }
        out_path = self.results_dir / "aggregate_report.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nResults saved to {out_path}")
        print(f"AAI = {report.aai:.4f}")
        return report
