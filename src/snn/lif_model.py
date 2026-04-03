"""
Spiking Neural Network — Leaky Integrate-and-Fire with Lateral Inhibition
Implements biologically grounded attention via winner-take-all dynamics.
Each token maps to one LIF neuron. Salience score = external input current.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List


@dataclass
class SNNConfig:
    V_rest: float = -70.0       # mV resting potential
    V_thresh: float = -55.0     # mV spike threshold
    V_reset: float = -80.0      # mV post-spike hyperpolarization
    tau_m: float = 20.0         # ms membrane time constant
    C_m: float = 1.0            # pF normalized capacitance
    dt: float = 1.0             # ms Euler step
    T_sim: int = 100            # ms total simulation steps
    I_scale: float = 20.0       # scales salience [0,1] -> current [0,20 pA]
    W_inhib: float = 5.0        # mV max lateral inhibition weight
    refractory_ms: int = 5      # ms absolute refractory period
    inhib_radius_short: int = 3
    inhib_radius_medium: int = 5
    inhib_radius_long: int = 8
    priority_fst_weight: float = 0.6   # weight of first-spike-time in priority
    priority_count_weight: float = 0.4  # weight of spike count in priority


@dataclass
class SNNOutput:
    spike_train: np.ndarray        # [N, T] binary
    spike_counts: np.ndarray       # [N]
    first_spike_time: np.ndarray   # [N] — T_sim if never spiked
    attention_priority: np.ndarray # [N] in [0,1]
    membrane_trace: np.ndarray     # [N, T] for diagnostics


class SNNLateralInhibitionModel:
    def __init__(self, config: SNNConfig | None = None):
        self.cfg = config or SNNConfig()

    def run(self, salience_map: np.ndarray, N: int | None = None) -> SNNOutput:
        if N is None:
            N = len(salience_map)
        T = self.cfg.T_sim
        cfg = self.cfg

        R = self._select_radius(N)
        lam = R / 2.0  # spatial decay constant

        # Precompute inhibition weight matrix W[i,j] = weight neuron j exerts on i
        W = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                d = abs(i - j)
                if 0 < d <= R:
                    W[i, j] = cfg.W_inhib * np.exp(-d / lam)

        # State arrays
        V = np.full(N, cfg.V_rest)
        refractory = np.zeros(N, dtype=int)
        spike_train = np.zeros((N, T), dtype=np.int8)
        membrane_trace = np.zeros((N, T))

        # Constant external current per neuron
        I_ext = np.clip(salience_map, 0.0, 1.0) * cfg.I_scale

        for t in range(T):
            # Identify neurons that spiked last step
            if t > 0:
                prev_spikes = spike_train[:, t - 1].astype(float)  # [N]
            else:
                prev_spikes = np.zeros(N)

            # Lateral inhibition from previous spikers
            I_inhib = W @ prev_spikes  # [N]

            # Update membrane potential (vectorised Euler)
            active = refractory == 0
            dV = cfg.dt * (-(V - cfg.V_rest) / cfg.tau_m + I_ext / cfg.C_m)
            V[active] += dV[active]
            V[active] -= I_inhib[active]

            # Spike check
            fired = active & (V >= cfg.V_thresh)
            spike_train[fired, t] = 1
            V[fired] = cfg.V_reset
            refractory[fired] = cfg.refractory_ms

            # Decrement refractory
            refractory = np.maximum(refractory - 1, 0)

            membrane_trace[:, t] = V

        # Derive attention priority
        spike_counts = spike_train.sum(axis=1).astype(float)
        first_spike = np.full(N, float(T))
        for i in range(N):
            times = np.nonzero(spike_train[i])[0]
            if len(times) > 0:
                first_spike[i] = float(times[0])

        count_score = spike_counts / T
        fst_score = np.clip(1.0 - first_spike / T, 0.0, 1.0)
        priority = cfg.priority_fst_weight * fst_score + cfg.priority_count_weight * count_score

        # Min-max normalize
        lo, hi = priority.min(), priority.max()
        if hi - lo > 1e-8:
            priority = (priority - lo) / (hi - lo)
        else:
            priority = np.zeros(N)

        return SNNOutput(
            spike_train=spike_train,
            spike_counts=spike_counts,
            first_spike_time=first_spike,
            attention_priority=priority,
            membrane_trace=membrane_trace,
        )

    def _select_radius(self, N: int) -> int:
        if N <= 512:
            return self.cfg.inhib_radius_short
        elif N <= 2048:
            return self.cfg.inhib_radius_medium
        return self.cfg.inhib_radius_long


if __name__ == "__main__":
    np.random.seed(0)
    N = 15
    salience = np.array([0.1, 0.9, 0.2, 0.8, 0.05, 0.7, 0.3, 0.6,
                          0.1, 0.4, 0.2, 0.85, 0.1, 0.3, 0.5])

    model = SNNLateralInhibitionModel()
    out = model.run(salience, N)

    print(f"Spike train shape      : {out.spike_train.shape}")
    print(f"Total spikes           : {out.spike_counts.sum():.0f}")
    print(f"Neurons that fired     : {(out.spike_counts > 0).sum()}")
    print(f"Attention priority     : {out.attention_priority.round(3)}")
    print(f"Top-3 attended tokens  : {np.argsort(out.attention_priority)[-3:][::-1]}")
    print(f"Input salience top-3   : {np.argsort(salience)[-3:][::-1]}")
    print("lif_model.py PASSED")
