"""Simulation configuration (plan §2.1)."""
import json
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class SimConfig:
    N: int = 50               # population size
    G: int = 100              # generations
    T: int = 500              # encounters per generation
    strength_mu: float = 0.0  # strength ~ LogNormal(mu, sigma)
    strength_sigma: float = 0.5
    gamma: float = 3.0        # fight decisiveness
    F0: float = 10.0          # baseline fitness
    R: float = 1.0            # resource reward
    C_fight: float = 1.5      # cost paid by both fighters
    kappa: float = 0.0        # deceit cost coefficient (cost = kappa * d / s)
    beta0: float = 0.0        # fight-decision intercept
    beta1: float = 1.0        # weight on color difference
    beta2: float = 1.0        # weight on perceived-rank difference
    beta3: float = 0.0        # weight on own reserves (F_i - F0) / F0; > 0: depleted fish flee more (0 = ignore reserves)
    delta_c: float = 0.2      # true-color step after a fight
    K_fight: float = 0.5      # Elo step after a fight
    K_flee: float = 0.1       # Elo step after a one-sided flee
    sigma_m: float = 0.05     # mutation s.d. on deceit genotype (a, b)
    sigma_beta: float = 0.0   # Phase 3: mutation s.d. on color-sensitivity genotype theta (0 = fixed receivers)
    k_bystanders: int = 0     # Phase 2 eavesdroppers per resolved encounter
    death: bool = False       # fish whose running F reaches 0 sit out the rest of the generation (their encounters are skipped)
    a0: float = 0.0           # initial deceit intercept, every agent
    b0: float = 0.0           # initial deceit slope, every agent
    color_after_flee: bool = False  # sensitivity variant only (§2.3): also step color after one-sided flees

    def __post_init__(self):
        checks = {
            "N > 1": self.N > 1, "G >= 1": self.G >= 1, "T >= 1": self.T >= 1,
            "strength_sigma >= 0": self.strength_sigma >= 0, "gamma >= 0": self.gamma >= 0,
            "F0 >= 0": self.F0 >= 0, "R > 0": self.R > 0, "C_fight >= 0": self.C_fight >= 0,
            "kappa >= 0": self.kappa >= 0, "beta1 >= 0": self.beta1 >= 0, "beta2 >= 0": self.beta2 >= 0,
            "delta_c > 0": self.delta_c > 0, "K_fight > 0": self.K_fight > 0, "K_flee >= 0": self.K_flee >= 0,
            "sigma_m >= 0": self.sigma_m >= 0, "F0 > 0 if beta3 != 0": self.beta3 == 0 or self.F0 > 0, "F0 > 0 if death": not self.death or self.F0 > 0, "sigma_beta >= 0": self.sigma_beta >= 0, "0 <= k_bystanders <= N-2": 0 <= self.k_bystanders <= self.N - 2,
        }
        failed = [rule for rule, ok in checks.items() if not ok]
        if failed:
            raise ValueError(f"invalid SimConfig: {', '.join(failed)}")

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text):
        return cls(**json.loads(text))
