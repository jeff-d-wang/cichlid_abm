"""Core ABM engine: encounters, Elo updates, deceit phenotype, reproduction (plan §2.2-2.4)."""
import numpy as np
from scipy.special import expit

from metrics import generation_metrics

# Every (replicate, stream, generation) cell gets its own generator, keyed rather than sequential.
# Two configs run with the same seed therefore see identical strengths, pairings and uniforms in
# every generation, even when their outcomes differ.
STREAMS = {"strength": 0, "pairs": 1, "decisions": 2, "fights": 3, "observers": 4, "reproduction": 5}
COUNT_KEYS = ("fights", "one_sided", "both_flee", "wrong_flee", "bluff_wins", "saturated", "skipped", "depleted")


def stream_rng(seed, replicate, stream, generation):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(replicate, STREAMS[stream], generation)))


def deceit_phenotype(a, b, s):
    return np.maximum(0.0, a + b * np.log(s))


def win_probability(s_i, s_j, gamma):
    return float(expit(gamma * (np.log(s_i) - np.log(s_j))))


def selection_weights(F_net):
    """Fitness-proportional parent weights; uniform fallback (flagged) when all fitness is zero."""
    total = F_net.sum()
    if total > 0:
        return F_net / total, False
    return np.full(len(F_net), 1.0 / len(F_net)), True


class CichlidSimulation:
    def __init__(self, cfg, seed, replicate=0, a=None, b=None):
        self.cfg, self.seed, self.replicate = cfg, seed, replicate
        self.a = np.full(cfg.N, cfg.a0) if a is None else np.array(a, dtype=float)
        self.b = np.full(cfg.N, cfg.b0) if b is None else np.array(b, dtype=float)
        if self.a.shape != (cfg.N,) or self.b.shape != (cfg.N,):
            raise ValueError("initial a and b must have length N")
        # Phase 3 color-difference sensitivity: genotype theta (starts at beta1), phenotype beta1_i = max(0, theta_i).
        # With sigma_beta = 0 every theta stays at cfg.beta1, which is Phases 1-2.
        self.theta = np.full(cfg.N, cfg.beta1)
        self.generation = 0
        self._new_generation()

    def _rng(self, stream):
        return stream_rng(self.seed, self.replicate, stream, self.generation)

    def _new_generation(self):
        N = self.cfg.N
        self.s = self._rng("strength").lognormal(self.cfg.strength_mu, self.cfg.strength_sigma, N)
        self.d = deceit_phenotype(self.a, self.b, self.s)
        self.beta1 = np.maximum(0.0, self.theta)
        self.c = np.zeros(N)
        self.F = np.full(N, self.cfg.F0)
        self.ranks = np.zeros((N, N))  # ranks[i, j]: i's perceived rank of j; ranks[i, i] = self-confidence
        self.counts = dict.fromkeys(COUNT_KEYS, 0)

    def draw_round_inputs(self):
        """Pre-sample every random input of the generation, a fixed number of draws per stream."""
        N, T, k = self.cfg.N, self.cfg.T, self.cfg.k_bystanders
        rng = self._rng("pairs")
        I = rng.integers(N, size=T)
        J = rng.integers(N - 1, size=T)
        J += J >= I  # uniform over j != i
        U = self._rng("decisions").random((T, 2))
        W = self._rng("fights").random(T)
        keys = self._rng("observers").random((T, N))
        rows = np.arange(T)
        keys[rows, I] = keys[rows, J] = np.inf  # participants are never bystanders
        B = np.argsort(keys, axis=1, kind="stable")[:, :k]
        return I, J, U, W, B

    def fight_probability(self, i, j):
        """i compares its own true color with j's displayed color (§2.3). With beta3 != 0, i also weighs its
        current reserves F_i (fitness so far this generation) relative to the starting F0."""
        cfg, R = self.cfg, self.ranks
        z = cfg.beta0 + self.beta1[i] * (self.c[i] - self.c[j] - self.d[j]) + cfg.beta2 * (R[i, i] - R[i, j])
        if cfg.beta3:
            z += cfg.beta3 * (self.F[i] - cfg.F0) / cfg.F0
        return float(expit(z))

    def resolve(self, i, j, fight_i, fight_j, u_win, bystanders=()):
        cfg, n = self.cfg, self.counts
        if fight_i and fight_j:
            w, l = (i, j) if u_win < win_probability(self.s[i], self.s[j], cfg.gamma) else (j, i)
            self.F[w] += cfg.R - cfg.C_fight
            self.F[l] -= cfg.C_fight
            self.c[w] += cfg.delta_c
            self.c[l] -= cfg.delta_c
            K = cfg.K_fight
            n["fights"] += 1
        elif fight_i or fight_j:
            w, l = (i, j) if fight_i else (j, i)
            self.F[w] += cfg.R
            if cfg.color_after_flee:
                self.c[w] += cfg.delta_c
                self.c[l] -= cfg.delta_c
            K = cfg.K_flee
            n["one_sided"] += 1
            if self.s[w] < self.s[l]:
                n["wrong_flee"] += 1
                n["bluff_wins"] += int(self.d[w] > 0)
        else:
            n["both_flee"] += 1
            return
        # Elo: each observer's expectation from its own pre-update row, equal and opposite update.
        obs = np.array([w, l, *bystanders])
        delta = K * (1.0 - expit(self.ranks[obs, w] - self.ranks[obs, l]))
        self.ranks[obs, w] += delta
        self.ranks[obs, l] -= delta

    def selection(self):
        F_raw = self.F - self.cfg.kappa * self.d / self.s
        F_net = np.maximum(0.0, F_raw)
        weights, fallback = selection_weights(F_net)
        return F_raw, F_net, weights, fallback

    def reproduce(self, weights):
        rng, N = self._rng("reproduction"), self.cfg.N
        parents = rng.choice(N, size=N, p=weights)
        eps = rng.standard_normal((2, N)) * self.cfg.sigma_m  # genotype is never clipped
        self.a = self.a[parents] + eps[0]
        self.b = self.b[parents] + eps[1]
        # Drawn after (a, b) and for every sigma_beta, so fixed- and evolving-receiver runs share all other draws.
        self.theta = self.theta[parents] + rng.standard_normal(N) * self.cfg.sigma_beta
        return parents

    def play_generation(self):
        """Encounters and end-of-generation accounting, no reproduction. Leaves F_net etc. on self."""
        I, J, U, W, B = self.draw_round_inputs()
        for t in range(self.cfg.T):
            i, j = I[t], J[t]
            # F only rises through encounters, so F <= 0 here means dead for the rest of the generation; its F_net is
            # already 0. Skipping (rather than redrawing) keeps every random draw shared with death = False.
            if self.cfg.death and (self.F[i] <= 0 or self.F[j] <= 0):
                self.counts["skipped"] += 1
                continue
            p_i, p_j = self.fight_probability(i, j), self.fight_probability(j, i)  # simultaneous
            self.counts["saturated"] += int(not 0.01 <= p_i <= 0.99) + int(not 0.01 <= p_j <= 0.99)
            self.resolve(i, j, U[t, 0] < p_i, U[t, 1] < p_j, W[t], B[t])
        self.counts["depleted"] = int(np.sum(self.F <= 0))
        self.F_raw, self.F_net, self.weights, self.fallback = self.selection()
        return generation_metrics(self.generation, self.a, self.b, self.s, self.c, self.d,
                                  self.F_raw, self.F_net, self.weights, self.fallback, self.counts, self.cfg.R,
                                  self.theta, self.beta1, self.cfg.kappa)

    def run_generation(self):
        m = self.play_generation()
        self.reproduce(self.weights)
        self.generation += 1
        self._new_generation()
        return m

    def run(self):
        return [self.run_generation() for _ in range(self.cfg.G)]
