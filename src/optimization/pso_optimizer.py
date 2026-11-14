import numpy as np
from typing import Dict, Tuple, Callable

class PSOOptimizer:
    def __init__(self, n_particles: int, n_iterations: int, bounds: Dict[str, Tuple[float, float]],
                 w: float = 0.7, c1: float = 1.5, c2: float = 1.5, random_state: int = 42, verbose: bool = True,
                 log_scale_params=()):
        self.n_particles = n_particles
        self.n_iterations = n_iterations
        self.bounds = bounds
        self.param_names = list(bounds.keys())
        self.dim = len(self.param_names)
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.verbose = verbose
        self.log_scale_params = set(log_scale_params)   # parameter yang disampel log-uniform
        self.rng = np.random.RandomState(random_state)

    def _decode_position(self, pos: np.ndarray) -> dict:
        params = {}
        for i, name in enumerate(self.param_names):
            low, high = self.bounds[name]
            if name in self.log_scale_params:
                # log-uniform: posisi [0,1] dipetakan secara eksponensial, tiap dekade mendapat porsi ruang yang sama
                val = float(np.exp(np.log(low) + pos[i] * (np.log(high) - np.log(low))))
            else:
                val = low + pos[i] * (high - low)
            if "hidden_layer" in name:
                params[name] = int(round(val))
            else:
                params[name] = float(val)
        return params

    def optimize(self, fitness_func: Callable[[dict], float]) -> Tuple[dict, float, list]:
        X = self.rng.uniform(0.0, 1.0, size=(self.n_particles, self.dim))
        V = self.rng.uniform(-0.1, 0.1, size=(self.n_particles, self.dim))

        pbest_pos = X.copy()
        pbest_val = np.full(self.n_particles, -np.inf)

        gbest_pos = X[0].copy()
        gbest_val = -np.inf
        history_gbest = []

        if self.verbose:
            print(f"--- MEMULAI OPTIMASI PSO ({self.n_particles} Partikel | {self.n_iterations} Iterasi) ---")

        for it in range(self.n_iterations):
            for i in range(self.n_particles):
                params = self._decode_position(X[i])
                score = fitness_func(params)

                if score > pbest_val[i]:
                    pbest_val[i] = score
                    pbest_pos[i] = X[i].copy()

                if score > gbest_val:
                    gbest_val = score
                    gbest_pos = X[i].copy()

            r1 = self.rng.uniform(0, 1, size=(self.n_particles, self.dim))
            r2 = self.rng.uniform(0, 1, size=(self.n_particles, self.dim))

            V = (self.w * V + self.c1 * r1 * (pbest_pos - X) + self.c2 * r2 * (gbest_pos - X))
            V = np.clip(V, -0.2, 0.2)
            X = np.clip(X + V, 0.0, 1.0)

            history_gbest.append(gbest_val)
            if self.verbose:
                print(f"Iterasi {it+1:02d}/{self.n_iterations:02d} | Best CV Fitness: {gbest_val:.4f}")

        best_params = self._decode_position(gbest_pos)
        return best_params, gbest_val, history_gbest
