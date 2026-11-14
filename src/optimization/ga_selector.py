import numpy as np
import pandas as pd
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def assert_raw_features(X: pd.DataFrame) -> None:
    """GA/PSO harus menerima fitur MENTAH. Jika kolom sudah berstandar (mean 0, std 1) berarti
    data ter-scaling global ikut masuk cross-validation -> statistik fold validasi bocor."""
    if np.allclose(X.mean().values, 0.0, atol=1e-6) and np.allclose(X.std(ddof=0).values, 1.0, atol=1e-6):
        raise ValueError("X tampak sudah di-StandardScaler. Berikan X_train_raw; scaling dilakukan di dalam tiap fold.")


class GAFeatureSelector:
    def __init__(self, population_size=15, n_generations=10, crossover_rate=0.8,
                 mutation_rate=0.05, tournament_size=3, elitism=2, cv_folds=2,
                 feature_penalty=0.01, random_state=42, verbose=True):
        self.pop_size = population_size
        self.n_gen = n_generations
        self.pc = crossover_rate
        self.pm = mutation_rate
        self.k = tournament_size
        self.elitism = elitism
        self.cv_folds = cv_folds
        self.penalty = feature_penalty
        self.verbose = verbose
        self.rng = np.random.RandomState(random_state)

    def _tournament_select(self, pop: np.ndarray, fitness: np.ndarray) -> np.ndarray:
        idx = self.rng.choice(self.pop_size, size=self.k, replace=False)
        return pop[idx[np.argmax(fitness[idx])]].copy()

    def _crossover(self, p1: np.ndarray, p2: np.ndarray):
        if self.rng.rand() < self.pc and len(p1) > 1:
            pt = self.rng.randint(1, len(p1))
            c1 = np.concatenate([p1[:pt], p2[pt:]])
            c2 = np.concatenate([p2[:pt], p1[pt:]])
            return c1, c2
        return p1.copy(), p2.copy()

    def _mutate(self, chrom: np.ndarray) -> np.ndarray:
        mask = self.rng.rand(len(chrom)) < self.pm
        chrom[mask] = 1 - chrom[mask]
        if np.sum(chrom) == 0:
            chrom[self.rng.randint(0, len(chrom))] = 1
        return chrom

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """X = fitur MENTAH data train. StandardScaler di-fit di dalam tiap fold CV (anti-leakage)."""
        assert_raw_features(X)
        n_features = X.shape[1]
        pop = self.rng.randint(0, 2, size=(self.pop_size, n_features))
        for i in range(self.pop_size):
            if np.sum(pop[i]) == 0:
                pop[i, self.rng.randint(0, n_features)] = 1

        best_fitness_history = []
        best_chromosome = pop[0].copy()
        best_fitness = -np.inf

        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=42)

        for gen in range(self.n_gen):
            fitness = np.zeros(self.pop_size)
            for idx_c, chrom in enumerate(pop):
                if np.sum(chrom) == 0:
                    fitness[idx_c] = -1.0
                    continue

                features_idx = np.where(chrom == 1)[0]
                X_sub = X.iloc[:, features_idx]

                # Pipeline: scaler dilatih ulang pada bagian-latih tiap fold, lalu diterapkan ke bagian-validasi
                clf = make_pipeline(
                    StandardScaler(),
                    MLPClassifier(
                        hidden_layer_sizes=(50,),
                        max_iter=40,
                        random_state=42,
                        early_stopping=True,
                        n_iter_no_change=5
                    )
                )
                scores = cross_val_score(clf, X_sub, y, cv=cv, scoring='accuracy', n_jobs=-1)
                acc = float(np.mean(scores))

                fitness[idx_c] = acc - (self.penalty * (np.sum(chrom) / n_features))

            max_idx = np.argmax(fitness)
            if fitness[max_idx] > best_fitness:
                best_fitness = float(fitness[max_idx])
                best_chromosome = pop[max_idx].copy()

            best_fitness_history.append(best_fitness)
            if self.verbose:
                print(f"Gen {gen+1:02d}/{self.n_gen:02d} | Best GA Fitness: {best_fitness:.4f} | Fitur Aktif: {int(np.sum(best_chromosome))}/{n_features}")

            elite_indices = np.argsort(fitness)[-self.elitism:]
            next_pop = [pop[i].copy() for i in elite_indices]

            while len(next_pop) < self.pop_size:
                p1 = self._tournament_select(pop, fitness)
                p2 = self._tournament_select(pop, fitness)
                c1, c2 = self._crossover(p1, p2)
                next_pop.append(self._mutate(c1))
                if len(next_pop) < self.pop_size:
                    next_pop.append(self._mutate(c2))

            pop = np.array(next_pop)

        self.best_chromosome_ = best_chromosome.copy()
        self.best_fitness_ = best_fitness
        selected_indices = np.where(best_chromosome == 1)[0]
        selected_features = list(X.columns[selected_indices])
        return selected_features, best_fitness_history
