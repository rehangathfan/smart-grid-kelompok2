import numpy as np
import matplotlib.pyplot as plt

class SmartGridFuzzySystem:
    """
    Mamdani Fuzzy Inference System (Model E Decision-Support Layer)
    Output Grid Risk: Secure - Alert - Unstable - Critical (Spesifikasi Kelompok 2)
    """
    def __init__(self):
        self.risk_universe = np.linspace(0, 100, 501)
        self.rules = [
            ("Low",    "Low",      "Secure"),
            ("Low",    "Moderate", "Secure"),
            ("Low",    "High",     "Alert"),
            ("Medium", "Low",      "Alert"),
            ("Medium", "Moderate", "Alert"),
            ("Medium", "High",     "Unstable"),
            ("High",   "Low",      "Unstable"),
            ("High",   "Moderate", "Critical"),
            ("High",   "High",     "Critical"),
        ]

    @staticmethod
    def _trapmf(x, a, b, c, d):
        return np.maximum(0.0, np.minimum(np.minimum((x - a) / (b - a + 1e-9), 1.0), (d - x) / (d - c + 1e-9)))

    @staticmethod
    def _trimf(x, a, b, c):
        return np.maximum(0.0, np.minimum((x - a) / (b - a + 1e-9), (c - x) / (c - b + 1e-9)))

    def fuzzify_prob_unstable(self, p: float) -> dict:
        return {
            "Low": float(self._trapmf(p, -0.1, 0.0, 0.25, 0.45)),
            "Medium": float(self._trimf(p, 0.30, 0.50, 0.70)),
            "High": float(self._trapmf(p, 0.55, 0.75, 1.0, 1.1)),
        }

    def fuzzify_grid_stress(self, s: float) -> dict:
        return {
            "Low": float(self._trapmf(s, -0.1, 0.0, 0.25, 0.45)),
            "Moderate": float(self._trimf(s, 0.30, 0.50, 0.75)),
            "High": float(self._trapmf(s, 0.60, 0.80, 1.0, 1.1)),
        }

    def output_mfs(self) -> dict:
        u = self.risk_universe
        return {
            "Secure": self._trapmf(u, -1.0, 0.0, 20.0, 35.0),
            "Alert": self._trimf(u, 25.0, 42.5, 60.0),
            "Unstable": self._trimf(u, 50.0, 67.5, 85.0),
            "Critical": self._trapmf(u, 75.0, 88.0, 100.0, 101.0),
        }

    @staticmethod
    def compute_physical_stress(raw_input: dict) -> float:
        # Di dataset UCI 471, tau1..4 (0.5..10) dan g1..4 (0.05..1.0) berkorelasi negatif langsung dengan stabilitas
        taus = [raw_input.get(f"tau{i}", 5.0) for i in range(1, 5)]
        gs = [raw_input.get(f"g{i}", 0.5) for i in range(1, 5)]
        norm_tau = np.clip((np.mean(taus) - 0.5) / 9.5, 0.0, 1.0)
        norm_g = np.clip((np.mean(gs) - 0.05) / 0.95, 0.0, 1.0)
        return float(0.5 * norm_tau + 0.5 * norm_g)

    def evaluate(self, prob_unstable: float, raw_input: dict) -> dict:
        stress_idx = self.compute_physical_stress(raw_input)
        mu_prob = self.fuzzify_prob_unstable(prob_unstable)
        mu_stress = self.fuzzify_grid_stress(stress_idx)
        out_mfs = self.output_mfs()

        aggregated = np.zeros_like(self.risk_universe)
        active_rules = []

        for p_term, s_term, out_term in self.rules:
            strength = min(mu_prob[p_term], mu_stress[s_term])
            if strength > 0:
                active_rules.append({
                    "Rule": f"IF Prob_Unstable is {p_term} AND Grid_Stress is {s_term} THEN Risk is {out_term}",
                    "Firing Strength": round(strength, 4)
                })
                aggregated = np.maximum(aggregated, np.minimum(strength, out_mfs[out_term]))

        if np.sum(aggregated) == 0:
            risk_score = prob_unstable * 100.0
        else:
            risk_score = float(np.sum(self.risk_universe * aggregated) / np.sum(aggregated))

        if risk_score < 30:
            decision = "Secure"
            action = "Operasi grid stabil. Pertahankan beban dan jadwal pembangkitan normal."
        elif risk_score < 55:
            decision = "Alert"
            action = "Fluktuasi terdeteksi. Pantau waktu respons node (tau) dan siapkan cadangan daya."
        elif risk_score < 78:
            decision = "Unstable"
            action = "Risiko ketidakstabilan tinggi! Lakukan penyesuaian droop/elastisitas beban segera."
        else:
            decision = "Critical"
            action = "BAHAYA INSTABILITAS GRID! Aktifkan proteksi otomatis & load shedding darurat."

        return {
            "risk_score": round(risk_score, 2),
            "decision": decision,
            "action": action,
            "stress_index": round(stress_idx, 4),
            "mu_prob": mu_prob,
            "mu_stress": mu_stress,
            "active_rules": active_rules,
            "aggregated_mf": aggregated
        }

    def evaluate_batch(self, prob_unstable, raw_df):
        """Evaluasi FIS untuk banyak sampel (data uji). Mengembalikan DataFrame: risk_score, decision, stress_index."""
        import pandas as pd
        rows = []
        for p, (_, row) in zip(prob_unstable, raw_df.iterrows()):
            res = self.evaluate(float(p), row.to_dict())
            rows.append({"risk_score": res["risk_score"], "decision": res["decision"], "stress_index": res["stress_index"]})
        return pd.DataFrame(rows)

    def save_membership_plot(self, save_path: str):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))

        p_x = np.linspace(0, 1, 200)
        axes[0].plot(p_x, [self.fuzzify_prob_unstable(v)["Low"] for v in p_x], label="Low", lw=2)
        axes[0].plot(p_x, [self.fuzzify_prob_unstable(v)["Medium"] for v in p_x], label="Medium", lw=2)
        axes[0].plot(p_x, [self.fuzzify_prob_unstable(v)["High"] for v in p_x], label="High", lw=2)
        axes[0].set_title("Input 1: Probabilitas Unstable (NN)")
        axes[0].set_xlabel("Probabilitas [0 - 1]")
        axes[0].set_ylabel("Derajat Keanggotaan")
        axes[0].legend()

        axes[1].plot(p_x, [self.fuzzify_grid_stress(v)["Low"] for v in p_x], label="Low", lw=2)
        axes[1].plot(p_x, [self.fuzzify_grid_stress(v)["Moderate"] for v in p_x], label="Moderate", lw=2)
        axes[1].plot(p_x, [self.fuzzify_grid_stress(v)["High"] for v in p_x], label="High", lw=2)
        axes[1].set_title("Input 2: Indeks Stres Fisik Grid (tau & g)")
        axes[1].set_xlabel("Indeks Stres [0 - 1]")
        axes[1].legend()

        out_mfs = self.output_mfs()
        for label, mf in out_mfs.items():
            axes[2].plot(self.risk_universe, mf, label=label, lw=2)
        axes[2].set_title("Output: Grid Risk Score")
        axes[2].set_xlabel("Risk Score [0 - 100]")
        axes[2].legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
