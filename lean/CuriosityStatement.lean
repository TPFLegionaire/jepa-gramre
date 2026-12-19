/-
  Formal Problem Statement for v0.7.0 Gramian Curiosity (Lean 4.36.0):
    Theorem 10: Noisy-TV Hijack of Ambient Latent Curiosity
                vs. Controllability-Gramian Subspace Exploration Priority Reversal
-/

/-- Intrinsic curiosity reward of an isotropic / full-latent prediction-error explorer
    (`||p(z_t, a_t) - z_{t+1}||_2^2`, e.g., RND / Plan2Explore / ambient ICM under SIGReg)
    decomposed into controllable physical prediction surprise `e_ctrl` and `K_null`
    uncontrollable distractor axes (`ker W_H`) each exhibiting stochastic innovation `xi_null`. -/
def AmbientCuriosityReward (e_ctrl K_null xi_null : Int) : Int :=
  e_ctrl + K_null * xi_null

/-- Intrinsic curiosity reward projected strictly onto the orthonormal Controllability-Gramian
    basis `U_ctrl` (`||U_ctrl^T (p(z_t, a_t) - z_{t+1})||_2^2`), which assigns exact zero weight
    to `ker W_H`. -/
def GramianProjectedCuriosity (e_ctrl : Int) : Int :=
  e_ctrl

/-- Intrinsic curiosity reward under finite-sample approximate Gramian projection with quenched
    per-axis residual nullspace leakage `eps_null`. -/
def GramianQuenchedCuriosity (e_ctrl K_null eps_null : Int) : Int :=
  e_ctrl + K_null * eps_null

/-- Theorem 10 Statement (`Gramian Curiosity — Noisy-TV Immunity`):
    Compare two candidate actions during online world-model data collection:
      - `a_tv` (Noisy-TV trap): zero controllable physical learning progress (`e_ctrl_tv = 0`),
        but triggers high uncontrollable distractor variance `xi_tv` across `K_null > 0` null axes.
      - `a_phys` (Unlearned controllable regime): strictly positive reducible physical surprise
        `0 < e_ctrl`, with baseline background innovation `xi_base`.
    Whenever `e_ctrl < K_null * (xi_tv - xi_base)`, `0 <= eps_base`, and `K_null * eps_tv < e_ctrl`:
      (1) Ambient Curiosity Noisy-TV Hijack:
          `AmbientCuriosityReward e_ctrl K_null xi_base < AmbientCuriosityReward 0 K_null xi_tv`
          (full-latent curiosity strictly prefers the zero-progress Noisy-TV trap over physical discovery).
      (2) Exact `U_ctrl` Projection Zero-TV Immunity:
          `GramianProjectedCuriosity 0 = 0` and
          `GramianProjectedCuriosity 0 < GramianProjectedCuriosity e_ctrl`.
      (3) Finite-Sample Quenched Priority Reversal:
          `GramianQuenchedCuriosity 0 K_null eps_tv < GramianQuenchedCuriosity e_ctrl K_null eps_base`
          (Gramian-projected curiosity strictly reverses autonomous exploration back onto `a_phys`). -/
def Theorem10_GramianCuriosityNoisyTVImmunity : Prop :=
  ∀ (e_ctrl K_null xi_tv xi_base eps_tv eps_base : Int),
    0 < K_null →
    0 < e_ctrl →
    e_ctrl < K_null * (xi_tv - xi_base) →
    0 ≤ eps_base →
    K_null * eps_tv < e_ctrl →
    AmbientCuriosityReward e_ctrl K_null xi_base < AmbientCuriosityReward 0 K_null xi_tv ∧
    GramianProjectedCuriosity 0 = 0 ∧
    GramianProjectedCuriosity 0 < GramianProjectedCuriosity e_ctrl ∧
    GramianQuenchedCuriosity 0 K_null eps_tv < GramianQuenchedCuriosity e_ctrl K_null eps_base
