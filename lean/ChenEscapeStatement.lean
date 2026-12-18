/-
  Formal Problem Statements for v0.4.0 Persistent-Background & Multi-D Clutter Escape (Lean 4.36.0):
    Theorem 7: Controllability-Gramian Escape from Persistent-Background Global Optima
               (Addressing Chen, arXiv:2612.26987 Theorems 1, 9, and 10)
    Theorem 8: Multi-Dimensional `SIGReg + IDM` (`A^2-JEPA`) Background-Clutter Dominance
               vs. `Balanced-GramReg` Nullspace Quenching
-/

/-- Action-blind isotropic objective (e.g. `LeJEPA`, `LeWorldModel`, or `SADL` at matched marginal
    variance `v_unit`): sums prediction refresh cost `r * v_unit` and marginal law penalty `pen_iso`. -/
def ActionBlindObjective (r v_unit pen_iso : Int) : Int :=
  r * v_unit + pen_iso

/-- `Balanced-GramReg + IDM` objective on an uncontrollable background factor (`W_H = 0`):
    incurs refresh cost `r_A * v_unit`, nullspace covariance quench penalty `lam_gram * v_unit^2`
    (since target variance on `ker W_H` is `0`, not `v_unit`), and irreducible action-entropy IDM loss
    `lam_idm * var_u`. -/
def BalancedGramRegBackgroundCost (r_A v_unit lam_gram lam_idm var_u : Int) : Int :=
  r_A * v_unit + lam_gram * (v_unit * v_unit) + lam_idm * var_u

/-- `Balanced-GramReg + IDM` objective on an action-controllable factor (`W_H > 0`):
    matches controllable target variance `v_unit` (zero covariance mismatch penalty) and incurs
    refresh cost `r_D * v_unit` plus controllable IDM residual `lam_idm * err_u` (`err_u <= var_u`). -/
def BalancedGramRegControlCost (r_D v_unit lam_idm err_u : Int) : Int :=
  r_D * v_unit + lam_idm * err_u

/-- Theorem 7 Statement (Persistent-Background Reversal):
    Whenever background `A` persists strictly longer than controllable state `D` (`r_A < r_D`,
    corresponding to retention rates `alpha > beta` in `arXiv:2612.26987`) at unit variance `v_unit > 0`:
      (a) Every action-blind marginal regularizer strictly prefers pure background `A` over
          controllable state `D`: `ActionBlindObjective r_A v_unit pen_iso < ActionBlindObjective r_D v_unit pen_iso`.
      (b) Whenever `Balanced-GramReg`'s nullspace penalty on `W_H = 0` plus IDM action-information
          gain exceeds the refresh gap (`(r_D - r_A) * v_unit < lam_gram * v_unit^2 + lam_idm * (var_u - err_u)`),
          `Balanced-GramReg + IDM` strictly reverses the optimum in favor of controllable state `D`:
          `BalancedGramRegControlCost r_D v_unit lam_idm err_u < BalancedGramRegBackgroundCost r_A v_unit lam_gram lam_idm var_u`. -/
def Theorem7_PersistentBackgroundEscape : Prop :=
  ∀ (r_A r_D v_unit pen_iso lam_gram lam_idm var_u err_u : Int),
    0 < v_unit →
    r_A < r_D →
    (r_D - r_A) * v_unit < lam_gram * (v_unit * v_unit) + lam_idm * (var_u - err_u) →
    ActionBlindObjective r_A v_unit pen_iso < ActionBlindObjective r_D v_unit pen_iso ∧
    BalancedGramRegControlCost r_D v_unit lam_idm err_u <
      BalancedGramRegBackgroundCost r_A v_unit lam_gram lam_idm var_u

/-- Theorem 8 Statement (Multi-Dimensional `SIGReg + IDM` Background Clutter vs. Nullspace Quench):
    In a `1 + K_null`-dimensional latent space (`K_null >= 1` uncontrollable channels alongside
    the controllable subspace of goal signal `ctrl_signal > 0`), adding an IDM head while keeping
    isotropic `SIGReg` (`A^2-JEPA`, `arXiv:2612.28528`) forces each of the `K_null` orthogonal
    uncontrollable channels to maintain unit-scale shift energy `bg_shift > 0`, whereas
    `Balanced-GramReg` quenches each nullspace channel to `eps_shift` (`0 <= eps_shift < bg_shift`).
    Whenever `ctrl_signal < K_null * bg_shift` and `K_null * eps_shift < ctrl_signal`:
      (a) Isotropic `SIGReg + IDM` suffers strict background-clutter dominance in goal L2 distance
          (`ctrl_signal < K_null * bg_shift`), and
      (b) `Balanced-GramReg + IDM` preserves strict controllable-signal dominance
          (`K_null * eps_shift < ctrl_signal`) with strictly lower total nuisance energy
          (`K_null * eps_shift < K_null * bg_shift`). -/
def Theorem8_MultiDimNullspaceClutterSuppression : Prop :=
  ∀ (K_null ctrl_signal bg_shift eps_shift : Int),
    0 < K_null →
    0 ≤ eps_shift →
    eps_shift < bg_shift →
    ctrl_signal < K_null * bg_shift →
    K_null * eps_shift < ctrl_signal →
    ctrl_signal < K_null * bg_shift ∧
    K_null * eps_shift < ctrl_signal ∧
    K_null * eps_shift < K_null * bg_shift
