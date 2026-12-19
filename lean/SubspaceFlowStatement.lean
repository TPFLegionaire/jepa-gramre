/-
  Formal Problem Statement for v0.6.0 Gramian Subspace Flow (Lean 4.36.0):
    Theorem 9: Deterministic L2 Symmetric Contact Bifurcation Midpoint Collapse
               vs. Controllable-Gramian Subspace Conditional Flow Isolation
-/

/-- Squared L2 prediction risk of a deterministic predictor output `z_hat` across a symmetric
    two-branch contact bifurcation `{z0 + delta, z0 - delta}` (e.g., head-on T-block pushing where
    infinitesimal contact offset rotates the block clockwise `+delta` or counter-clockwise `-delta`). -/
def SymmetricBifurcationL2Risk (z_hat z0 delta : Int) : Int :=
  (z_hat - (z0 + delta)) * (z_hat - (z0 + delta)) +
  (z_hat - (z0 - delta)) * (z_hat - (z0 - delta))

/-- Squared branch-tracking error of a mode-conditioned flow sample `z_flow = z0 + sign * delta`
    on the realized branch `z_branch = z0 + sign * delta` (`sign in {-1, +1}`). -/
def ModeResolvedFlowBranchError (z0 delta sign : Int) : Int :=
  let z_flow := z0 + sign * delta
  let z_true := z0 + sign * delta
  (z_flow - z_true) * (z_flow - z_true)

/-- Total rollout squared error of full-ambient Flow Matching across `d_ctrl` controllable axes
    and `K_null` isotropic-SIGReg distractor axes (each carrying unpredictable transition variance
    `v_null` plus per-axis flow score estimation error `e_flow`). -/
def AmbientLatentFlowError (d_ctrl K_null e_flow v_null : Int) : Int :=
  d_ctrl * e_flow + K_null * (v_null + e_flow)

/-- Total rollout squared error of `GramianSubspaceFlow` restricted strictly to the `d_ctrl`
    Controllability-Gramian axes while `Balanced-GramReg` quenches the `K_null` uncontrollable axes
    to residual variance `eps_null` (`0 <= eps_null < v_null`, zero flow network parameters on `ker W_H`). -/
def GramianSubspaceFlowError (d_ctrl K_null e_flow eps_null : Int) : Int :=
  d_ctrl * e_flow + K_null * eps_null

/-- Theorem 9 Statement (`Gramian Subspace Flow`):
    For any nominal state `z0`, non-zero contact bifurcation amplitude `delta != 0`, candidate
    deterministic prediction `z_hat`, and latent space with `K_null > 0` uncontrollable channels:
      (1) Exact Midpoint Decomposition:
          `SymmetricBifurcationL2Risk z_hat z0 delta = 2 * ((z_hat - z0) * (z_hat - z0)) + 2 * (delta * delta)`.
      (2) Strict Midpoint Collapse & Dead-Zone Floor:
          The unbranched midpoint `z_hat = z0` uniquely minimizes deterministic L2 risk
          (`z_hat != z0 -> SymmetricBifurcationL2Risk z0 z0 delta < SymmetricBifurcationL2Risk z_hat z0 delta`),
          yet suffers strictly positive irreducible bifurcation error `0 < SymmetricBifurcationL2Risk z0 z0 delta`,
          whereas a branch-resolved flow trajectory achieves exact zero error (`ModeResolvedFlowBranchError z0 delta sign = 0`).
      (3) Strict Subspace Isolation Advantage over Ambient Latent Flow:
          Whenever `0 < K_null`, `0 <= e_flow`, and `eps_null < v_null`, restricting Flow Matching to
          the Controllability-Gramian subspace strictly reduces rollout error:
          `GramianSubspaceFlowError d_ctrl K_null e_flow eps_null < AmbientLatentFlowError d_ctrl K_null e_flow v_null`. -/
def Theorem9_GramianSubspaceFlowBifurcation : Prop :=
  ∀ (z_hat z0 delta sign d_ctrl K_null e_flow v_null eps_null : Int),
    delta ≠ 0 →
    0 < K_null →
    0 ≤ e_flow →
    eps_null < v_null →
    SymmetricBifurcationL2Risk z_hat z0 delta =
      2 * ((z_hat - z0) * (z_hat - z0)) + 2 * (delta * delta) ∧
    (z_hat ≠ z0 → SymmetricBifurcationL2Risk z0 z0 delta < SymmetricBifurcationL2Risk z_hat z0 delta) ∧
    0 < SymmetricBifurcationL2Risk z0 z0 delta ∧
    ModeResolvedFlowBranchError z0 delta sign = 0 ∧
    GramianSubspaceFlowError d_ctrl K_null e_flow eps_null <
      AmbientLatentFlowError d_ctrl K_null e_flow v_null
