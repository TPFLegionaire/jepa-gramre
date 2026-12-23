/-
  Formal Problem Statement for v1.3.0 Multi-Camera Occlusion Belief Filtering & Object Permanence
  in Lean 4.36.0:
    Theorem 15: Single-Camera Blackout Vulnerability of Concatenated Encoders, Precision-Gated
                Occlusion Invariance, Causal `U_world` Posterior Error Contraction, Total-Occlusion
                Object Permanence, and Clutter-Free Belief Velocity Memory.
-/

/-- Squared two-camera unweighted sum residual `((y1 + y2) - 2*w)^2` modeling naive multi-camera
    concatenation / equal-weight pooling when camera 1 observes `y1` and camera 2 observes `y2`. -/
def UnweightedTwoCamSqResidual (w y1 y2 : Int) : Int :=
  let r := (y1 + y2) - 2 * w
  r * r

/-- Precision-gated causal `U_world` belief numerator:
    `tau_dyn * w_prior + tau1 * y1 + tau2 * y2`, with total precision `tau_dyn + tau1 + tau2`. -/
def PrecisionBeliefNumerator (tau_dyn w_prior tau1 y1 tau2 y2 : Int) : Int :=
  tau_dyn * w_prior + tau1 * y1 + tau2 * y2

def TotalBeliefPrecision (tau_dyn tau1 tau2 : Int) : Int :=
  tau_dyn + tau1 + tau2

/-- Cross-multiplied posterior residual `BeliefNum - tau_tot * w`. Dividing by `tau_tot > 0`
    equals `w_post - w`, so comparing `(BeliefScaledResidual)^2` against `(tau_tot * err)^2`
    compares `(w_post - w)^2` against `err^2` in exact integer arithmetic without rounding. -/
def BeliefScaledResidual (tau_dyn w_prior tau1 y1 tau2 y2 w : Int) : Int :=
  PrecisionBeliefNumerator tau_dyn w_prior tau1 y1 tau2 y2 -
    (TotalBeliefPrecision tau_dyn tau1 tau2) * w

/-- Ambient finite-difference velocity squared error `((w_hat_t - w_hat_prev) - (w_t - w_prev))^2 + (b_t - b_prev)^2`
    when moving background clutter changes from `b_prev` to `b_t` across consecutive frames. -/
def AmbientVelocitySqError (w_t w_prev w_hat_t w_hat_prev b_t b_prev : Int) : Int :=
  let dw_err := (w_hat_t - w_hat_prev) - (w_t - w_prev)
  let db := b_t - b_prev
  dw_err * dw_err + db * db

/-- `U_world`-projected belief velocity squared error (`ker W_H` background modes projected to `0`). -/
def WorldProjectedVelocitySqError (w_t w_prev w_hat_t w_hat_prev : Int) : Int :=
  let dw_err := (w_hat_t - w_hat_prev) - (w_t - w_prev)
  dw_err * dw_err

/-- Theorem 15 Statement (`Multi-Camera Occlusion Belief Filtering & Object Permanence in U_world`):
    (1) **Concatenated / Unweighted Occlusion Blow-Up:** When camera 1 suffers occlusion or specular
        glare `y1 = w + xi1` with `|xi1| >= M > 0` while camera 2 is unoccluded (`y2 = w`), unweighted
        multi-camera pooling suffers squared residual `>= M^2 > 0`.
    (2) **Exact Zero-Precision Occlusion Invariance:** When an occluded/uniform-entropy camera receives
        gate precision `tau1 = 0`, `PrecisionBeliefNumerator` is identically invariant to arbitrarily
        large corruption `xi1` on camera 1 (`y1 = w + xi1` vs `y1 = w`).
    (3) **Strict Causal + Wrist Posterior Contraction:** With `tau_dyn > 0`, `tau2 > 0`, `tau1 = 0`,
        unoccluded wrist camera `y2 = w`, and nonzero dynamics prediction error `w_prior = w + eps_dyn`
        (`eps_dyn != 0`), posterior precision strictly dominates both `tau_dyn` and `tau2`, and
        cross-multiplied squared posterior error `(BeliefScaledResidual)^2` is strictly smaller than
        open-loop dynamics error `(tau_tot * eps_dyn)^2`.
    (4) **Total-Occlusion Object Permanence ("Basketball Behind Pillar"):** Under simultaneous blackout
        of both cameras (`tau1 = 0, tau2 = 0`) with severe visual corruption `eps_dyn^2 < xi1^2`,
        the belief update rejects both corrupted views (`BeliefScaledResidual = tau_dyn * eps_dyn`) and
        achieves strictly smaller normalized squared error than single-frame occluded encoding.
    (5) **Clutter-Free Velocity Memory:** When moving background clutter changes (`b_t != b_prev`),
        `U_world`-projected belief velocity achieves strictly lower squared error than ambient velocity. -/
def Theorem15_OcclusionPersistentWorldBelief : Prop :=
  ∀ (w xi1 xi2 eps_dyn M tau_dyn tau2 w_prev b_t b_prev : Int),
    0 < M →
    M ≤ Int.natAbs xi1 →
    0 < tau_dyn →
    0 < tau2 →
    eps_dyn ≠ 0 →
    eps_dyn * eps_dyn < xi1 * xi1 →
    b_t ≠ b_prev →
    M * M ≤ UnweightedTwoCamSqResidual w (w + xi1) w ∧
    PrecisionBeliefNumerator tau_dyn (w + eps_dyn) 0 (w + xi1) tau2 w =
      PrecisionBeliefNumerator tau_dyn (w + eps_dyn) 0 w tau2 w ∧
    tau_dyn < TotalBeliefPrecision tau_dyn 0 tau2 ∧
    tau2 < TotalBeliefPrecision tau_dyn 0 tau2 ∧
    (BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) tau2 w w) *
      (BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) tau2 w w) <
      ((TotalBeliefPrecision tau_dyn 0 tau2) * eps_dyn) *
      ((TotalBeliefPrecision tau_dyn 0 tau2) * eps_dyn) ∧
    BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) 0 (w + xi2) w = tau_dyn * eps_dyn ∧
    (BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) 0 (w + xi2) w) *
      (BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) 0 (w + xi2) w) <
      (tau_dyn * xi1) * (tau_dyn * xi1) ∧
    WorldProjectedVelocitySqError w w_prev w w_prev = 0 ∧
    WorldProjectedVelocitySqError w w_prev w w_prev <
      AmbientVelocitySqError w w_prev w w_prev b_t b_prev
