/-
  Formal Problem Statement for v1.0.0 Kalman Controllability-Observability Duality (Lean 4.36.0):
    Theorem 12: Kalman Minimal-Realization Subspace Selection for Pre-Contact Manipulation
                (Resolving Pre-Contact Passive-Object Blindness Without Isotropic Clutter Leakage)
-/

/-- Pure Controllability-Gramian active-mode predicate (`w > tau_w` alone, `v0.1`..`v0.9`). -/
def ControllabilityOnlyKeep (w tau_w : Int) : Prop :=
  tau_w < w

/-- Dual Kalman Minimal-Realization active-mode predicate (`(w > tau_w) ∨ (o > tau_o)`):
    retains modes that are either directly motor-actuated (`W_H`) or causally observable (`O_H`)
    in demonstrator/policy actions and future controllable contact transitions. -/
def KalmanMinimalKeep (w o tau_w tau_o : Int) : Prop :=
  (tau_w < w) ∨ (tau_o < o)

/-- Pre-contact policy action MSE regret when a passive task object (`v_obj > 0`, policy gain
    `c_obj != 0`) is retained (`kept = true`) versus quenched (`kept = false`). -/
def PreContactPolicyRegret (kept : Bool) (c_obj v_obj : Int) : Int :=
  if kept then 0 else (c_obj * c_obj) * v_obj

/-- Shifted-background Latent-MPC planning noise across `k_null` true nuisance channels. -/
def ShiftedBackgroundPlanningNoise (k_null per_axis_shift : Int) : Int :=
  k_null * per_axis_shift

/-- Theorem 12 Statement (`Kalman Minimal-Realization Duality for Contact World Models`):
    In pre-contact manipulation (`PushT`, 14-DoF bimanual `ALOHA` peg-in-socket insertion),
    a resting tabletop object has zero immediate pre-contact linear motor derivative (`w_obj <= tau_w`),
    yet strictly positive causal policy/contact observability (`o_obj > tau_o`), whereas background
    clutter satisfies both `w_null <= tau_w` and `o_null <= tau_o`:
    (1) Pure `W_H`-only masking (`ControllabilityOnlyKeep`) rejects the resting task object and
        suffers strictly positive pre-contact grasping regret `c_obj^2 * v_obj > 0`.
    (2) Kalman Minimal-Realization masking (`KalmanMinimalKeep`) retains actuated robot modes,
        rescues pre-contact observable task objects (`0` pre-contact regret), and strictly rejects
        true `ker W_H ∩ ker O_H` background clutter.
    (3) Quenching `ker W_H ∩ ker O_H` strictly lowers shifted-background planning noise relative
        to unmasked isotropic `SIGReg` (`k_null * eps_null < k_null * bg_shift`). -/
def Theorem12_KalmanMinimalRealizationDuality : Prop :=
  ∀ (w_act w_obj w_null o_act o_obj o_null tau_w tau_o c_obj v_obj k_null bg_shift eps_null : Int),
    tau_w < w_act →
    w_obj ≤ tau_w →
    tau_o < o_obj →
    w_null ≤ tau_w →
    o_null ≤ tau_o →
    0 < c_obj →
    0 < v_obj →
    0 < k_null →
    eps_null < bg_shift →
    ¬ ControllabilityOnlyKeep w_obj tau_w ∧
    0 < PreContactPolicyRegret false c_obj v_obj ∧
    KalmanMinimalKeep w_act o_act tau_w tau_o ∧
    KalmanMinimalKeep w_obj o_obj tau_w tau_o ∧
    ¬ KalmanMinimalKeep w_null o_null tau_w tau_o ∧
    PreContactPolicyRegret true c_obj v_obj = 0 ∧
    ShiftedBackgroundPlanningNoise k_null eps_null < ShiftedBackgroundPlanningNoise k_null bg_shift
