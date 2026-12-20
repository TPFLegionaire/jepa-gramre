/-
  Formal Problem Statement for v1.1.0 Contact-Transitive Controllability & Holonomic Ego-Motion
  Immunity (Lean 4.36.0):
    Theorem 13: Contact-Transitive Minimal Realization Under Reward-Free Random Play,
                Bursty Noisy-TV vs. Slow-Wallpaper Separation, and Action-Correlated
                Holonomic Ego-Shadows (Wrist-Camera Glare / Overhead Lamp Cast Shadows)
-/

/-- Dataset-integrated global controllability energy over `n_free` non-contact frames (with 0 direct
    motor gain on a resting object) and `k_contact` sparse Newtonian contact-event frames. -/
def DatasetIntegratedControllability (k_contact w_contact : Int) : Int :=
  k_contact * w_contact

/-- Scaled dataset-wide threshold `(n_free + k_contact) * tau_w` corresponding to sample-mean
    controllability `E[w] > tau_w` across `N = n_free + k_contact` transitions. -/
def DatasetThresholdScaled (n_free k_contact tau_w : Int) : Int :=
  (n_free + k_contact) * tau_w

/-- Pure 1-step inverse-dynamics / controllability predicate (`SMWM` / `CF-JEPA` regime): keeps any
    mode whose 1-step motor sensitivity exceeds `w_thresh`, without Hankel state-memory unmixing. -/
def NaiveIDMControllableKeep (w_int w_thresh : Int) : Prop :=
  w_thresh < w_int

/-- Dataset-averaged global Kalman predicate (`v1.0.1` pre-contact regime): keeps a mode only if
    dataset-averaged controllability or dataset-averaged policy observability clears noise. -/
def GlobalDatasetKalmanKeep (w_int w_thresh o_global tau_o : Int) : Prop :=
  (w_thresh < w_int) ∨ (tau_o < o_global)

/-- Contact-Transitive Minimal-Realization predicate (`v1.1.0` `CTC-JEPA`):
    (1) retains actuated body states with both controllable energy `w_thresh < w_int` and
        multi-step independent Hankel memory `tau_h < h_mem` (pruning memoryless holonomic shadows);
    (2) retains pre-contact policy-observable task targets `tau_o < o_global` (generalizing Theorem 12);
    (3) rescues sparse-contact passive physical objects whose contact-to-free Fisher innovation ratio
        `tau_f < f_ratio` AND canonical actuator-impulse alignment `tau_p < p_impulse` both clear noise
        (separating physical contact objects from bursty Noisy-TVs `p_tv <= tau_p` and slow wallpaper
        `f_wall <= tau_f`). -/
def ContactTransitiveKeep
    (w_int w_thresh h_mem tau_h o_global tau_o f_ratio tau_f p_impulse tau_p : Int) : Prop :=
  ((w_thresh < w_int) ∧ (tau_h < h_mem)) ∨ (tau_o < o_global) ∨ ((tau_f < f_ratio) ∧ (tau_p < p_impulse))

/-- Affine holonomic visual slave `s(x) = alpha * x + beta` (models rigid wrist-camera background
    shift or robot-arm cast shadow moving deterministically with ego-body configuration `x`). -/
def HolonomicSlave (alpha beta x : Int) : Int :=
  alpha * x + beta

/-- 1-step unconditioned squared temporal variation `(s(x1) - s(x0))^2` seen by 1-step IDM /
    difference-image objectives (`SMWM`, `CF-JEPA`, `MotionJEPA` `DISReg`). -/
def OneStepSlaveVariationSq (alpha beta x0 x1 : Int) : Int :=
  let ds := HolonomicSlave alpha beta x1 - HolonomicSlave alpha beta x0
  ds * ds

/-- Ego-state-conditioned innovation residual after projecting out the current/next actuated body
    configuration `alpha * x1 + beta`. -/
def HolonomicEgoResidualSq (alpha beta x1 : Int) : Int :=
  let resid := HolonomicSlave alpha beta x1 - (alpha * x1 + beta)
  resid * resid

/-- Telescoped two-leg displacement `(s(x1) - s(x0)) + (s(x0) - s(x1))` around a non-trivial
    closed actuator excursion `x0 -> x1 -> x0` with `x1 != x0`. -/
def ClosedLoopTwoLegHolonomy (alpha beta x0 x1 : Int) : Int :=
  (HolonomicSlave alpha beta x1 - HolonomicSlave alpha beta x0) +
  (HolonomicSlave alpha beta x0 - HolonomicSlave alpha beta x1)

/-- Downstream manipulation regret when a contact-reachable passive object (`v_obj > 0`, planning
    gain `c_obj > 0`) is retained (`kept = true`) versus quenched (`kept = false`). -/
def RandomPlayObjectRegret (kept : Bool) (c_obj v_obj : Int) : Int :=
  if kept then 0 else (c_obj * c_obj) * v_obj

/-- Squared motor-direction regret `(c_sh^2) * (delta_light^2)` injected into a policy or IDM
    probe (`c_sh != 0`) when a retained holonomic shadow reverses by `delta_light != 0` under
    flipped room illumination. -/
def FlippedLightingShadowRegret (c_sh delta_light : Int) : Int :=
  (c_sh * c_sh) * (delta_light * delta_light)

/-- Downstream shifted-room + flipped-lighting planning noise across `k_null` background channels
    and 1 holonomic shadow channel for `CTC-JEPA` (shadow pruned, clutter quenched to `eps_null`),
    naive IDM (clutter quenched to `eps_null`, shadow retained), and isotropic `SIGReg` (clutter
    unquenched at `bg_shift`, shadow retained). -/
def CTCPlanningNoise (k_null eps_null : Int) : Int :=
  k_null * eps_null

def NaiveIDMShadowNoise (k_null eps_null c_sh delta_light : Int) : Int :=
  k_null * eps_null + FlippedLightingShadowRegret c_sh delta_light

def IsotropicSIGRegShadowNoise (k_null bg_shift c_sh delta_light : Int) : Int :=
  k_null * bg_shift + FlippedLightingShadowRegret c_sh delta_light

/-- Theorem 13 Statement (`Contact-Transitive Controllability & Holonomic Ego-Shadow Immunity`):
    Under reward-free random play (`N = n_free + k_contact`, `o_play <= tau_o`) with sparse
    contact `k_contact * w_contact <= (n_free + k_contact) * tau_w`:
    (1) Both pure 1-step IDM (`NaiveIDMControllableKeep`) and pre-contact Kalman
        (`GlobalDatasetKalmanKeep`) discard passive physical objects and incur strictly positive
        manipulation regret `c_obj^2 * v_obj > 0`.
    (2) An action-correlated holonomic ego-shadow (`w_thresh < w_sh`, `h_sh <= tau_h`, `alpha != 0`,
        `x1 != x0`) fools 1-step IDM (`NaiveIDMControllableKeep w_sh w_thresh`), exhibits positive
        1-step variation `(s(x1) - s(x0))^2 > 0`, and injects strictly positive flipped-lighting
        regret `c_sh^2 * delta_light^2 > 0` (`c_sh != 0, delta_light != 0`), whereas its ego-conditioned
        residual and two-leg closed-loop holonomy both vanish (`= 0`, vs. `delta_push^2 > 0` for an
        irreversible object push) and `ContactTransitiveKeep` prunes it.
    (3) `ContactTransitiveKeep` simultaneously retains inertial actuated joints (`tau_h < h_ego`),
        generalizes Theorem 12 on goal-observable targets (`tau_o < o_goal`), rescues sparse-contact
        passive objects (`tau_f < f_obj /\ tau_p < p_obj`, `0` regret), rejects bursty Noisy-TVs
        (`tau_f < f_tv` yet `p_tv <= tau_p`), and rejects slow wallpaper (`f_wall <= tau_f`).
    (4) Under shifted backgrounds (`0 < k_null`, `0 <= eps_null < bg_shift`) and flipped lighting,
        `CTCPlanningNoise` is strictly lower than both `NaiveIDMShadowNoise` and
        `IsotropicSIGRegShadowNoise`. -/
def Theorem13_ContactTransitiveAndHolonomicImmunity : Prop :=
  ∀ (n_free k_contact w_act_int w_contact w_sh w_tv w_wall tau_w
     h_ego h_goal h_obj h_sh h_tv h_wall tau_h
     o_act o_goal o_play o_sh o_tv o_wall tau_o
     f_act f_goal f_obj f_sh f_tv f_wall tau_f
     p_act p_goal p_obj p_sh p_tv p_wall tau_p
     alpha beta x0 x1 delta_push c_obj v_obj
     c_sh delta_light k_null eps_null bg_shift : Int),
    let w_thresh := DatasetThresholdScaled n_free k_contact tau_w
    let w_obj_int := DatasetIntegratedControllability k_contact w_contact
    w_thresh < w_act_int →
    tau_h < h_ego →
    w_obj_int ≤ w_thresh →
    o_play ≤ tau_o →
    tau_f < f_obj →
    tau_p < p_obj →
    tau_o < o_goal →
    w_thresh < w_sh →
    h_sh ≤ tau_h →
    o_sh ≤ tau_o →
    f_sh ≤ tau_f →
    w_tv ≤ w_thresh →
    o_tv ≤ tau_o →
    tau_f < f_tv →
    p_tv ≤ tau_p →
    w_wall ≤ w_thresh →
    o_wall ≤ tau_o →
    f_wall ≤ tau_f →
    alpha ≠ 0 →
    x1 ≠ x0 →
    delta_push ≠ 0 →
    0 < c_obj →
    0 < v_obj →
    c_sh ≠ 0 →
    delta_light ≠ 0 →
    0 < k_null →
    0 ≤ eps_null →
    eps_null < bg_shift →
    ¬ NaiveIDMControllableKeep w_obj_int w_thresh ∧
    ¬ GlobalDatasetKalmanKeep w_obj_int w_thresh o_play tau_o ∧
    0 < RandomPlayObjectRegret false c_obj v_obj ∧
    NaiveIDMControllableKeep w_sh w_thresh ∧
    0 < OneStepSlaveVariationSq alpha beta x0 x1 ∧
    0 < FlippedLightingShadowRegret c_sh delta_light ∧
    HolonomicEgoResidualSq alpha beta x1 = 0 ∧
    ClosedLoopTwoLegHolonomy alpha beta x0 x1 = 0 ∧
    0 < delta_push * delta_push ∧
    ContactTransitiveKeep w_act_int w_thresh h_ego tau_h o_act tau_o f_act tau_f p_act tau_p ∧
    ContactTransitiveKeep w_wall w_thresh h_goal tau_h o_goal tau_o f_goal tau_f p_goal tau_p ∧
    ContactTransitiveKeep w_obj_int w_thresh h_obj tau_h o_play tau_o f_obj tau_f p_obj tau_p ∧
    RandomPlayObjectRegret true c_obj v_obj = 0 ∧
    ¬ ContactTransitiveKeep w_sh w_thresh h_sh tau_h o_sh tau_o f_sh tau_f p_sh tau_p ∧
    ¬ ContactTransitiveKeep w_tv w_thresh h_tv tau_h o_tv tau_o f_tv tau_f p_tv tau_p ∧
    ¬ ContactTransitiveKeep w_wall w_thresh h_wall tau_h o_wall tau_o f_wall tau_f p_wall tau_p ∧
    CTCPlanningNoise k_null eps_null < NaiveIDMShadowNoise k_null eps_null c_sh delta_light ∧
    CTCPlanningNoise k_null eps_null < IsotropicSIGRegShadowNoise k_null bg_shift c_sh delta_light
