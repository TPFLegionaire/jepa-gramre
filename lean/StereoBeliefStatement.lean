/-
  Formal Problem Statement for v1.4.0 Complementary 3D Stereo Observability &
  Anisotropic Precision-Gated Multi-View Fusion in Lean 4.36.0:
    Theorem 16: Camera-0 Slaving Depth Loss, Naive Joint-Whitening Cross-Camera Illumination
                Amplification, Isotropic Foreshortening Shrinkage Bias, and Anisotropic
                Directional-Precision 3D Stereo Fusion & Occlusion Marginalization in `U_world`.
-/

/-- Squared 3D reconstruction error when `U_world` is anchored strictly on Camera 0 (`overhead`),
    which observes `(ws, wx, 0)` and foreshortens vertical elevation/pitch `wz` (`v0.3.0` clean gap). -/
def Camera0SlavedStereoSqError (ws wx wz : Int) : Int :=
  let ds := ws - ws
  let dx := wx - wx
  let dz := (0 : Int) - wz
  ds * ds + dx * dx + dz * dz

/-- Antisymmetric cross-camera difference mode `y0 - y1` along a shared coordinate `ws`. -/
def CrossViewAntisymMode (y0 y1 : Int) : Int :=
  y0 - y1

/-- Action-controlled innovation energy `(b_z * u)^2` on Camera 1's orthogonal complement residual
    `(I - P_{h0}) h1`, versus zero 1-step temporal innovation `(L_shift - L_shift)^2` on a static
    cross-camera illumination offset `L_shift`. -/
def ControlledStereoInnovationSq (b_z u : Int) : Int :=
  (b_z * u) * (b_z * u)

def UncontrolledStaticLightingInnovationSq (L_shift : Int) : Int :=
  let dL := L_shift - L_shift
  dL * dL

/-- Cross-multiplied posterior residual under isotropic scalar camera precisions `(tau0, tau1)` on an
    axis `w_ax` (such as vertical `wz` where foreshortened Camera 0 outputs `y0_ax = 0`). -/
def IsotropicAxisScaledResidual (tau_dyn w_prior tau0 y0_ax tau1 y1_ax w_ax : Int) : Int :=
  (tau_dyn * w_prior + tau0 * y0_ax + tau1 * y1_ax) - (tau_dyn + tau0 + tau1) * w_ax

/-- Total precision on a specific causal axis under frame gates `(g0, g1)` and directional
    observability precisions `(tau0_ax, tau1_ax)`. -/
def AnisotropicAxisTotalPrecision (tau_dyn g0 tau0_ax g1 tau1_ax : Int) : Int :=
  tau_dyn + g0 * tau0_ax + g1 * tau1_ax

/-- Cross-multiplied posterior numerator under anisotropic directional camera precision:
    `tau_dyn * w_prior + (g0 * tau0_ax) * y0_ax + (g1 * tau1_ax) * y1_ax`. -/
def AnisotropicAxisNumerator (tau_dyn w_prior g0 tau0_ax y0_ax g1 tau1_ax y1_ax : Int) : Int :=
  tau_dyn * w_prior + (g0 * tau0_ax) * y0_ax + (g1 * tau1_ax) * y1_ax

/-- Cross-multiplied posterior residual `Numerator - TotalPrecision * w_ax` on a single 3D subspace axis. -/
def AnisotropicAxisScaledResidual (tau_dyn w_prior g0 tau0_ax y0_ax g1 tau1_ax y1_ax w_ax : Int) : Int :=
  AnisotropicAxisNumerator tau_dyn w_prior g0 tau0_ax y0_ax g1 tau1_ax y1_ax -
    (AnisotropicAxisTotalPrecision tau_dyn g0 tau0_ax g1 tau1_ax) * w_ax

/-- Sum of squared cross-multiplied residuals across `U_shared`, `U_{cam0 \ cam1}`, and `U_{cam1 \ cam0}`
    when Camera 0 has directional precisions `(tau0_s, tau0_x, 0)` and Camera 1 has `(tau1_s, 0, tau1_z)`. -/
def AnisotropicStereo3DSqResidual
    (tau_dyn : Int)
    (wp_s wp_x wp_z : Int)
    (g0 tau0_s tau0_x y0_s y0_x y0_z : Int)
    (g1 tau1_s tau1_z y1_s y1_x y1_z : Int)
    (ws wx wz : Int) : Int :=
  let rs := AnisotropicAxisScaledResidual tau_dyn wp_s g0 tau0_s y0_s g1 tau1_s y1_s ws
  let rx := AnisotropicAxisScaledResidual tau_dyn wp_x g0 tau0_x y0_x g1 0 y1_x wx
  let rz := AnisotropicAxisScaledResidual tau_dyn wp_z g0 0 y0_z g1 tau1_z y1_z wz
  rs * rs + rx * rx + rz * rz

/-- Theorem 16 Statement (`Complementary 3D Stereo Observability & Anisotropic Precision-Gated Multi-View Fusion`):
    (1) **Camera-0 Slaving Foreshortened Depth Floor (`v0.3.0` Clean Gap):** Slaving Camera 1 (`side`) to
        predict Camera 0 (`overhead`) incurs squared 3D error `wz^2 >= Hz^2 > 0` whenever `|wz| >= Hz > 0`.
    (2) **Joint-Whitening Illumination Blow-Up vs Complementary Innovation Separation (`v0.2.0` Shift Failure):**
        Along a shared coordinate `ws` with training discrepancy `eps > 0` (`y0 = ws + eps, y1 = ws - eps`),
        differential test glare `|L_shift| >= K * eps` amplifies the antisymmetric cross-view mode squared
        energy by `>= K^2`, whereas action-controlled complementary innovation on `(I - P_{h0}) h1` strictly
        separates vertical control modes (`(b_z * u)^2 > 0`) from static lighting offsets (`(L_shift - L_shift)^2 = 0`).
    (3) **Isotropic Shrinkage Bias Elimination via Anisotropic Directional Precision:**
        On vertical axis `wz != 0` foreshortened in Camera 0 (`y0_z = 0, y1_z = wz`), isotropic scalar
        precision `tau0 > 0` induces strictly positive shrinkage bias `(IsotropicAxisScaledResidual)^2 > 0`,
        whereas anisotropic directional precision (`tau0_z = 0, tau1_x = 0`) achieves exact `0` clean 3D
        residual across all three subspaces `(ws, wx, wz)`.
    (4) **Complementary Single- & Dual-Camera Blackout Marginalization:**
        When Camera 0 blacks out (`g0 = 0` with arbitrary corruption `(xi0_s, xi0_x, xi0_z)`),
        (a) `AnisotropicAxisNumerator` is identically invariant to `(xi0_s, xi0_x, xi0_z)`,
        (b) active Camera 1 (`g1 > 0, tau1_z > 0`) strictly contracts vertical `wz` posterior error below
            open-loop dynamics drift `eps_z != 0`, and
        (c) on Camera 0's exclusive axis `wx` (`tau1_x = 0`), causal dynamics prior `tau_dyn > 0` preserves
            `wx` with strictly smaller squared error than zero-collapse whenever `eps_x^2 < wx^2`;
        and under simultaneous dual blackout (`g0 = 0, g1 = 0`), full 3D object permanence holds across
        all three orthogonal subspaces with exact residual `tau_dyn^2 * (eps_s^2 + eps_x^2 + eps_z^2)`. -/
def Theorem16_ComplementaryStereoObservabilityAndBelief : Prop :=
  ∀ (ws wx wz Hz eps K L_shift b_z u tau_dyn g0 g1 tau0_s tau0_x tau1_s tau1_z
     eps_s eps_x eps_z xi0_s xi0_x xi0_z xi1_s xi1_x xi1_z : Int),
    0 < Hz →
    Hz ≤ Int.natAbs wz →
    0 < eps →
    0 < K →
    K * eps ≤ Int.natAbs L_shift →
    b_z ≠ 0 →
    u ≠ 0 →
    0 < tau_dyn →
    0 < g0 →
    0 < g1 →
    0 < tau0_s →
    0 < tau0_x →
    0 < tau1_s →
    0 < tau1_z →
    eps_z ≠ 0 →
    eps_x * eps_x < wx * wx →
    -- (1) Camera-0 slaving depth floor
    Hz * Hz ≤ Camera0SlavedStereoSqError ws wx wz ∧
    -- (2) Cross-camera antisymmetric illumination amplification & innovation separation
    (K * K) * ((CrossViewAntisymMode (ws + eps) (ws - eps)) * (CrossViewAntisymMode (ws + eps) (ws - eps))) ≤
      (CrossViewAntisymMode (ws + L_shift) (ws - L_shift)) * (CrossViewAntisymMode (ws + L_shift) (ws - L_shift)) ∧
    UncontrolledStaticLightingInnovationSq L_shift < ControlledStereoInnovationSq b_z u ∧
    -- (3) Isotropic scalar-precision shrinkage bias vs exact zero clean 3D anisotropic stereo residual
    0 < (IsotropicAxisScaledResidual tau_dyn wz tau0_s 0 tau1_z wz wz) *
          (IsotropicAxisScaledResidual tau_dyn wz tau0_s 0 tau1_z wz wz) ∧
    AnisotropicStereo3DSqResidual tau_dyn ws wx wz g0 tau0_s tau0_x ws wx 0 g1 tau1_s tau1_z ws 0 wz ws wx wz = 0 ∧
    -- (4a) Exact zero corruption under Camera-0 blackout across all 3 subspaces (ws, wz, wx)
    AnisotropicAxisNumerator tau_dyn (ws + eps_s) 0 tau0_s (ws + xi0_s) g1 tau1_s ws =
      AnisotropicAxisNumerator tau_dyn (ws + eps_s) 0 tau0_s ws g1 tau1_s ws ∧
    AnisotropicAxisNumerator tau_dyn (wz + eps_z) 0 0 (0 + xi0_z) g1 tau1_z wz =
      AnisotropicAxisNumerator tau_dyn (wz + eps_z) 0 0 0 g1 tau1_z wz ∧
    AnisotropicAxisNumerator tau_dyn (wx + eps_x) 0 tau0_x (wx + xi0_x) g1 0 0 =
      AnisotropicAxisNumerator tau_dyn (wx + eps_x) 0 tau0_x wx g1 0 0 ∧
    -- (4b) Live vertical z contraction from active Camera 1 during Camera-0 overhead blackout
    (AnisotropicAxisScaledResidual tau_dyn (wz + eps_z) 0 0 (0 + xi0_z) g1 tau1_z wz wz) *
      (AnisotropicAxisScaledResidual tau_dyn (wz + eps_z) 0 0 (0 + xi0_z) g1 tau1_z wz wz) <
      ((AnisotropicAxisTotalPrecision tau_dyn 0 0 g1 tau1_z) * eps_z) *
      ((AnisotropicAxisTotalPrecision tau_dyn 0 0 g1 tau1_z) * eps_z) ∧
    -- (4c) Causal permanence on Camera 0's exclusive axis wx during Camera-0 blackout beats zero-collapse
    (AnisotropicAxisScaledResidual tau_dyn (wx + eps_x) 0 tau0_x (wx + xi0_x) g1 0 0 wx) *
      (AnisotropicAxisScaledResidual tau_dyn (wx + eps_x) 0 tau0_x (wx + xi0_x) g1 0 0 wx) <
      (tau_dyn * wx) * (tau_dyn * wx) ∧
    -- (4d) Simultaneous dual-camera blackout preserves 3D object permanence across all 3 subspaces
    AnisotropicStereo3DSqResidual
      tau_dyn (ws + eps_s) (wx + eps_x) (wz + eps_z)
      0 tau0_s tau0_x (ws + xi0_s) (wx + xi0_x) (0 + xi0_z)
      0 tau1_s tau1_z (ws + xi1_s) (0 + xi1_x) (wz + xi1_z)
      ws wx wz =
      (tau_dyn * eps_s) * (tau_dyn * eps_s) +
      (tau_dyn * eps_x) * (tau_dyn * eps_x) +
      (tau_dyn * eps_z) * (tau_dyn * eps_z)
