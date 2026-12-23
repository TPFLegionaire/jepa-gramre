import StereoBeliefStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 16
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem sq_pos_of_ne_zero {z : Int} (hz : z ≠ 0) : 0 < z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hneg : 0 < -z := by omega
    have hmul : 0 < (-z) * (-z) := Int.mul_pos hneg hneg
    have hsign : (-z) * (-z) = z * z := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    omega
  · exact False.elim (hz heq)
  · exact Int.mul_pos hgt hgt

private theorem sq_ge_of_le_natAbs {M z : Int} (hM : 0 ≤ M) (hle : M ≤ (Int.natAbs z : Int)) :
    M * M ≤ z * z := by
  rcases Int.lt_trichotomy z 0 with hlt | heq | hgt
  · have hle_neg : M ≤ -z := by omega
    have hsq : M * M ≤ (-z) * (-z) := by
      have hb : 0 ≤ -z := by omega
      have h1 : M * M ≤ M * (-z) := Int.mul_le_mul_of_nonneg_left hle_neg hM
      have h2 : M * (-z) ≤ (-z) * (-z) := Int.mul_le_mul_of_nonneg_right hle_neg hb
      omega
    rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hsq
    exact hsq
  · subst heq
    have hM0 : M = 0 := by omega
    subst hM0
    decide
  · have hle_pos : M ≤ z := by omega
    have hb : 0 ≤ z := by omega
    have h1 : M * M ≤ M * z := Int.mul_le_mul_of_nonneg_left hle_pos hM
    have h2 : M * z ≤ z * z := Int.mul_le_mul_of_nonneg_right hle_pos hb
    omega

private theorem sq_strict_mono_pos_int {a b : Int} (ha : 0 < a) (hab : a < b) : a * a < b * b := by
  have hb : 0 < b := by omega
  have h1 : a * a < a * b := Int.mul_lt_mul_of_pos_left hab ha
  have h2 : a * b < b * b := Int.mul_lt_mul_of_pos_right hab hb
  omega

private theorem mul_sq_comm (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) := by
  rw [Int.mul_assoc, ← Int.mul_assoc b a b, Int.mul_comm b a, Int.mul_assoc a b b, ← Int.mul_assoc]

private theorem aniso_clean_shared_zero (tau_dyn g0 tau0_s g1 tau1_s ws : Int) :
    AnisotropicAxisScaledResidual tau_dyn ws g0 tau0_s ws g1 tau1_s ws ws = 0 := by
  unfold AnisotropicAxisScaledResidual AnisotropicAxisNumerator AnisotropicAxisTotalPrecision
  rw [Int.add_mul, Int.add_mul]
  omega

private theorem aniso_clean_cam0_excl_zero (tau_dyn g0 tau0_x g1 y1_x wx : Int) :
    AnisotropicAxisScaledResidual tau_dyn wx g0 tau0_x wx g1 0 y1_x wx = 0 := by
  unfold AnisotropicAxisScaledResidual AnisotropicAxisNumerator AnisotropicAxisTotalPrecision
  simp only [Int.mul_zero, Int.zero_mul, Int.add_zero]
  rw [Int.add_mul]
  omega

private theorem aniso_clean_cam1_excl_zero (tau_dyn g0 y0_z g1 tau1_z wz : Int) :
    AnisotropicAxisScaledResidual tau_dyn wz g0 0 y0_z g1 tau1_z wz wz = 0 := by
  unfold AnisotropicAxisScaledResidual AnisotropicAxisNumerator AnisotropicAxisTotalPrecision
  simp only [Int.mul_zero, Int.zero_mul]
  have h1 : tau_dyn * wz + 0 + g1 * tau1_z * wz = tau_dyn * wz + g1 * tau1_z * wz := by omega
  have h2 : tau_dyn + 0 + g1 * tau1_z = tau_dyn + g1 * tau1_z := by omega
  rw [h1, h2, Int.add_mul]
  omega

private theorem aniso_occ0_live1_res (tau_dyn wz eps_z y0_z g1 tau1_z : Int) :
    AnisotropicAxisScaledResidual tau_dyn (wz + eps_z) 0 0 y0_z g1 tau1_z wz wz = tau_dyn * eps_z := by
  unfold AnisotropicAxisScaledResidual AnisotropicAxisNumerator AnisotropicAxisTotalPrecision
  simp only [Int.zero_mul]
  have h2 : tau_dyn + 0 + g1 * tau1_z = tau_dyn + g1 * tau1_z := by omega
  rw [h2, Int.mul_add, Int.add_mul]
  omega

private theorem aniso_dual_zero_obs_res (tau_dyn w eps g0 tau0_ax y0_ax g1 tau1_ax y1_ax : Int)
    (h0 : g0 * tau0_ax = 0) (h1 : g1 * tau1_ax = 0) :
    AnisotropicAxisScaledResidual tau_dyn (w + eps) g0 tau0_ax y0_ax g1 tau1_ax y1_ax w = tau_dyn * eps := by
  unfold AnisotropicAxisScaledResidual AnisotropicAxisNumerator AnisotropicAxisTotalPrecision
  rw [h0, h1]
  simp only [Int.zero_mul, Int.add_zero]
  rw [Int.mul_add]
  omega

theorem theorem16_complementary_stereo_belief_proof :
    Theorem16_ComplementaryStereoObservabilityAndBelief := by
  intro ws wx wz Hz eps K L_shift b_z u tau_dyn g0 g1 tau0_s tau0_x tau1_s tau1_z
  intro eps_s eps_x eps_z xi0_s xi0_x xi0_z xi1_s xi1_x xi1_z
  intro hHz_pos hHz_le heps_pos hK_pos hKeps_le hbz_ne hu_ne htd_pos hg0_pos hg1_pos
  intro ht0s_pos ht0x_pos ht1s_pos ht1z_pos hepsz_ne hepsx_lt
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · -- (1) Camera-0 slaving depth floor
    unfold Camera0SlavedStereoSqError
    dsimp only
    have hds : ws - ws = 0 := by omega
    have hdx : wx - wx = 0 := by omega
    have hdz : (0 : Int) - wz = -wz := by omega
    rw [hds, hdx, hdz]
    have hneg_sq : (-wz) * (-wz) = wz * wz := by
      rw [Int.neg_mul, Int.mul_neg, Int.neg_neg]
    have h0 : (0 : Int) * 0 = 0 := by decide
    rw [h0, hneg_sq]
    have hsum : 0 + 0 + wz * wz = wz * wz := by omega
    rw [hsum]
    have hHz_nn : 0 ≤ Hz := by omega
    exact sq_ge_of_le_natAbs hHz_nn hHz_le
  · -- (2a) Cross-camera antisymmetric illumination amplification
    unfold CrossViewAntisymMode
    have hd_tr : (ws + eps) - (ws - eps) = 2 * eps := by omega
    have hd_te : (ws + L_shift) - (ws - L_shift) = 2 * L_shift := by omega
    rw [hd_tr, hd_te]
    rw [mul_sq_comm 2 eps, mul_sq_comm 2 L_shift]
    have h4 : (2 : Int) * 2 = 4 := by decide
    rw [h4]
    have hKeps_nn : 0 ≤ K * eps := Int.le_of_lt (Int.mul_pos hK_pos heps_pos)
    have hL_sq : (K * eps) * (K * eps) ≤ L_shift * L_shift :=
      sq_ge_of_le_natAbs hKeps_nn hKeps_le
    rw [mul_sq_comm K eps] at hL_sq
    have h4_pos : (0 : Int) < 4 := by decide
    have h4_mul : 4 * ((K * K) * (eps * eps)) ≤ 4 * (L_shift * L_shift) :=
      Int.mul_le_mul_of_nonneg_left hL_sq (by omega)
    have hlhs : (K * K) * (4 * (eps * eps)) = 4 * ((K * K) * (eps * eps)) := by
      rw [← Int.mul_assoc, Int.mul_comm (K * K) 4, Int.mul_assoc]
    rw [hlhs]
    exact h4_mul
  · -- (2b) Action-controlled complementary innovation strictly exceeds static lighting offset innovation
    unfold UncontrolledStaticLightingInnovationSq ControlledStereoInnovationSq
    dsimp only
    have hdL : L_shift - L_shift = 0 := by omega
    rw [hdL]
    have h00 : (0 : Int) * 0 = 0 := by decide
    rw [h00]
    have hprod_ne : b_z * u ≠ 0 := by
      intro hzero
      rcases Int.mul_eq_zero.mp hzero with hb0 | hu0
      · exact hbz_ne hb0
      · exact hu_ne hu0
    exact sq_pos_of_ne_zero hprod_ne
  · -- (3a) Isotropic scalar-precision shrinkage bias on foreshortened vertical axis wz != 0
    unfold IsotropicAxisScaledResidual
    have hwz_ne : wz ≠ 0 := by
      intro hwz0
      subst hwz0
      have : (Int.natAbs 0 : Int) = 0 := by decide
      omega
    have hres_iso :
        (tau_dyn * wz + tau0_s * 0 + tau1_z * wz) - (tau_dyn + tau0_s + tau1_z) * wz =
          -(tau0_s * wz) := by
      simp only [Int.mul_zero, Int.add_zero]
      rw [Int.add_mul, Int.add_mul]
      omega
    rw [hres_iso]
    have hneg_ne : -(tau0_s * wz) ≠ 0 := by
      intro h0
      have hp0 : tau0_s * wz = 0 := by omega
      rcases Int.mul_eq_zero.mp hp0 with ht0 | hw0
      · omega
      · exact hwz_ne hw0
    exact sq_pos_of_ne_zero hneg_ne
  · -- (3b) Clean unoccluded 3D anisotropic stereo squared residual is identically 0
    unfold AnisotropicStereo3DSqResidual
    dsimp only
    rw [aniso_clean_shared_zero, aniso_clean_cam0_excl_zero, aniso_clean_cam1_excl_zero]
    decide
  · -- (4a.0) Zero corruption on shared axis ws under Camera-0 blackout
    unfold AnisotropicAxisNumerator
    simp only [Int.zero_mul]
  · -- (4a.i) Zero corruption on vertical axis wz under Camera-0 blackout
    unfold AnisotropicAxisNumerator
    simp only [Int.zero_mul]
  · -- (4a.ii) Zero corruption on Camera-0 exclusive axis wx under Camera-0 blackout
    unfold AnisotropicAxisNumerator
    simp only [Int.zero_mul]
  · -- (4b) Live vertical z contraction from active Camera 1 during Camera-0 overhead blackout
    rw [aniso_occ0_live1_res]
    unfold AnisotropicAxisTotalPrecision
    have htot : tau_dyn + 0 * 0 + g1 * tau1_z = tau_dyn + g1 * tau1_z := by omega
    rw [htot]
    rw [mul_sq_comm tau_dyn eps_z, mul_sq_comm (tau_dyn + g1 * tau1_z) eps_z]
    have hepsz_sq : 0 < eps_z * eps_z := sq_pos_of_ne_zero hepsz_ne
    have hg1t1 : 0 < g1 * tau1_z := Int.mul_pos hg1_pos ht1z_pos
    have htau_lt : tau_dyn < tau_dyn + g1 * tau1_z := by omega
    have htau_sq_lt : tau_dyn * tau_dyn < (tau_dyn + g1 * tau1_z) * (tau_dyn + g1 * tau1_z) :=
      sq_strict_mono_pos_int htd_pos htau_lt
    exact Int.mul_lt_mul_of_pos_right htau_sq_lt hepsz_sq
  · -- (4c) Causal permanence on Camera 0's exclusive axis wx during Camera-0 blackout
    have hwx_res :
        AnisotropicAxisScaledResidual tau_dyn (wx + eps_x) 0 tau0_x (wx + xi0_x) g1 0 0 wx =
          tau_dyn * eps_x :=
      aniso_dual_zero_obs_res tau_dyn wx eps_x 0 tau0_x (wx + xi0_x) g1 0 0
        (Int.zero_mul tau0_x) (Int.mul_zero g1)
    rw [hwx_res]
    rw [mul_sq_comm tau_dyn eps_x, mul_sq_comm tau_dyn wx]
    have htd_sq : 0 < tau_dyn * tau_dyn := Int.mul_pos htd_pos htd_pos
    exact Int.mul_lt_mul_of_pos_left hepsx_lt htd_sq
  · -- (4d) Simultaneous dual-camera blackout 3D object permanence across all 3 subspaces
    unfold AnisotropicStereo3DSqResidual
    dsimp only
    have hrs :
        AnisotropicAxisScaledResidual tau_dyn (ws + eps_s) 0 tau0_s (ws + xi0_s) 0 tau1_s (ws + xi1_s) ws =
          tau_dyn * eps_s :=
      aniso_dual_zero_obs_res tau_dyn ws eps_s 0 tau0_s (ws + xi0_s) 0 tau1_s (ws + xi1_s)
        (Int.zero_mul tau0_s) (Int.zero_mul tau1_s)
    have hrx :
        AnisotropicAxisScaledResidual tau_dyn (wx + eps_x) 0 tau0_x (wx + xi0_x) 0 0 (0 + xi1_x) wx =
          tau_dyn * eps_x :=
      aniso_dual_zero_obs_res tau_dyn wx eps_x 0 tau0_x (wx + xi0_x) 0 0 (0 + xi1_x)
        (Int.zero_mul tau0_x) (Int.zero_mul 0)
    have hrz :
        AnisotropicAxisScaledResidual tau_dyn (wz + eps_z) 0 0 (0 + xi0_z) 0 tau1_z (wz + xi1_z) wz =
          tau_dyn * eps_z :=
      aniso_dual_zero_obs_res tau_dyn wz eps_z 0 0 (0 + xi0_z) 0 tau1_z (wz + xi1_z)
        (Int.zero_mul 0) (Int.zero_mul tau1_z)
    rw [hrs, hrx, hrz]
