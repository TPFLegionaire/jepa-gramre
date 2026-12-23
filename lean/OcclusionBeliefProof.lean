import OcclusionBeliefStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 15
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

private theorem belief_res_single_occ (tau_dyn w eps_dyn xi1 tau2 : Int) :
    BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) tau2 w w = tau_dyn * eps_dyn := by
  unfold BeliefScaledResidual PrecisionBeliefNumerator TotalBeliefPrecision
  rw [Int.zero_mul, Int.add_zero, Int.add_zero]
  rw [Int.mul_add, Int.add_mul]
  omega

private theorem belief_res_dual_occ (tau_dyn w eps_dyn xi1 xi2 : Int) :
    BeliefScaledResidual tau_dyn (w + eps_dyn) 0 (w + xi1) 0 (w + xi2) w = tau_dyn * eps_dyn := by
  unfold BeliefScaledResidual PrecisionBeliefNumerator TotalBeliefPrecision
  simp only [Int.zero_mul, Int.add_zero]
  rw [Int.mul_add]
  omega

private theorem mul_sq_comm (a b : Int) : (a * b) * (a * b) = (a * a) * (b * b) := by
  rw [Int.mul_assoc, ← Int.mul_assoc b a b, Int.mul_comm b a, Int.mul_assoc a b b, ← Int.mul_assoc]

theorem theorem15_occlusion_world_belief_proof :
    Theorem15_OcclusionPersistentWorldBelief := by
  intro w xi1 xi2 eps_dyn M tau_dyn tau2 w_prev b_t b_prev
  intro hM_pos hM_le_abs htd_pos ht2_pos heps_ne heps_lt_xi1 hb_ne
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · unfold UnweightedTwoCamSqResidual
    dsimp only
    have hr : (w + xi1 + w) - 2 * w = xi1 := by omega
    rw [hr]
    have hM_nonneg : 0 ≤ M := by omega
    exact sq_ge_of_le_natAbs hM_nonneg hM_le_abs
  · unfold PrecisionBeliefNumerator
    simp only [Int.zero_mul]
  · unfold TotalBeliefPrecision
    omega
  · unfold TotalBeliefPrecision
    omega
  · rw [belief_res_single_occ]
    unfold TotalBeliefPrecision
    have hsum_eq : tau_dyn + 0 + tau2 = tau_dyn + tau2 := by omega
    rw [hsum_eq]
    rw [mul_sq_comm tau_dyn eps_dyn, mul_sq_comm (tau_dyn + tau2) eps_dyn]
    have heps_sq_pos : 0 < eps_dyn * eps_dyn := sq_pos_of_ne_zero heps_ne
    have htau_lt : tau_dyn < tau_dyn + tau2 := by omega
    have htau_sq_lt : tau_dyn * tau_dyn < (tau_dyn + tau2) * (tau_dyn + tau2) :=
      sq_strict_mono_pos_int htd_pos htau_lt
    exact Int.mul_lt_mul_of_pos_right htau_sq_lt heps_sq_pos
  · exact belief_res_dual_occ tau_dyn w eps_dyn xi1 xi2
  · rw [belief_res_dual_occ]
    rw [mul_sq_comm tau_dyn eps_dyn, mul_sq_comm tau_dyn xi1]
    have htd_sq_pos : 0 < tau_dyn * tau_dyn := Int.mul_pos htd_pos htd_pos
    exact Int.mul_lt_mul_of_pos_left heps_lt_xi1 htd_sq_pos
  · unfold WorldProjectedVelocitySqError
    dsimp only
    have hz : (w - w_prev) - (w - w_prev) = 0 := by omega
    rw [hz]
    decide
  · unfold WorldProjectedVelocitySqError AmbientVelocitySqError
    dsimp only
    have hz : (w - w_prev) - (w - w_prev) = 0 := by omega
    rw [hz]
    have hdb_ne : b_t - b_prev ≠ 0 := by omega
    have hdb_sq : 0 < (b_t - b_prev) * (b_t - b_prev) := sq_pos_of_ne_zero hdb_ne
    have h0 : (0 : Int) * 0 = 0 := by decide
    omega
