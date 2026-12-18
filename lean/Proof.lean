import ProblemStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proofs of Theorems 1, 2, and 3 (`0 sorry`, standard axioms only).
-/

theorem bernoulli_lower_bound (q : Nat) : ∀ (n : Nat), 1 + n * q ≤ (q + 1) ^ n
  | 0 => by
      simp
  | n + 1 => by
      have ih : 1 + n * q ≤ (q + 1) ^ n := bernoulli_lower_bound q n
      have h_mul : (1 + n * q) * (q + 1) ≤ ((q + 1) ^ n) * (q + 1) :=
        Nat.mul_le_mul_right (q + 1) ih
      have h_pow : ((q + 1) ^ n) * (q + 1) = (q + 1) ^ (n + 1) := rfl
      have h_lhs : 1 + (n + 1) * q ≤ (1 + n * q) * (q + 1) := by
        calc
          1 + (n + 1) * q = 1 + (n * q + q) := by rw [Nat.succ_mul]
          _ = (1 + q) + n * q := by omega
          _ ≤ (1 + q) + n * q + (n * q) * q := Nat.le_add_right _ _
          _ = 1 * (q + 1) + (n * q) * (q + 1) := by
                rw [Nat.one_mul, Nat.mul_add, Nat.mul_one]
                omega
          _ = (1 + n * q) * (q + 1) := by rw [Nat.add_mul]
      rw [← h_pow]
      exact Nat.le_trans h_lhs h_mul

theorem theorem1_isotropic_blowup_proof : Theorem1_IsotropicBlowUp := by
  intro H p q v0 vH e_num e_den _hq _hqp hv0 _henum h_var h_iso
  unfold IsotropicWhitening at h_iso
  refine ⟨?_, bernoulli_lower_bound q (2 * H)⟩
  have h1 : ((e_num * e_num) * (p ^ (2 * H))) * v0 = (e_num * e_num) * (v0 * (p ^ (2 * H))) := by
    rw [Nat.mul_assoc, Nat.mul_comm (p ^ (2 * H)) v0, ← Nat.mul_assoc]
  have h2 : (e_num * e_num) * (v0 * (p ^ (2 * H))) ≤ (e_num * e_num) * (vH * (q ^ (2 * H))) :=
    Nat.mul_le_mul_left (e_num * e_num) h_var
  have h3 : (e_num * e_num) * (vH * (q ^ (2 * H))) = ((e_den * e_den) * (q ^ (2 * H))) * v0 := by
    calc
      (e_num * e_num) * (vH * (q ^ (2 * H))) = (e_num * e_num * vH) * (q ^ (2 * H)) := by
        rw [← Nat.mul_assoc]
      _ = (e_den * e_den * v0) * (q ^ (2 * H)) := by rw [h_iso]
      _ = (e_den * e_den) * (v0 * (q ^ (2 * H))) := by rw [Nat.mul_assoc]
      _ = (e_den * e_den) * ((q ^ (2 * H)) * v0) := by rw [Nat.mul_comm v0 (q ^ (2 * H))]
      _ = ((e_den * e_den) * (q ^ (2 * H))) * v0 := by rw [← Nat.mul_assoc]
  have h_all : ((e_num * e_num) * (p ^ (2 * H))) * v0 ≤ ((e_den * e_den) * (q ^ (2 * H))) * v0 := by
    rw [h1, ← h3]
    exact h2
  exact Nat.le_of_mul_le_mul_right h_all hv0

theorem theorem2_raw_gramian_starvation_proof : Theorem2_RawGramianStarvation := by
  intro v_fast v_slow M _hvs h_raw
  unfold RawGramianSpectrum at h_raw
  calc
    (M + 1) * v_slow = M * v_slow + 1 * v_slow := by rw [Nat.add_mul]
    _ = M * v_slow + v_slow := by rw [Nat.one_mul]
    _ ≤ v_fast + v_slow := Nat.add_le_add_right h_raw v_slow

theorem theorem3_balanced_gramreg_proof : Theorem3_BalancedGramRegReconciliation := by
  intro v_floor delta_fast K w_fast w_slow _hvf h_bal
  unfold BalancedGramRegSpectrum at h_bal
  rcases h_bal with ⟨hw_slow, hw_fast, h_dpos, h_dbound⟩
  refine ⟨?_, ?_⟩
  · omega
  · calc
      w_fast + w_slow = (v_floor + delta_fast) + v_floor := by rw [hw_fast, hw_slow]
      _ ≤ (v_floor + K * v_floor) + v_floor := by
            exact Nat.add_le_add_right (Nat.add_le_add_left h_dbound v_floor) v_floor
      _ = K * v_floor + 2 * v_floor := by omega
      _ = (K + 2) * v_floor := by rw [Nat.add_mul]
      _ = (K + 2) * w_slow := by rw [hw_slow]

theorem balanced_gramreg_master_verified : BalancedGramRegMasterTheorem :=
  ⟨theorem1_isotropic_blowup_proof,
   theorem2_raw_gramian_starvation_proof,
   theorem3_balanced_gramreg_proof⟩
