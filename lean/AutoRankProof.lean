import AutoRankStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 11
  (`0 sorry`, `0` custom axioms, `0` `native_decide`).
-/

private theorem drift_identity (x y : Int) :
    ((-y) - x) * ((-y) - x) + (x - y) * (x - y) = 2 * (x * x + y * y) := by
  have h1 : ((-y) - x) * ((-y) - x) = y * y + 2 * (x * y) + x * x := by
    have ha : (-y) - x = -(y + x) := by omega
    rw [ha, Int.neg_mul_neg, Int.add_mul, Int.mul_add, Int.mul_add]
    have hcomm : y * x = x * y := Int.mul_comm y x
    rw [hcomm]
    omega
  have h2 : (x - y) * (x - y) = x * x - 2 * (x * y) + y * y := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have hcomm : y * x = x * y := Int.mul_comm y x
    rw [hcomm]
    omega
  rw [h1, h2]
  omega

theorem theorem11_autorank_and_ambient_frame_proof : Theorem11_AutoRankAndAmbientFrameInvariance := by
  intro b_ctrl e_tv sigma_ctrl_sq sigma_tv_sq tau_mp dx dy x y hb hlt hctrl_mp htv_mp hx
  have hdrift : StaleCachedSubspaceDriftSq x y = 2 * (x * x + y * y) := by
    unfold StaleCachedSubspaceDriftSq
    exact drift_identity x y
  refine ⟨?_, ?_, ?_, ?_, hdrift, ?_⟩
  · unfold UnstudentizedGramianEnergy
    have he_pos : 0 < e_tv := Int.lt_trans hb hlt
    have h1 : b_ctrl * b_ctrl < b_ctrl * e_tv := Int.mul_lt_mul_of_pos_left hlt hb
    have h2 : b_ctrl * e_tv < e_tv * e_tv := Int.mul_lt_mul_of_pos_right hlt he_pos
    exact Int.lt_trans h1 h2
  · unfold ExceedsMarchenkoPasturEdge
    exact hctrl_mp
  · unfold ExceedsMarchenkoPasturEdge
    intro hcontra
    omega
  · unfold AmbientReprojectedDistSq CanonicalSubspaceDistSq
    rw [Int.neg_mul_neg]
    exact Int.add_comm (dy * dy) (dx * dx)
  · rw [hdrift]
    have hx2 : 0 < x * x := Int.mul_pos hx hx
    have hy2 : 0 ≤ y * y := by
      by_cases hy : 0 ≤ y
      · exact Int.mul_nonneg hy hy
      · have hny : 0 ≤ -y := by omega
        have hneg : (-y) * (-y) = y * y := Int.neg_mul_neg y y
        rw [← hneg]
        exact Int.mul_nonneg hny hny
    omega
