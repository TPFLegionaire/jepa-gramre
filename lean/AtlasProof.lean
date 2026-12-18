import AtlasStatement

/-
  Complete Machine-Checked Lean 4.36.0 Proof of Theorem 6 (`0 sorry`).
-/

theorem tangent_sum_telescopes (h : Nat → Int) : ∀ (k : Nat), TangentSum h k = h k - h 0
  | 0 => by
      unfold TangentSum
      omega
  | k + 1 => by
      unfold TangentSum
      have ih : TangentSum h k = h k - h 0 := tangent_sum_telescopes h k
      rw [ih]
      omega

theorem nonzero_int_sq_pos (d : Int) (hd : d ≠ 0) : 0 < d * d := by
  by_cases hpos : 0 < d
  · exact Int.mul_pos hpos hpos
  · have hneg : d < 0 := by omega
    have hpos_neg : 0 < -d := by omega
    have hmul : 0 < (-d) * (-d) := Int.mul_pos hpos_neg hpos_neg
    have heq : (-d) * (-d) = d * d := by
      rw [Int.neg_mul_neg]
    rw [← heq]
    exact hmul

theorem theorem6_closed_loop_atlas_proof : Theorem6_ClosedLoopZeroSumVsLocalChartAtlas := by
  intro h N m h_per h_sep
  have h_tele : TangentSum h N = h N - h 0 := tangent_sum_telescopes h N
  refine ⟨?_, ?_, ?_⟩
  · rw [h_tele, h_per]
    omega
  · apply nonzero_int_sq_pos
    omega
  · apply nonzero_int_sq_pos
    omega
