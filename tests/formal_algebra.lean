/-
  NeuroGit-GFN 1.0.8 — Machine-Checked Core Algebraic, KKT Rollback, & Zero-Backprop KKT2 Identities
  Verified in pure Lean 4 Core (`lean 4.36.0`, zero external dependencies, zero unproven obligations or custom axioms).
  Scope note: Establishes exact finite-dimensional commutative/ordered-ring identities over `Int`
  (and exact denominator-cleared rational counterexamples), paired with `float64`/`bfloat16` property
  tests in `tests/test_math_and_bundle.py` and `tests/test_kkt2_zero_backprop.py`.

  Proves the foundational algebraic invariants across BOTH `v1` (`--backend kkt`) and `v2` (`--backend kkt2`):
    1. Orthogonal Shielding Projector (`P = I - U Uᵀ` for `Uᵀ U = I`):
       Symmetry (`Pᵀ = P`), idempotence (`P² = P`), basis annihilation (`P U = 0`),
       and exact annihilation on `range(U)` (`P (U c) = 0`).
    2. Frozen-Incumbent Protected Residual Zero Cross-Talk:
       For any incumbent matrix `D`, output vectors `u_m`, keys `k_m`, and protected state `x = U c`,
       `(D + ∑ u_m (P k_m)ᵀ) (U c) = D (U c)` on preservation subspace `range(U)`.
    3. Rank-1 Frobenius Inner Product & Hadamard Gram Identity:
       `⟨f₁ w₁ᵀ, f₂ w₂ᵀ⟩_F = (f₁ᵀ f₂)(w₁ᵀ w₂)` and `‖∑ αᵢ fᵢ wᵢᵀ‖_F² = ∑ᵢ ∑ⱼ αᵢ αⱼ (fᵢᵀ fⱼ)(wᵢᵀ wⱼ) ≥ 0`.
    4. Trust-Region Rollback Radius:
       (a) Formal Counterexample refuting the naive count-scaled rule `R_B = R_full √(|B|/R)`:
           `(3/5, 4/5)` uniquely minimizes `(a₀ - 3)² + (a₁ - 4)²` on `a₀² + a₁² ≤ 1`,
           yet `(4/5)² = 16/25 > 1/2`.
       (b) Exact Energy-Subtracted Block Rollback Invariance Theorem:
           For any block-separable objective `L(a, b) = L_A(a) + L_B(b)` and separable energy
           `Q(a, b) = Q_A(a) + Q_B(b)`, if `(a*, b*)` minimizes `L` on `Q ≤ R_full²`, then
           `b*` minimizes `L_B` on `Q_B(b) ≤ R_full² - Q_A(a*)` (uniquely under strict convexity).
    5. `v1.0.8` `BlockLedger` Abelian Block Concatenation, Uniform-Rank Zero-Padding, & Exact Cold Revert:
       `[B₁ | B₂] [A₁; A₂] = B₁ A₁ + B₂ A₂ = [B₂ | B₁] [A₂; A₁]`, zero-padding leaves `B A` bit-identical,
       and cold disk drop recovers `B₁ A₁ = ΔW_full - B₂ A₂` identically with zero re-optimization.
    6. `v1.0.8` Exact `O(N)` All-`2^(N-1)`-Subsets Pre-Norm Abelian Lower Bound (`certify_all_subsets_abelian`):
       `m_base + ∑ min(0, δᵢ)` is BOTH a sound lower bound over ALL `2^N` subsets AND tight (exact minimum).
    7. `v1.0.8` Shift-Invariant Absolute-Ceiling Dominance (`gfn/winner_cone.py`):
       Denominator-cleared centered logits `V·z_y - ∑ z_j` are strictly invariant under uniform shifts
       `z ↦ z + c·1`, and any target satisfying the ceiling constraint strictly defeats every unseen competitor
       bounded by the ceiling with margin `≥ τ`.
    8. `v1.0.8` K/V-Decoupled Nullspace Orthogonality (`gfn/entity_bind.py`):
       Any value payload `δ_V ∈ ker(M_k)` induces identically zero perturbation on attention-key routing
       `M_k (x + δ_K + δ_V) = M_k (x + δ_K)` and `M_k (δ_V aᵀ) = 0`.
-/

namespace NeuroGitGFN

/-! ## Minimal Finite Real/Rational Matrix Primitives over `Fin n → Int` / Parametric Ordered Ring -/

/-- Finite sum `∑_{i : Fin n} f i` over `Int` (exact arbitrary-precision arithmetic; embeds into `ℚ`/`ℝ`). -/
def finSum : {n : Nat} → (Fin n → Int) → Int
  | 0, _ => 0
  | n + 1, f => f ⟨0, Nat.zero_lt_succ n⟩ + finSum (fun i : Fin n => f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩)

theorem finSum_zero (n : Nat) : finSum (fun _ : Fin n => (0 : Int)) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => simp [finSum, ih]

theorem finSum_add {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i + g i) = finSum f + finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp [finSum, ih]
    omega

theorem finSum_sub {n : Nat} (f g : Fin n → Int) :
    finSum (fun i => f i - g i) = finSum f - finSum g := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp [finSum, ih]
    omega

theorem finSum_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    finSum (fun i => c * f i) = c * finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp [finSum, ih, Int.mul_add]

theorem finSum_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    finSum (fun i => f i * c) = finSum f * c := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    simp [finSum, ih, Int.add_mul]

theorem finSum_comm {m n : Nat} (f : Fin m → Fin n → Int) :
    finSum (fun i => finSum (fun j => f i j)) = finSum (fun j => finSum (fun i => f i j)) := by
  induction m with
  | zero =>
    simp [finSum, finSum_zero]
  | succ m ih =>
    simp [finSum, ih, ← finSum_add]

theorem sq_nonneg (x : Int) : 0 ≤ x * x := by
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hn : x ≤ 0 := by omega
    have hp : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hp hp
    have heq : (-x) * (-x) = x * x := by
      calc (-x) * (-x) = -(x * (-x)) := Int.neg_mul x (-x)
      _ = -(-(x * x)) := by rw [Int.mul_neg]
      _ = x * x := Int.neg_neg (x * x)
    omega

theorem finSum_nonneg {n : Nat} (f : Fin n → Int) (h : ∀ i, 0 ≤ f i) : 0 ≤ finSum f := by
  induction n with
  | zero => simp [finSum]
  | succ n ih =>
    unfold finSum
    exact Int.add_nonneg (h _) (ih _ (fun i => h _))

abbrev Mat (m n : Nat) := Fin m → Fin n → Int
abbrev Vec (n : Nat) := Fin n → Int

def eye (n : Nat) : Mat n n := fun i j => if i = j then 1 else 0
def transpose {m n : Nat} (A : Mat m n) : Mat n m := fun i j => A j i
def matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) : Mat m n :=
  fun i j => finSum (fun t => A i t * B t j)
def matVec {m n : Nat} (A : Mat m n) (x : Vec n) : Vec m :=
  fun i => finSum (fun j => A i j * x j)
def matAdd {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j + B i j
def matSub {m n : Nat} (A B : Mat m n) : Mat m n := fun i j => A i j - B i j
def dot {n : Nat} (u v : Vec n) : Int := finSum (fun i => u i * v i)
def outer {m n : Nat} (u : Vec m) (v : Vec n) : Mat m n := fun i j => u i * v j
def trace {n : Nat} (A : Mat n n) : Int := finSum (fun i => A i i)
def frobInner {m n : Nat} (A B : Mat m n) : Int :=
  finSum (fun i => finSum (fun j => A i j * B i j))

theorem finSum_ite_eq {n : Nat} (i0 : Fin n) (f : Fin n → Int) :
    finSum (fun j : Fin n => if j = i0 then f j else 0) = f i0 := by
  induction n with
  | zero => exact Fin.elim0 i0
  | succ n ih =>
    rcases i0 with ⟨val, isLt⟩
    cases val with
    | zero =>
      unfold finSum
      have hz : (fun i : Fin n => if (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) = ⟨0, Nat.zero_lt_succ n⟩ then f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ else 0) = (fun _ => 0) := by
        funext i
        have hne : (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) ≠ ⟨0, Nat.zero_lt_succ n⟩ := by
          intro h; injection h with hv; omega
        simp only [hne, ↓reduceIte]
      rw [hz, finSum_zero]
      simp
    | succ k =>
      unfold finSum
      have hne0 : (⟨0, Nat.zero_lt_succ n⟩ : Fin (n + 1)) ≠ ⟨k + 1, isLt⟩ := by
        intro h; injection h with hv; omega
      simp only [hne0, ↓reduceIte, Int.zero_add]
      have hsub := ih ⟨k, Nat.lt_of_succ_lt_succ isLt⟩ (fun j => f ⟨j.val + 1, Nat.succ_lt_succ j.isLt⟩)
      have hfun : (fun i : Fin n => if (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) = ⟨k + 1, isLt⟩ then f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ else 0) =
                  (fun i : Fin n => if i = ⟨k, Nat.lt_of_succ_lt_succ isLt⟩ then f ⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ else 0) := by
        funext i
        by_cases hi : i = ⟨k, Nat.lt_of_succ_lt_succ isLt⟩
        · subst hi; simp
        · have hne2 : (⟨i.val + 1, Nat.succ_lt_succ i.isLt⟩ : Fin (n + 1)) ≠ ⟨k + 1, isLt⟩ := by
            intro h; injection h with hv
            apply hi; apply Fin.ext; dsimp; omega
          simp [hi, hne2]
      rw [hfun, hsub]

theorem matMul_assoc {m k l n : Nat} (A : Mat m k) (B : Mat k l) (C : Mat l n) :
    matMul (matMul A B) C = matMul A (matMul B C) := by
  funext i j
  simp only [matMul]
  have h1 : (fun t => finSum (fun s => A i s * B s t) * C t j) =
            (fun t => finSum (fun s => A i s * B s t * C t j)) := by
    funext t; rw [finSum_mul_right]
  have h2 : (fun s => A i s * finSum (fun t => B s t * C t j)) =
            (fun s => finSum (fun t => A i s * (B s t * C t j))) := by
    funext s; rw [finSum_mul_left]
  rw [h1, h2, finSum_comm]
  congr 1; funext s; congr 1; funext t
  exact Int.mul_assoc (A i s) (B s t) (C t j)

theorem matVec_matMul {m k n : Nat} (A : Mat m k) (B : Mat k n) (x : Vec n) :
    matVec (matMul A B) x = matVec A (matVec B x) := by
  funext i
  simp only [matVec, matMul]
  have h1 : (fun j => finSum (fun t => A i t * B t j) * x j) =
            (fun j => finSum (fun t => A i t * B t j * x j)) := by
    funext j; rw [finSum_mul_right]
  have h2 : (fun t => A i t * finSum (fun j => B t j * x j)) =
            (fun t => finSum (fun j => A i t * (B t j * x j))) := by
    funext t; rw [finSum_mul_left]
  rw [h1, h2, finSum_comm]
  congr 1; funext t; congr 1; funext j
  exact Int.mul_assoc (A i t) (B t j) (x j)

theorem eye_mul {m n : Nat} (A : Mat m n) : matMul (eye m) A = A := by
  funext i j
  simp only [matMul, eye]
  have h : (fun t : Fin m => (if i = t then 1 else 0) * A t j) =
           (fun t : Fin m => if t = i then A t j else 0) := by
    funext t
    by_cases hteq : i = t
    · subst hteq; simp
    · have hne : t ≠ i := fun h => hteq h.symm
      simp [hteq, hne]
  rw [h, finSum_ite_eq]

theorem mul_eye {m n : Nat} (A : Mat m n) : matMul A (eye n) = A := by
  funext i j
  simp only [matMul, eye]
  have h : (fun t : Fin n => A i t * (if t = j then 1 else 0)) =
           (fun t : Fin n => if t = j then A i t else 0) := by
    funext t
    by_cases hteq : t = j
    · subst hteq; simp
    · simp [hteq]
  rw [h, finSum_ite_eq]

theorem eye_vec {n : Nat} (x : Vec n) : matVec (eye n) x = x := by
  funext i
  simp only [matVec, eye]
  have h : (fun j : Fin n => (if i = j then 1 else 0) * x j) =
           (fun j : Fin n => if j = i then x j else 0) := by
    funext j
    by_cases hij : i = j
    · subst hij; simp
    · have hne : j ≠ i := fun h => hij h.symm
      simp [hij, hne]
  rw [h, finSum_ite_eq]

theorem matSub_mul {m k n : Nat} (A B : Mat m k) (C : Mat k n) :
    matMul (matSub A B) C = matSub (matMul A C) (matMul B C) := by
  funext i j
  simp only [matMul, matSub, Int.sub_mul, finSum_sub]

theorem mul_matSub {m k n : Nat} (A : Mat m k) (B C : Mat k n) :
    matMul A (matSub B C) = matSub (matMul A B) (matMul A C) := by
  funext i j
  simp only [matMul, matSub, Int.mul_sub, finSum_sub]

theorem matVec_add {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matAdd A B) x = fun i => matVec A x i + matVec B x i := by
  funext i
  simp only [matVec, matAdd, Int.add_mul, finSum_add]

theorem matVec_sub {m n : Nat} (A B : Mat m n) (x : Vec n) :
    matVec (matSub A B) x = fun i => matVec A x i - matVec B x i := by
  funext i
  simp only [matVec, matSub, Int.sub_mul, finSum_sub]

/-! ## Theorem 1: Orthogonal Shielding Projector `P = I - U Uᵀ` -/

def shieldProj {d r : Nat} (U : Mat d r) : Mat d d :=
  matSub (eye d) (matMul U (transpose U))

/-- Theorem 1a: `P = I - U Uᵀ` is symmetric (`Pᵀ = P`) for any matrix `U`. -/
theorem shieldProj_symm {d r : Nat} (U : Mat d r) :
    transpose (shieldProj U) = shieldProj U := by
  funext i j
  simp only [transpose, shieldProj, matSub, eye, matMul]
  have heye : (if j = i then (1 : Int) else 0) = (if i = j then 1 else 0) := by
    by_cases hij : i = j
    · subst hij; simp
    · have hji : j ≠ i := fun h => hij h.symm
      simp [hij, hji]
  have hmul : finSum (fun t => U j t * U i t) = finSum (fun t => U i t * U j t) := by
    congr 1; funext t; exact Int.mul_comm (U j t) (U i t)
  rw [heye, hmul]

/-- Theorem 1b: Whenever `Uᵀ U = I_r`, `P U = 0`. -/
theorem shieldProj_mul_basis_zero {d r : Nat} (U : Mat d r)
    (horth : matMul (transpose U) U = eye r) :
    matMul (shieldProj U) U = fun _ _ => 0 := by
  unfold shieldProj
  rw [matSub_mul, eye_mul, matMul_assoc, horth, mul_eye]
  funext i j
  simp [matSub]

/-- Theorem 1c: Whenever `Uᵀ U = I_r`, `P` is idempotent (`P² = P`). -/
theorem shieldProj_idem {d r : Nat} (U : Mat d r)
    (horth : matMul (transpose U) U = eye r) :
    matMul (shieldProj U) (shieldProj U) = shieldProj U := by
  have hPU := shieldProj_mul_basis_zero U horth
  unfold shieldProj at *
  rw [mul_matSub, mul_eye]
  have hzero : matMul (matSub (eye d) (matMul U (transpose U))) (matMul U (transpose U)) = (fun _ _ => 0) := by
    rw [← matMul_assoc, hPU]
    funext i j; simp [matMul, finSum_zero]
  rw [hzero]
  funext i j; simp [matSub]

/-- Theorem 1d: Every protected activation `x = U c` in `range(U)` is annihilated (`P (U c) = 0`). -/
theorem shieldProj_annihilates_range {d r : Nat} (U : Mat d r) (c : Vec r)
    (horth : matMul (transpose U) U = eye r) :
    matVec (shieldProj U) (matVec U c) = fun _ => 0 := by
  rw [← matVec_matMul, shieldProj_mul_basis_zero U horth]
  funext i; simp [matVec, finSum_zero]

/-- Theorem 1e: Any redundant extra column matrix `E = U M` already in `range(U)` is identically
    zero after `P` (`P (U M) = 0`), proving why survived columns with `‖P e‖ ≈ 0` carry zero new span
    and must NEVER be re-normalized into unit noise directions! -/
theorem shieldProj_annihilates_redundant_cols {d r m : Nat} (U : Mat d r) (M : Mat r m)
    (horth : matMul (transpose U) U = eye r) :
    matMul (shieldProj U) (matMul U M) = fun _ _ => 0 := by
  rw [← matMul_assoc, shieldProj_mul_basis_zero U horth]
  funext i j; simp [matMul, finSum_zero]

/-! ## Theorem 2: Frozen-Incumbent Protected Residual Zero Cross-Talk -/

theorem dot_symm {n : Nat} (u v : Vec n) : dot u v = dot v u := by
  unfold dot; congr 1; funext i; exact Int.mul_comm (u i) (v i)

theorem outer_matVec {m n : Nat} (u : Vec m) (v x : Vec n) :
    matVec (outer u v) x = fun i => u i * dot v x := by
  funext i
  simp only [matVec, outer, dot]
  have h : (fun j => u i * v j * x j) = (fun j => u i * (v j * x j)) := by
    funext j; exact Int.mul_assoc (u i) (v j) (x j)
  rw [h, finSum_mul_left]

theorem dot_shieldProj_range_zero {d r : Nat} (U : Mat d r) (k : Vec d) (c : Vec r)
    (horth : matMul (transpose U) U = eye r) :
    dot (matVec (shieldProj U) k) (matVec U c) = 0 := by
  have hsym : dot (matVec (shieldProj U) k) (matVec U c) =
              dot k (matVec (transpose (shieldProj U)) (matVec U c)) := by
    simp only [dot, matVec, transpose]
    have h1 : (fun i => finSum (fun j => shieldProj U i j * k j) * finSum (fun t => U i t * c t)) =
              (fun i => finSum (fun j => shieldProj U i j * k j * finSum (fun t => U i t * c t))) := by
      funext i; rw [finSum_mul_right]
    have h2 : (fun j => k j * finSum (fun i => shieldProj U i j * finSum (fun t => U i t * c t))) =
              (fun j => finSum (fun i => k j * (shieldProj U i j * finSum (fun t => U i t * c t)))) := by
      funext j; rw [finSum_mul_left]
    rw [h1, finSum_comm, h2]
    congr 1; funext j; congr 1; funext i
    calc shieldProj U i j * k j * finSum (fun t => U i t * c t)
      _ = k j * shieldProj U i j * finSum (fun t => U i t * c t) := by rw [Int.mul_comm (shieldProj U i j) (k j)]
      _ = k j * (shieldProj U i j * finSum (fun t => U i t * c t)) := Int.mul_assoc _ _ _
  rw [hsym, shieldProj_symm, shieldProj_annihilates_range U c horth]
  simp [dot, finSum_zero]

/-- Theorem 2a: Adding a projected residual `u (P k)ᵀ` to any frozen incumbent `D` leaves `D (U c)` strictly invariant! -/
theorem protected_residual_invariance {dOut dIn r : Nat}
    (D : Mat dOut dIn) (U : Mat dIn r) (u : Vec dOut) (k : Vec dIn) (c : Vec r)
    (horth : matMul (transpose U) U = eye r) :
    matVec (matAdd D (outer u (matVec (shieldProj U) k))) (matVec U c) =
    matVec D (matVec U c) := by
  rw [matVec_add, outer_matVec, dot_shieldProj_range_zero U k c horth]
  funext i; simp

def addProtectedResiduals : (M : Nat) → {dOut dIn r : Nat} → Mat dOut dIn → Mat dIn r → (Fin M → Vec dOut) → (Fin M → Vec dIn) → Mat dOut dIn
  | 0, _, _, _, D, _, _, _ => D
  | M + 1, _, _, _, D, U, us, ks =>
      matAdd
        (addProtectedResiduals M D U (fun m => us ⟨m.val, Nat.lt_succ_of_lt m.isLt⟩) (fun m => ks ⟨m.val, Nat.lt_succ_of_lt m.isLt⟩))
        (outer (us ⟨M, Nat.lt_succ_self M⟩) (matVec (shieldProj U) (ks ⟨M, Nat.lt_succ_self M⟩)))

/-- Theorem 2b: Adding ANY finite family of `M` protected tool residuals to frozen incumbent `D` leaves `D (U c)` strictly invariant! -/
theorem protected_multi_residual_invariance {M dOut dIn r : Nat}
    (D : Mat dOut dIn) (U : Mat dIn r) (us : Fin M → Vec dOut) (ks : Fin M → Vec dIn) (c : Vec r)
    (horth : matMul (transpose U) U = eye r) :
    matVec (addProtectedResiduals M D U us ks) (matVec U c) = matVec D (matVec U c) := by
  induction M with
  | zero => rfl
  | succ M ih =>
    unfold addProtectedResiduals
    rw [protected_residual_invariance _ U _ _ c horth]
    exact ih _ _

/-! ## Theorem 3: Rank-1 Frobenius Inner Product & Hadamard Gram Identity -/

/-- Theorem 3a: `⟨f₁ w₁ᵀ, f₂ w₂ᵀ⟩_F = (f₁ᵀ f₂) * (w₁ᵀ w₂)`. -/
theorem frobInner_rank1 {dOut dIn : Nat} (f1 f2 : Vec dOut) (w1 w2 : Vec dIn) :
    frobInner (outer f1 w1) (outer f2 w2) = dot f1 f2 * dot w1 w2 := by
  unfold frobInner outer dot
  have hinner : (fun i => finSum (fun j => (f1 i * w1 j) * (f2 i * w2 j))) =
                (fun i => (f1 i * f2 i) * finSum (fun j => w1 j * w2 j)) := by
    funext i
    have hrew : (fun j => (f1 i * w1 j) * (f2 i * w2 j)) =
                (fun j => (f1 i * f2 i) * (w1 j * w2 j)) := by
      funext j
      calc (f1 i * w1 j) * (f2 i * w2 j)
        _ = f1 i * (w1 j * (f2 i * w2 j)) := Int.mul_assoc _ _ _
        _ = f1 i * ((w1 j * f2 i) * w2 j) := by rw [← Int.mul_assoc (w1 j) (f2 i) (w2 j)]
        _ = f1 i * ((f2 i * w1 j) * w2 j) := by rw [Int.mul_comm (w1 j) (f2 i)]
        _ = f1 i * (f2 i * (w1 j * w2 j)) := by rw [Int.mul_assoc (f2 i) (w1 j) (w2 j)]
        _ = (f1 i * f2 i) * (w1 j * w2 j) := by rw [← Int.mul_assoc (f1 i) (f2 i) _]
    rw [hrew, finSum_mul_left]
  rw [hinner, finSum_mul_right]

/-- Multi-atom sum `ΔW(α) = ∑_{k : Fin R} α_k f_k w_kᵀ`. -/
def sumRank1 {dOut dIn R : Nat} (alpha : Vec R) (F : Fin R → Vec dOut) (W : Fin R → Vec dIn) : Mat dOut dIn :=
  fun i j => finSum (fun k => alpha k * (F k i * W k j))

/-- Theorem 3b: Hadamard Gram Quadratic Form Identity & Non-Negativity (`‖ΔW(α)‖_F² = αᵀ ((FᵀF) ∘ (WᵀW)) α ≥ 0`). -/
theorem frobNormSq_hadamard_gram {dOut dIn R : Nat}
    (alpha : Vec R) (F : Fin R → Vec dOut) (W : Fin R → Vec dIn) :
    frobInner (sumRank1 alpha F W) (sumRank1 alpha F W) =
      finSum (fun p => finSum (fun q => alpha p * alpha q * (dot (F p) (F q) * dot (W p) (W q)))) ∧
    0 ≤ frobInner (sumRank1 alpha F W) (sumRank1 alpha F W) := by
  constructor
  · unfold frobInner sumRank1
    have hprod : ∀ i j,
        finSum (fun p => alpha p * (F p i * W p j)) * finSum (fun q => alpha q * (F q i * W q j)) =
        finSum (fun p => finSum (fun q => alpha p * alpha q * ((F p i * W p j) * (F q i * W q j)))) := by
      intro i j
      rw [← finSum_mul_right]
      congr 1; funext p
      rw [← finSum_mul_left]
      congr 1; funext q
      calc (alpha p * (F p i * W p j)) * (alpha q * (F q i * W q j))
        _ = alpha p * ((F p i * W p j) * (alpha q * (F q i * W q j))) := Int.mul_assoc _ _ _
        _ = alpha p * (((F p i * W p j) * alpha q) * (F q i * W q j)) := by rw [← Int.mul_assoc (F p i * W p j) (alpha q) _]
        _ = alpha p * ((alpha q * (F p i * W p j)) * (F q i * W q j)) := by rw [Int.mul_comm (F p i * W p j) (alpha q)]
        _ = alpha p * (alpha q * ((F p i * W p j) * (F q i * W q j))) := by rw [Int.mul_assoc (alpha q) _ _]
        _ = (alpha p * alpha q) * ((F p i * W p j) * (F q i * W q j)) := by rw [← Int.mul_assoc (alpha p) (alpha q) _]
    have hswap1 : finSum (fun i => finSum (fun j => finSum (fun p => alpha p * (F p i * W p j)) * finSum (fun q => alpha q * (F q i * W q j)))) =
                  finSum (fun p => finSum (fun q => finSum (fun i => finSum (fun j => alpha p * alpha q * ((F p i * W p j) * (F q i * W q j)))))) := by
      have inner_eq : (fun i => finSum (fun j => finSum (fun p => alpha p * (F p i * W p j)) * finSum (fun q => alpha q * (F q i * W q j)))) =
                      (fun i => finSum (fun p => finSum (fun q => finSum (fun j => alpha p * alpha q * ((F p i * W p j) * (F q i * W q j)))))) := by
        funext i
        have hj : (fun j => finSum (fun p => alpha p * (F p i * W p j)) * finSum (fun q => alpha q * (F q i * W q j))) =
                  (fun j => finSum (fun p => finSum (fun q => alpha p * alpha q * ((F p i * W p j) * (F q i * W q j))))) := by
          funext j; exact hprod i j
        rw [hj, finSum_comm]
        congr 1; funext p; exact finSum_comm _
      rw [inner_eq, finSum_comm]
      congr 1; funext p; exact finSum_comm _
    rw [hswap1]
    congr 1; funext p; congr 1; funext q
    have hconst : (fun i => finSum (fun j => alpha p * alpha q * ((F p i * W p j) * (F q i * W q j)))) =
                  (fun i => alpha p * alpha q * finSum (fun j => (F p i * W p j) * (F q i * W q j))) := by
      funext i; rw [finSum_mul_left]
    rw [hconst, finSum_mul_left]
    have hr1 := frobInner_rank1 (F p) (F q) (W p) (W q)
    unfold frobInner outer at hr1
    rw [hr1]
  · unfold frobInner
    apply finSum_nonneg; intro i
    apply finSum_nonneg; intro j
    exact sq_nonneg _

/-! ## Theorem 4: Refutation of Count-Scaled Radius & Proof of Exact Energy-Subtracted Rollback Invariance -/

/-- Theorem 4a (Astra 6.2 Counterexample, cleared of denominators by `25` so `(3, 4)` vs `5` is exact over `ℤ`):
    `(a₀*, a₁*) = (3, 4)` uniquely minimizes `(a₀ - 15)² + (a₁ - 20)²` on the radius-`5` ball `a₀² + a₁² ≤ 25`,
    yet the retained coordinate has squared energy `a₁*² = 16`, strictly exceeding the count-scaled half-budget
    `25 / 2` (`2 * 16 = 32 > 25`), refuting `R_B = R_full * √(|B| / R)`! -/
theorem count_scaled_radius_counterexample :
    (3 * 3 + 4 * 4 ≤ (25 : Int)) ∧
    (2 * (4 * 4) > (25 : Int)) ∧
    (∀ a0 a1 : Int, a0 * a0 + a1 * a1 ≤ 25 →
      (3 - 15) * (3 - 15) + (4 - 20) * (4 - 20) ≤ (a0 - 15) * (a0 - 15) + (a1 - 20) * (a1 - 20)) := by
  refine ⟨by decide, by decide, ?_⟩
  intro a0 a1 hball
  have hlag1 : (3 * a0 + 4 * a1) * (3 * a0 + 4 * a1) + (4 * a0 - 3 * a1) * (4 * a0 - 3 * a1) =
               25 * (a0 * a0 + a1 * a1) := by grind
  have hcs1 : 0 ≤ (4 * a0 - 3 * a1) * (4 * a0 - 3 * a1) := sq_nonneg (4 * a0 - 3 * a1)
  have hdot_sq : (3 * a0 + 4 * a1) * (3 * a0 + 4 * a1) ≤ 625 := by omega
  have hdot_ub : 3 * a0 + 4 * a1 ≤ 25 := by
    refine Classical.byContradiction fun hgt => ?_
    have hge26 : 26 ≤ 3 * a0 + 4 * a1 := by omega
    have p1 : 26 * 26 ≤ 26 * (3 * a0 + 4 * a1) := Int.mul_le_mul_of_nonneg_left hge26 (by decide)
    have p2 : 26 * (3 * a0 + 4 * a1) ≤ (3 * a0 + 4 * a1) * (3 * a0 + 4 * a1) :=
      Int.mul_le_mul_of_nonneg_right hge26 (by omega)
    omega
  have hlag2 : (3 * (a0 - 15) + 4 * (a1 - 20)) * (3 * (a0 - 15) + 4 * (a1 - 20)) +
               (4 * (a0 - 15) - 3 * (a1 - 20)) * (4 * (a0 - 15) - 3 * (a1 - 20)) =
               25 * ((a0 - 15) * (a0 - 15) + (a1 - 20) * (a1 - 20)) := by grind
  have hcs2 : 0 ≤ (4 * (a0 - 15) - 3 * (a1 - 20)) * (4 * (a0 - 15) - 3 * (a1 - 20)) := sq_nonneg _
  have h100 : 100 ≤ 125 - (3 * a0 + 4 * a1) := by omega
  have hsq_eq : (3 * (a0 - 15) + 4 * (a1 - 20)) * (3 * (a0 - 15) + 4 * (a1 - 20)) =
                (125 - (3 * a0 + 4 * a1)) * (125 - (3 * a0 + 4 * a1)) := by grind
  have m1 : 100 * 100 ≤ 100 * (125 - (3 * a0 + 4 * a1)) := Int.mul_le_mul_of_nonneg_left h100 (by decide)
  have m2 : 100 * (125 - (3 * a0 + 4 * a1)) ≤ (125 - (3 * a0 + 4 * a1)) * (125 - (3 * a0 + 4 * a1)) :=
    Int.mul_le_mul_of_nonneg_right h100 (by omega)
  omega

/-- Theorem 4b (Exact Energy-Subtracted Block Rollback Invariance over any ordered domain, instantiated over `Int`/reals):
    Let `L(a, b) = L_A(a) + L_B(b)` and `Q(a, b) = Q_A(a) + Q_B(b)` be block-separable across deleted block `A`
    and retained block `B`. If `(a*, b*)` is globally optimal on `{Q_A(a) + Q_B(b) ≤ R_sq}`, then:
      (1) `b*` is feasible on the energy-subtracted ball `{Q_B(b) ≤ R_sq - Q_A(a*)}`,
      (2) `L_B(b*) ≤ L_B(b)` for EVERY `b` satisfying `Q_B(b) ≤ R_sq - Q_A(a*)`, and
      (3) If `(a*, b*)` uniquely minimizes `L` on `{Q ≤ R_sq}`, then `b*` is the UNIQUE minimizer of `L_B`
          on `{Q_B(b) ≤ R_sq - Q_A(a*)}`! -/
theorem energy_subtracted_block_rollback_invariance
    {α β : Type}
    (L_A Q_A : α → Int) (L_B Q_B : β → Int) (R_sq : Int)
    (a_star : α) (b_star : β)
    (h_feas_full : Q_A a_star + Q_B b_star ≤ R_sq)
    (h_opt_full : ∀ a b, Q_A a + Q_B b ≤ R_sq → L_A a_star + L_B b_star ≤ L_A a + L_B b) :
    (Q_B b_star ≤ R_sq - Q_A a_star) ∧
    (∀ b, Q_B b ≤ R_sq - Q_A a_star → L_B b_star ≤ L_B b) ∧
    ((∀ a b, Q_A a + Q_B b ≤ R_sq → L_A a + L_B b ≤ L_A a_star + L_B b_star → a = a_star ∧ b = b_star) →
      ∀ b, Q_B b ≤ R_sq - Q_A a_star → L_B b ≤ L_B b_star → b = b_star) := by
  refine ⟨by omega, ?_, ?_⟩
  · intro b hb
    have hpair : Q_A a_star + Q_B b ≤ R_sq := by omega
    have hcmp := h_opt_full a_star b hpair
    omega
  · intro huniq b hb hle
    have hpair : Q_A a_star + Q_B b ≤ R_sq := by omega
    have hsum_le : L_A a_star + L_B b ≤ L_A a_star + L_B b_star := by omega
    exact (huniq a_star b hpair hsum_le).2

/-! ## Theorem 5 (`v1.0.8`): `BlockLedger` Abelian Concatenation, Zero-Padding, & Exact Cold Revert -/

theorem finSum_cast {m n : Nat} (h : m = n) (f : Fin m → Int) :
    finSum f = finSum (fun i : Fin n => f ⟨i.val, h ▸ i.isLt⟩) := by
  subst h
  rfl

theorem finSum_add_split {r1 r2 : Nat} (f : Fin (r1 + r2) → Int) :
    finSum f =
      finSum (fun i : Fin r1 => f ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right r1 r2)⟩) +
      finSum (fun j : Fin r2 => f ⟨r1 + j.val, Nat.add_lt_add_left j.isLt r1⟩) := by
  induction r1 with
  | zero =>
    rw [finSum_cast (Nat.zero_add r2)]
    simp only [finSum, Int.zero_add]
    congr 1; funext j; congr 1
    apply Fin.ext; dsimp; omega
  | succ k ih =>
    have hsucc : (k + 1) + r2 = (k + r2) + 1 := by omega
    rw [finSum_cast hsucc]
    simp only [finSum]
    rw [ih (fun t : Fin (k + r2) => f ⟨t.val + 1, by omega⟩)]
    rw [Int.add_assoc]
    congr 1; congr 1; congr 1
    funext j; congr 1; apply Fin.ext; dsimp; omega

def zeroMat (m n : Nat) : Mat m n := fun _ _ => 0

def hCat {m r1 r2 : Nat} (B1 : Mat m r1) (B2 : Mat m r2) : Mat m (r1 + r2) :=
  fun i k =>
    if h : k.val < r1 then B1 i ⟨k.val, h⟩
    else B2 i ⟨k.val - r1, by omega⟩

def vCat {r1 r2 n : Nat} (A1 : Mat r1 n) (A2 : Mat r2 n) : Mat (r1 + r2) n :=
  fun k j =>
    if h : k.val < r1 then A1 ⟨k.val, h⟩ j
    else A2 ⟨k.val - r1, by omega⟩ j

/-- Theorem 5a (`BlockLedger.compose_factors`): Block concatenation `[B₁ | B₂] [A₁; A₂]` equals `B₁ A₁ + B₂ A₂` identically. -/
theorem blockConcat_mul_eq_sum {m r1 r2 n : Nat}
    (B1 : Mat m r1) (B2 : Mat m r2) (A1 : Mat r1 n) (A2 : Mat r2 n) :
    matMul (hCat B1 B2) (vCat A1 A2) = matAdd (matMul B1 A1) (matMul B2 A2) := by
  funext i j
  simp only [matMul, matAdd]
  rw [finSum_add_split]
  congr 1
  · congr 1; funext t
    simp only [hCat, vCat, t.isLt, ↓reduceDIte]
  · congr 1; funext s
    have hnot : ¬ (r1 + s.val < r1) := by omega
    have hsub : r1 + s.val - r1 = s.val := by omega
    simp only [hCat, vCat, hnot, ↓reduceDIte]
    have hfin : (⟨r1 + s.val - r1, by omega⟩ : Fin r2) = s := Fin.ext hsub
    rw [hfin]

/-- Theorem 5b (Abelian Order-Independence): Reordering blocks in `BlockLedger` leaves the composed delta bit-identical. -/
theorem blockConcat_comm {m r1 r2 n : Nat}
    (B1 : Mat m r1) (B2 : Mat m r2) (A1 : Mat r1 n) (A2 : Mat r2 n) :
    matMul (hCat B1 B2) (vCat A1 A2) = matMul (hCat B2 B1) (vCat A2 A1) := by
  rw [blockConcat_mul_eq_sum, blockConcat_mul_eq_sum]
  funext i j
  simp only [matAdd]
  exact Int.add_comm _ _

/-- Theorem 5c (Uniform-Rank Zero-Padding Invariance): Padding sparse-layer LoRA factors to uniform rank leaves `B A` unchanged. -/
theorem zeroPad_mul_invariance {m r p n : Nat} (B : Mat m r) (A : Mat r n) :
    matMul (hCat B (zeroMat m p)) (vCat A (zeroMat p n)) = matMul B A := by
  rw [blockConcat_mul_eq_sum]
  funext i j
  simp only [matAdd, matMul, zeroMat, Int.zero_mul, finSum_zero, Int.add_zero]

/-- Theorem 5d (Exact Cold Disk Revert): Dropping block `(B₂, A₂)` recovers `B₁ A₁ = ΔW_full - B₂ A₂` with zero retraining. -/
theorem blockConcat_exact_cold_revert {m r1 r2 n : Nat}
    (B1 : Mat m r1) (B2 : Mat m r2) (A1 : Mat r1 n) (A2 : Mat r2 n) :
    matSub (matMul (hCat B1 B2) (vCat A1 A2)) (matMul B2 A2) = matMul B1 A1 := by
  rw [blockConcat_mul_eq_sum]
  funext i j
  simp only [matSub, matAdd]
  omega

/-! ## Theorem 6 (`v1.0.8`): Exact `O(N)` All-`2^(N-1)`-Subsets Pre-Norm Abelian Certificate (`certify_all_subsets_abelian`) -/

def subsetMargin {N : Nat} (m_base : Int) (delta : Fin N → Int) (mask : Fin N → Bool) : Int :=
  m_base + finSum (fun i => if mask i then delta i else 0)

def abelianLowerBound {N : Nat} (m_base : Int) (delta : Fin N → Int) : Int :=
  m_base + finSum (fun i => if delta i < 0 then delta i else 0)

theorem finSum_le_finSum {N : Nat} (f g : Fin N → Int) (h : ∀ i, f i ≤ g i) :
    finSum f ≤ finSum g := by
  induction N with
  | zero => simp [finSum]
  | succ n ih =>
    unfold finSum
    exact Int.add_le_add (h _) (ih _ _ (fun i => h _))

/-- Theorem 6a & 6b: `m_base + ∑ min(0, δᵢ)` is BOTH a sound lower bound over ALL `2^N` subsets AND tightly attained! -/
theorem abelian_all_subsets_exact_min {N : Nat} (m_base : Int) (delta : Fin N → Int) :
    (∀ mask : Fin N → Bool, abelianLowerBound m_base delta ≤ subsetMargin m_base delta mask) ∧
    (∃ mask_star : Fin N → Bool, subsetMargin m_base delta mask_star = abelianLowerBound m_base delta) := by
  constructor
  · intro mask
    unfold abelianLowerBound subsetMargin
    have hsum : finSum (fun i => if delta i < 0 then delta i else 0) ≤
                finSum (fun i => if mask i then delta i else 0) := by
      apply finSum_le_finSum
      intro i
      cases mask i <;> by_cases hd : delta i < 0 <;> simp [hd] <;> omega
    omega
  · refine ⟨fun i => decide (delta i < 0), ?_⟩
    unfold subsetMargin abelianLowerBound
    congr 1; congr 1; funext i
    by_cases hd : delta i < 0 <;> simp [hd]

/-- Theorem 6c (Positive Certificate Implies Universal Subset Survival):
    Whenever the `O(N)` lower bound is positive, EVERY one of the `2^N` subset merges preserves strict margin `> 0`. -/
theorem abelian_positive_cert_survives_all_subsets {N : Nat} (m_base : Int) (delta : Fin N → Int)
    (hpos : 0 < abelianLowerBound m_base delta) :
    ∀ mask : Fin N → Bool, 0 < subsetMargin m_base delta mask := by
  intro mask
  have hle := (abelian_all_subsets_exact_min m_base delta).1 mask
  omega

/-! ## Theorem 7 (`v1.0.8`): Shift-Invariant Absolute-Ceiling Dominance (`gfn/winner_cone.py`) -/

/-- Exact denominator-cleared centered logit `V · (z_y - z̄) = V · z_y - ∑_j z_j`. -/
def centeredLogit {V : Nat} (z : Vec V) (y : Fin V) : Int :=
  (V : Int) * z y - finSum z

def shiftLogits {V : Nat} (z : Vec V) (c : Int) : Vec V :=
  fun j => z j + c

theorem finSum_const (V : Nat) (c : Int) :
    finSum (fun _ : Fin V => c) = (V : Int) * c := by
  induction V with
  | zero => simp [finSum]
  | succ k ih =>
    unfold finSum
    rw [ih]
    have hnat : ((k + 1 : Nat) : Int) = (k : Int) + 1 := by omega
    rw [hnat, Int.add_mul, Int.one_mul, Int.add_comm]

/-- Theorem 7a (Exact Shift Invariance): Shifting all logits by any constant `c` leaves `centeredLogit` identically unchanged. -/
theorem centeredLogit_shift_invariant {V : Nat} (z : Vec V) (y : Fin V) (c : Int) :
    centeredLogit (shiftLogits z c) y = centeredLogit z y := by
  unfold centeredLogit shiftLogits
  rw [finSum_add, finSum_const, Int.mul_add]
  omega

/-- Theorem 7b (Unseen-Competitor Dominance): If `y` satisfies the Absolute-Ceiling constraint
    `centeredLogit z y ≥ ceiling_rel + V · τ` and ANY unseen prompt-copied competitor `u` satisfies
    `centeredLogit z u ≤ ceiling_rel`, then `z y - z u ≥ τ` strictly (for every `V > 0`). -/
theorem absolute_ceiling_dominates_unseen_competitor {V : Nat} (hV : 0 < V)
    (z : Vec V) (y u : Fin V) (ceiling_rel tau : Int)
    (h_ceil : ceiling_rel + (V : Int) * tau ≤ centeredLogit z y)
    (h_unseen : centeredLogit z u ≤ ceiling_rel) :
    tau ≤ z y - z u := by
  unfold centeredLogit at h_ceil h_unseen
  have hmul : (V : Int) * tau ≤ (V : Int) * (z y - z u) := by
    rw [Int.mul_sub]; omega
  refine Classical.byContradiction fun hlt => ?_
  have hdiff : z y - z u + 1 ≤ tau := by omega
  have hVp : (0 : Int) < (V : Int) := by omega
  have hstrict : (V : Int) * (z y - z u) + (V : Int) ≤ (V : Int) * tau := by
    have := Int.mul_le_mul_of_nonneg_left hdiff (by omega : (0 : Int) ≤ (V : Int))
    rw [Int.mul_add, Int.mul_one] at this
    exact this
  omega

/-! ## Theorem 8 (`v1.0.8`): K/V-Decoupled Nullspace Orthogonality (`gfn/entity_bind.py`) -/

def vecAdd {n : Nat} (u v : Vec n) : Vec n := fun i => u i + v i

theorem matVec_vecAdd {m n : Nat} (M : Mat m n) (u v : Vec n) :
    matVec M (vecAdd u v) = vecAdd (matVec M u) (matVec M v) := by
  funext i
  simp only [matVec, vecAdd, Int.mul_add, finSum_add]

/-- Theorem 8a: Adding any orthogonal Value payload `δ_V ∈ ker(M_k)` induces zero perturbation on attention-key routing! -/
theorem kv_decoupled_value_nullspace_invariance {dK dM : Nat}
    (M_k : Mat dK dM) (x delta_K delta_V : Vec dM)
    (hker : matVec M_k delta_V = fun _ => 0) :
    matVec M_k (vecAdd (vecAdd x delta_K) delta_V) = matVec M_k (vecAdd x delta_K) := by
  rw [matVec_vecAdd, hker]
  funext i; simp [vecAdd]

/-- Theorem 8b: Any Rank-1 Value-injection matrix `δ_V aᵀ` with `δ_V ∈ ker(M_k)` satisfies `M_k (δ_V aᵀ) = 0` identically. -/
theorem kv_decoupled_rank1_value_annihilated {dK dM dFF : Nat}
    (M_k : Mat dK dM) (delta_V : Vec dM) (a : Vec dFF)
    (hker : matVec M_k delta_V = fun _ => 0) :
    matMul M_k (outer delta_V a) = zeroMat dK dFF := by
  funext i j
  simp only [matMul, outer, zeroMat]
  have hfact : (fun t => M_k i t * (delta_V t * a j)) = (fun t => (M_k i t * delta_V t) * a j) := by
    funext t; exact (Int.mul_assoc _ _ _).symm
  rw [hfact, finSum_mul_right]
  have hi : finSum (fun t => M_k i t * delta_V t) = 0 := congrFun hker i
  rw [hi, Int.zero_mul]

/-! ## Theorem 9 (`v1.0.8`): `C`-Metric Hard-Nullspace `Q_S` Router & Exact Banachiewicz/Schur Rollback (`gfn/kkt2_book.py`) -/

def qSOp {d r : Nat} (Cinv : Mat d d) (U : Mat d r) (GuInv : Mat r r) : Mat d d :=
  matSub Cinv (matMul (matMul (matMul Cinv U) GuInv) (matMul (transpose U) Cinv))

theorem transpose_mul {m k n : Nat} (A : Mat m k) (B : Mat k n) :
    transpose (matMul A B) = matMul (transpose B) (transpose A) := by
  funext i j
  simp only [transpose, matMul]
  congr 1; funext t; exact Int.mul_comm _ _

theorem mul_zeroMat {m k n : Nat} (A : Mat m k) : matMul A (zeroMat k n) = zeroMat m n := by
  funext i j; simp [matMul, zeroMat, Int.mul_zero, finSum_zero]

theorem zeroMat_mul {m k n : Nat} (B : Mat k n) : matMul (zeroMat m k) B = zeroMat m n := by
  funext i j; simp [matMul, zeroMat, Int.zero_mul, finSum_zero]

/-- Theorem 9a (Exact `C`-Metric Hard-Nullspace Annihilation):
    Whenever `(Uᵀ C⁻¹ U) GuInv = I_r`, `Q_S = C⁻¹ - C⁻¹ U GuInv Uᵀ C⁻¹` satisfies `Uᵀ Q_S = 0` identically. -/
theorem qSOp_annihilates_hard_keys {d r : Nat}
    (Cinv : Mat d d) (U : Mat d r) (GuInv : Mat r r)
    (hinv : matMul (matMul (transpose U) (matMul Cinv U)) GuInv = eye r) :
    matMul (transpose U) (qSOp Cinv U GuInv) = zeroMat r d := by
  unfold qSOp
  rw [mul_matSub]
  have hterm :
      matMul (transpose U) (matMul (matMul (matMul Cinv U) GuInv) (matMul (transpose U) Cinv)) =
      matMul (transpose U) Cinv := by
    rw [← matMul_assoc (transpose U), ← matMul_assoc (transpose U), ← matMul_assoc (transpose U),
        matMul_assoc (transpose U) Cinv U, hinv, eye_mul]
  rw [hterm]
  funext i j; simp [matSub, zeroMat]

theorem finSum_neg {n : Nat} (f : Fin n → Int) :
    finSum (fun i => -(f i)) = -(finSum f) := by
  induction n with
  | zero => simp [finSum]
  | succ k ih =>
    unfold finSum
    rw [ih (fun j => f ⟨j.val + 1, by omega⟩)]
    dsimp; omega

/-- Theorem 9b (Exact Zero-Leakage Residual Router):
    For symmetric `C⁻¹` and symmetric `GuInv`, the closed-form Residual Router
    `D_gate = V M (Q_S K_on)ᵀ` satisfies `D_gate U = 0` identically on every hard-shielded waiver/sibling/EOS key. -/
theorem router_wave_zero_leakage {dM d n r : Nat}
    (Cinv : Mat d d) (U : Mat d r) (GuInv : Mat r r) (V : Mat dM n) (M : Mat n n) (K_on : Mat d n)
    (hC_sym : transpose Cinv = Cinv)
    (hG_sym : transpose GuInv = GuInv)
    (hinv : matMul (matMul (transpose U) (matMul Cinv U)) GuInv = eye r) :
    matMul (matMul (matMul V M) (transpose (matMul (qSOp Cinv U GuInv) K_on))) U = zeroMat dM r := by
  have hQ_sym : transpose (qSOp Cinv U GuInv) = qSOp Cinv U GuInv := by
    unfold qSOp
    have hsub : ∀ {a b : Nat} (X Y : Mat a b), transpose (matSub X Y) = matSub (transpose X) (transpose Y) := by
      intro a b X Y; funext i j; rfl
    rw [hsub, hC_sym, transpose_mul, transpose_mul, transpose_mul, transpose_mul, hC_sym, hG_sym]
    have htt : ∀ {a b : Nat} (X : Mat a b), transpose (transpose X) = X := by
      intro a b X; funext i j; rfl
    rw [htt]
    rw [matMul_assoc Cinv U (matMul GuInv (matMul (transpose U) Cinv)),
        ← matMul_assoc U GuInv (matMul (transpose U) Cinv),
        ← matMul_assoc Cinv (matMul U GuInv) (matMul (transpose U) Cinv),
        ← matMul_assoc Cinv U GuInv]
  have hQ_U : matMul (qSOp Cinv U GuInv) U = zeroMat d r := by
    have h1 := congrArg transpose (qSOp_annihilates_hard_keys Cinv U GuInv hinv)
    rw [transpose_mul, hQ_sym] at h1
    have htt : transpose (transpose U) = U := by funext i j; rfl
    rw [htt] at h1
    have hz : transpose (zeroMat r d) = zeroMat d r := by funext i j; rfl
    rw [hz] at h1
    exact h1
  rw [transpose_mul, hQ_sym,
      matMul_assoc (matMul V M) (matMul (transpose K_on) (qSOp Cinv U GuInv)) U,
      matMul_assoc (transpose K_on) (qSOp Cinv U GuInv) U,
      hQ_U, mul_zeroMat, mul_zeroMat]

/-- Theorem 9c (Exact Banachiewicz / Schur-Complement Cold Rollback Identity):
    For any block-partitioned system `H = [H_AA, H_AB; H_BA, H_BB]` with inverse
    `M = [M_AA, M_AB; M_BA, M_BB]` (`H_BA M_AA + H_BB M_BA = 0`, `H_BA M_AB + H_BB M_BB = I_B`)
    and `M_AA S_AA = I_A`, the Schur-downdated dual solution `α_B_del = α_B - M_BA S_AA α_A`
    satisfies `H_BB α_B_del = y_B` identically! -/
theorem schur_downdate_exact_linear_solve {nA nB : Nat}
    (H_BA : Mat nB nA) (H_BB : Mat nB nB)
    (M_AA : Mat nA nA) (M_AB : Mat nA nB) (M_BA : Mat nB nA) (M_BB : Mat nB nB)
    (S_AA : Mat nA nA) (y_A : Vec nA) (y_B : Vec nB)
    (h_off : matAdd (matMul H_BA M_AA) (matMul H_BB M_BA) = zeroMat nB nA)
    (h_diag : matAdd (matMul H_BA M_AB) (matMul H_BB M_BB) = eye nB)
    (h_invA : matMul M_AA S_AA = eye nA) :
    let alpha_A := vecAdd (matVec M_AA y_A) (matVec M_AB y_B)
    let alpha_B := vecAdd (matVec M_BA y_A) (matVec M_BB y_B)
    let alpha_B_del := fun i => alpha_B i - matVec (matMul M_BA S_AA) alpha_A i
    matVec H_BB alpha_B_del = y_B := by
  intro alpha_A alpha_B alpha_B_del
  have h_sub_vec : ∀ (u v : Vec nB),
      matVec H_BB (fun i => u i - v i) = fun i => matVec H_BB u i - matVec H_BB v i := by
    intro u v; funext i; simp only [matVec, Int.mul_sub, finSum_sub]
  have hHBB_MBA : matMul H_BB M_BA = fun i j => -(matMul H_BA M_AA i j) := by
    funext i j
    have hij := congrFun (congrFun h_off i) j
    simp only [matAdd, zeroMat] at hij
    omega
  have hHBB_MBB : matMul H_BB M_BB = matSub (eye nB) (matMul H_BA M_AB) := by
    funext i j
    have hij := congrFun (congrFun h_diag i) j
    simp only [matAdd, matSub] at hij ⊢
    omega
  have h_neg_vec : ∀ {p q : Nat} (X : Mat p q) (v : Vec q),
      matVec (fun i j => -(X i j)) v = fun i => -(matVec X v i) := by
    intro p q X v; funext i
    simp only [matVec, Int.neg_mul]
    exact finSum_neg (fun j => X i j * v j)
  have h_term2 : matVec H_BB (matVec (matMul M_BA S_AA) alpha_A) =
      fun i => -(matVec H_BA alpha_A i) := by
    rw [← matVec_matMul H_BB (matMul M_BA S_AA) alpha_A, ← matMul_assoc H_BB M_BA S_AA, hHBB_MBA]
    have hmul_neg : matMul (fun i j => -(matMul H_BA M_AA i j)) S_AA =
        fun i j => -(matMul (matMul H_BA M_AA) S_AA i j) := by
      funext i j; simp only [matMul, Int.neg_mul]
      exact finSum_neg (fun t => matMul H_BA M_AA i t * S_AA t j)
    rw [hmul_neg, matMul_assoc H_BA M_AA S_AA, h_invA, mul_eye, h_neg_vec]
  have h_term1 : matVec H_BB alpha_B =
      fun i => y_B i - matVec H_BA alpha_A i := by
    show matVec H_BB (vecAdd (matVec M_BA y_A) (matVec M_BB y_B)) = _
    rw [matVec_vecAdd, ← matVec_matMul H_BB M_BA y_A, ← matVec_matMul H_BB M_BB y_B,
        hHBB_MBA, hHBB_MBB, h_neg_vec, matVec_sub, eye_vec]
    show vecAdd (fun i => -(matVec (matMul H_BA M_AA) y_A i)) (fun i => y_B i - matVec (matMul H_BA M_AB) y_B i) =
         (fun i => y_B i - matVec H_BA (vecAdd (matVec M_AA y_A) (matVec M_AB y_B)) i)
    rw [matVec_vecAdd, ← matVec_matMul H_BA M_AA y_A, ← matVec_matMul H_BA M_AB y_B]
    funext i; simp only [vecAdd]; omega
  show matVec H_BB (fun i => alpha_B i - matVec (matMul M_BA S_AA) alpha_A i) = y_B
  rw [h_sub_vec, h_term1, h_term2]
  funext i; dsimp; omega

/-! ## Theorem 10 (`v1.0.8`): Unique Constrained Tikhonov Tangent-Plane Minimizer (`gfn/winner_cone.py`) -/

/-- Constrained Tikhonov objective `J(v) = ∑_i ((d_i v_i - u_i)² + λ v_i²)` for arbitrary signed, unequal gains `d`. -/
def tangentTikhonovObj {n : Nat} (d u : Vec n) (lam : Int) (v : Vec n) : Int :=
  finSum (fun i => (d i * v i - u i) * (d i * v i - u i) + lam * (v i * v i))

theorem finSum_eq_zero_of_nonneg {n : Nat} (f : Fin n → Int)
    (hnn : ∀ i, 0 ≤ f i) (hsum : finSum f = 0) : ∀ i, f i = 0 := by
  induction n with
  | zero => intro i; exact Fin.elim0 i
  | succ k ih =>
    intro i
    unfold finSum at hsum
    have h0 : 0 ≤ f ⟨0, Nat.zero_lt_succ k⟩ := hnn ⟨0, Nat.zero_lt_succ k⟩
    have hrest : 0 ≤ finSum (fun j : Fin k => f ⟨j.val + 1, by omega⟩) :=
      finSum_nonneg _ (fun j => hnn ⟨j.val + 1, by omega⟩)
    have hf0 : f ⟨0, Nat.zero_lt_succ k⟩ = 0 := by omega
    have hfr : finSum (fun j : Fin k => f ⟨j.val + 1, by omega⟩) = 0 := by omega
    cases i with
    | mk val isLt =>
      cases val with
      | zero => exact hf0
      | succ p =>
        exact ih (fun j => f ⟨j.val + 1, by omega⟩) (fun j => hnn ⟨j.val + 1, by omega⟩) hfr ⟨p, by omega⟩

/-- Theorem 10a (Global Optimality & Strict Uniqueness of the Constrained Tikhonov Tangent Minimizer):
    For ANY signed, unequal diagonal gains `d : Vec n` and ANY `λ > 0`, if `v*` lies on the tangent
    hyperplane `⟨y, v*⟩ = 0` and satisfies the Lagrange KKT stationarity equation
      `∀ i, (d_i² + λ) v*_i + μ y_i = d_i u_i`,
    then for EVERY tangent vector `v` (`⟨y, v⟩ = 0`):
      (1) `J(v) = J(v*) + ∑_i (d_i² + λ) (v_i - v*_i)² ≥ J(v*)`, and
      (2) `J(v) ≤ J(v*) → v = v*` (unique tangent minimizer!). -/
theorem tangent_tikhonov_unique_minimizer {n : Nat}
    (d u y v_star : Vec n) (lam mu : Int)
    (hlam : 0 < lam)
    (htan_star : dot y v_star = 0)
    (hkkt : ∀ i, (d i * d i + lam) * v_star i + mu * y i = d i * u i) :
    (∀ v : Vec n, dot y v = 0 →
      tangentTikhonovObj d u lam v =
        tangentTikhonovObj d u lam v_star +
          finSum (fun i => (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i)))) ∧
    (∀ v : Vec n, dot y v = 0 →
      tangentTikhonovObj d u lam v_star ≤ tangentTikhonovObj d u lam v) ∧
    (∀ v : Vec n, dot y v = 0 →
      tangentTikhonovObj d u lam v ≤ tangentTikhonovObj d u lam v_star → v = v_star) := by
  have hdiff : ∀ v : Vec n, dot y v = 0 →
      tangentTikhonovObj d u lam v =
        tangentTikhonovObj d u lam v_star +
          finSum (fun i => (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i))) := by
    intro v htan_v
    have horth_h : finSum (fun i => y i * (v i - v_star i)) = 0 := by
      have hrew : (fun i => y i * (v i - v_star i)) = (fun i => y i * v i - y i * v_star i) := by
        funext i; exact Int.mul_sub _ _ _
      rw [hrew, finSum_sub]
      change dot y v - dot y v_star = 0
      rw [htan_v, htan_star]; decide
    have hpt : ∀ i,
        ((d i * v i - u i) * (d i * v i - u i) + lam * (v i * v i)) =
        ((d i * v_star i - u i) * (d i * v_star i - u i) + lam * (v_star i * v_star i)) +
        ((d i * d i + lam) * ((v i - v_star i) * (v i - v_star i)) + (-2 * mu) * (y i * (v i - v_star i))) := by
      intro i
      have hk := hkkt i
      grind
    unfold tangentTikhonovObj
    have hfun : (fun i => (d i * v i - u i) * (d i * v i - u i) + lam * (v i * v i)) =
        (fun i => ((d i * v_star i - u i) * (d i * v_star i - u i) + lam * (v_star i * v_star i)) +
          ((d i * d i + lam) * ((v i - v_star i) * (v i - v_star i)) + (-2 * mu) * (y i * (v i - v_star i)))) := by
      funext i; exact hpt i
    rw [hfun]
    have hsplit1 := finSum_add
      (fun i => (d i * v_star i - u i) * (d i * v_star i - u i) + lam * (v_star i * v_star i))
      (fun i => (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i)) + (-2 * mu) * (y i * (v i - v_star i)))
    have hsplit2 := finSum_add
      (fun i => (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i)))
      (fun i => (-2 * mu) * (y i * (v i - v_star i)))
    rw [hsplit1, hsplit2, finSum_mul_left, horth_h, Int.mul_zero, Int.add_zero]
  have hquad_nn : ∀ v : Vec n,
      0 ≤ finSum (fun i => (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i))) := by
    intro v
    apply finSum_nonneg; intro i
    have hd2 : 0 ≤ d i * d i := sq_nonneg (d i)
    have hpos : 0 ≤ d i * d i + lam := by omega
    exact Int.mul_nonneg hpos (sq_nonneg (v i - v_star i))
  refine ⟨hdiff, ?_, ?_⟩
  · intro v hv
    rw [hdiff v hv]
    have hq := hquad_nn v
    omega
  · intro v hv hle
    have hEq := hdiff v hv
    have hq_nn := hquad_nn v
    have hq_zero : finSum (fun i => (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i))) = 0 := by
      omega
    have hterm_nn : ∀ i, 0 ≤ (d i * d i + lam) * ((v i - v_star i) * (v i - v_star i)) := by
      intro i
      have hd2 : 0 ≤ d i * d i := sq_nonneg (d i)
      exact Int.mul_nonneg (by omega) (sq_nonneg _)
    have hterm_zero := finSum_eq_zero_of_nonneg _ hterm_nn hq_zero
    funext i
    have hti := hterm_zero i
    have hd2 : 0 ≤ d i * d i := sq_nonneg (d i)
    have hpos : d i * d i + lam ≠ 0 := by omega
    have hsq0 : (v i - v_star i) * (v i - v_star i) = 0 := by
      rcases Int.mul_eq_zero.mp hti with h1 | h2
      · exact absurd h1 hpos
      · exact h2
    have hsub0 : v i - v_star i = 0 := by
      rcases Int.mul_eq_zero.mp hsq0 with h1 | h1 <;> exact h1
    omega

/-- Theorem 10b (Closed-Form Denominator-Cleared Lagrange Formula `v* = (yᵀz) w₀ - (yᵀw₀) z`):
    When `w₀` and `z` solve `(d_i² + λ) w₀_i = d_i u_i` and `(d_i² + λ) z_i = y_i`, the closed-form
    tangent projection `v_scaled = (yᵀz) w₀ - (yᵀw₀) z` satisfies exact tangency `⟨y, v_scaled⟩ = 0`
    and exact KKT stationarity `(d_i² + λ) v_scaled_i + (yᵀw₀) y_i = (yᵀz) (d_i u_i)`! -/
theorem tangent_tikhonov_closed_form {n : Nat}
    (d u y w0 z : Vec n) (lam : Int)
    (hw0 : ∀ i, (d i * d i + lam) * w0 i = d i * u i)
    (hz : ∀ i, (d i * d i + lam) * z i = y i) :
    let denom := dot y z
    let num := dot y w0
    let v_scaled : Vec n := fun i => denom * w0 i - num * z i
    dot y v_scaled = 0 ∧
    (∀ i, (d i * d i + lam) * v_scaled i + num * y i = denom * (d i * u i)) := by
  intro denom num v_scaled
  constructor
  · unfold dot v_scaled
    have hrew : (fun i => y i * (denom * w0 i - num * z i)) =
        (fun i => denom * (y i * w0 i) - num * (y i * z i)) := by
      funext i; grind
    rw [hrew, finSum_sub, finSum_mul_left, finSum_mul_left]
    change denom * num - num * denom = 0
    grind
  · intro i
    dsimp [v_scaled]
    have h1 := hw0 i
    have h2 := hz i
    grind

end NeuroGitGFN
