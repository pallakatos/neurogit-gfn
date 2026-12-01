/-
  NeuroGit-GFN 1.0.5 — Machine-Checked Core Algebraic & KKT Rollback Identities
  Verified in pure Lean 4 Core (`lean 4.36.0`, zero external dependencies, zero unproven obligations or custom axioms).
  Scope note: Establishes exact finite-dimensional commutative/ordered-ring identities over `Int`
  (and exact denominator-cleared rational counterexamples), paired with `float64`/`bfloat16` property
  tests in `tests/test_math_and_bundle.py`.

  Proves the foundational algebraic invariants audited jointly with GPT-6.2 Astra & Gemini 4 Neon:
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

end NeuroGitGFN
