# 0.3.1

- The default local search of `mceda` is now `:hj_mads` (Hooke–Jeeves followed by the
  MADS-type poll); `localsearch = true` also means `:hj_mads`. `mccga` keeps
  Hooke–Jeeves (`:hj`), as in the original algorithm. Pass `localsearch = :hj` to get the
  0.3.0 behaviour of `mceda`.

# 0.3.0

- New local searches, selected with `localsearch`: `:mads` (MADS-type poll with random
  orthonormal directions), `:hj_mads` (Hooke–Jeeves followed by MADS) and `:rosenbrock`
  (rotating coordinates); `:hj` stays the default, `false` disables the local search.
- Restarts: `budget = n` repeats complete runs with fresh random numbers until `n`
  evaluations are spent and returns the best solution of all runs.
- `MCEDAResult` has a new field `runs`; `options` records `localsearch` as a symbol and
  `budget`.
- New dependency: LinearAlgebra (standard library).

# 0.2.0

- Package renamed from `MCCGA` to `MCEDA`; new entry point `mceda(f, lower, upper; ...)`.
- Optimisers: compact GA (MCCGA), UMDA and eCGA on IEEE-754 bit strings.
- Probability models: per-bit and IEEE-aware (sign and exponent bits modelled jointly).
- Constraint handling: feasibility rules, ε-level selection with a decreasing ε, static
  penalty; `constrained` helper; the box is always enforced.
- Initial model from feasible samples (`init = :feasible`).
- Hooke–Jeeves local search with feasibility rules and an evaluation budget replaces
  Optim's Nelder–Mead; start from the best solution, a sampled solution or both.
- The best solution found is always returned; evaluations are counted and budgeted.
- Fixed: `final_prob_vector` held a sampled bit string instead of the probability vector.
- `mccga(; lower, upper, costfunction, ...)` is deprecated; the `Functions` module was
  removed.

# 0.1.2

- Faster bit operations

# 0.1.1

- New test functions

# 0.1.0

- Initial commit
