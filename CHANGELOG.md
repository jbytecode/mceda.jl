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
