# MCEDA.jl

Machine-coded estimation of distribution algorithms for real-valued optimisation in Julia,
with or without general constraints.

MCEDA encodes each decision variable as its IEEE-754 single-precision bit string and runs an
estimation of distribution algorithm (EDA) on these strings. Decoding is a reinterpretation
of the bits, so there is no discretisation step, precision parameter or decoding range. The
package generalises the machine-coded compact genetic algorithm (MCCGA; Satman & Akadal,
2020). The algorithm runs in three stages, and each stage is an option:

| Stage | Options |
|---|---|
| 1. Initial model | from all uniform samples of the box, or from the feasible samples only |
| 2. EDA | compact GA (`:cga`, i.e. MCCGA), UMDA (`:umda`), extended compact GA (`:ecga`) |
| Probability model | one probability per bit (`:bits`), or sign and exponent bits modelled jointly (`:ieee`) |
| 3. Local search | Hooke–Jeeves, MADS-type poll, Hooke–Jeeves then MADS, or Rosenbrock; from the best solution, a sampled solution, or both |
| Restarts | optional total evaluation budget; complete runs are repeated until it is spent |
| Constraints | feasibility rules (`:rules`), ε-level selection (`:eps`), static penalty (`:penalty`) |

## Installation

The package is not registered yet. Install it from GitHub:

```julia
] add https://github.com/jbytecode/mceda.jl
```

Julia 1.10 or later is required.

## Quick start

```julia
using MCEDA

f(x) = (x[1] - 3.14159)^2 + (x[2] - 2.71828)^2
result = mceda(f, [-10.0, -10.0], [10.0, 10.0]; seed = 1)

result.minimizer     # ≈ [3.14159, 2.71828]
result.minimum
result.evaluations
```

### Constrained problems

The objective returns a tuple `(objective, violation)`, where `violation ≥ 0` is the total
constraint violation. `constrained` builds such a function from inequality constraints
(`g(x) ≤ 0`) and equality constraints (`|h(x)| ≤ eqtol`):

```julia
# minimise x₁² + x₂²  subject to  x₁ + x₂ ≥ 5  and  x₁ - 2x₂ = 0
fv = constrained(x -> x[1]^2 + x[2]^2;
                 inequalities = x -> [5 - x[1] - x[2]],
                 equalities   = x -> [x[1] - 2x[2]],
                 eqtol = 1e-4)

result = mceda(fv, [-10.0, -10.0], [10.0, 10.0]; optimizer = :umda, seed = 1)
result.feasible, result.minimum, result.violation
```

You can also write the tuple yourself: `fv(x) = (objective(x), violation(x))`.

The box `lower ≤ x ≤ upper` is always enforced. Points are clamped into it before the
objective is called, and the distance moved is added to the violation.

### Choosing the options

```julia
mceda(f, lower, upper;
      optimizer = :cga,       # :cga, :umda or :ecga
      model     = :ieee,      # :ieee or :bits
      handling  = :eps,       # :eps, :rules or :penalty
      init      = :uniform,   # :uniform or :feasible
      popsize   = nothing,    # 500 for :cga (step 1/N), 250 for :umda / :ecga
      localsearch = :hj_mads, # :hj_mads, :hj, :mads, :rosenbrock or false
      hjstart   = :both,      # :both, :best or :sampled
      budget    = nothing,    # e.g. 200_000: restart until this many evaluations are spent
      seed      = 1)
```

The defaults follow the experiments in the accompanying article:

- **`model`.** The bit model is biased towards zero and towards numbers with few nonzero bits:
  - it reaches optima at the origin easily;
  - it tends to collapse coordinates to zero when the optimum is elsewhere, notably on constrained problems.

  The IEEE-aware model removes this bias. It was better on the constrained benchmarks and
  on shifted functions; the bit model was better on functions whose minimum is at the
  origin.
- **`handling`.**
  - `:rules` uses Deb's feasibility rules in every comparison.
  - `:eps` relaxes them in the selection step with a tolerance ε that shrinks to zero (see `EpsSchedule`). It helped on problems with several active constraints or equalities.
  - `:penalty` minimises `f + penalty * v`.

  Without constraints the three options behave the same.
- **`init = :feasible`.** Evaluates the `maxsamples` initial points and builds the model
  from the feasible ones. If fewer than `init_keep` of them are feasible, it uses the
  least-violating ones instead. It helps when the feasible region is small.
- **`localsearch`.**
  - `:hj_mads` (default) runs Hooke–Jeeves and then MADS from its result. It was the best option in the experiments of the accompanying article, with and without constraints.
  - `:hj` is Hooke–Jeeves, which moves along the coordinate axes, as in MCCGA.
  - `:mads` polls random orthonormal directions (a simplified mesh adaptive direct search). It can move along active constraints that are not aligned with the axes, where Hooke–Jeeves stalls.
  - `:rosenbrock` rotates its directions towards the progress made (Rosenbrock's method).

  None of them uses derivatives.
- **`budget`.** A single run stops when its model converges, often after a few tens of
  thousands of evaluations. With `budget`, runs are repeated with fresh random numbers
  until the budget is spent, and the best solution of all runs is returned
  (`result.runs` gives the number of runs).
- **`optimizer`.** `:cga` keeps a single probability model. It is the most compact and,
  with a large `popsize`, the most thorough. `:umda` is the cheapest population-based
  option. `:ecga` learns groups of linked bits at about ten times the CPU cost of `:umda`.

### The original MCCGA

```julia
mccga(f, lower, upper; popsize = 100)   # compact GA, bit model, feasibility rules
```

`mccga` is `mceda` with `optimizer = :cga`, `model = :bits`, `handling = :rules` and `localsearch = :hj`.
`hjstart = :sampled` reproduces the local-search start of the original algorithm. The
keyword form of version 0.1, `mccga(lower = ..., upper = ..., costfunction = ..., popsize = ...)`,
still works but is deprecated.

### The result

`mceda` returns an `MCEDAResult` with the following fields:

| Field | Contents |
|---|---|
| `minimizer`, `minimum`, `violation`, `feasible` | the best point found |
| `minimum_before_localsearch`, `violation_before_localsearch` | the best point before the Hooke–Jeeves stage |
| `evaluations`, `iterations`, `runs`, `stopreason` | cost of the run, number of runs (restarts), and why the EDA stage stopped |
| `initial_probabilities`, `final_probabilities` | bit probabilities of the model before and after the EDA stage |
| `mean_group_size` | mean size of the linkage groups (eCGA) |
| `options` | the options of the run |

### Other exported functions

- `hookejeeves(f, x0; startstep, endstep, maxevals)`: Hooke–Jeeves on its own. It works with or without constraints.
- `bits(x)`, `floats(b)`: IEEE-754 encoding and decoding.
- `EpsSchedule(; theta, Tc, cp)`: the ε schedule for `handling = :eps`.

Every function has a docstring; for example, type `?mceda` in the REPL.

## Changes from version 0.1 (package `MCCGA`)

Version 0.2 renames the package to `MCEDA` and rewrites it:

- **Local search.** Hooke–Jeeves, as in the article, replaces Optim's Nelder–Mead. It respects the box and the constraints and has an evaluation budget. The `Optim` dependency was removed.
- **Best solution.** The best solution found is kept and returned. In version 0.1 the result came from a single string sampled from the final model, and could be worse than points already seen.
- **Constraints.** Selection, best-so-far and local search use the same feasibility rules. Version 0.1 compared constraints by absolute deviations but penalised squared deviations in the local search, and treated only exact zeros as feasible.
- **Evaluations.** They are counted, and every stage has a budget.
- **Result field.** `final_prob_vector` held a sampled bit string instead of the probability vector. This is fixed as `final_probabilities`.
- **New options.** UMDA and eCGA optimisers, the IEEE-aware model, ε-level selection, feasible initial samples and the local-search start.
- **Removed.** The test-function module `Functions`.

## Citation

If you use the package, please cite:

- Satman, M. H. & Akadal, E. (2020). Machine coded compact genetic algorithms for real
  parameter optimization problems. *Alphanumeric Journal*, 8(1), 43–58.
  https://doi.org/10.17093/alphanumeric.576919

The MCEDA framework (the population-based optimisers, the IEEE-aware model and the
constraint handling) is described in a manuscript in preparation.

Related patent: Satman, M. H. & Akadal, E. Makine Kodlu Hibrit Kompakt Genetik Algoritmalar
Optimizasyon Yöntemi, TR Patent 2018-GE-510239.

## License

See [LICENSE](LICENSE).
