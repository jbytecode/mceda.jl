"""
    MCEDAResult

Result of [`mceda`](@ref) and [`mccga`](@ref).

Fields
- `minimizer::Vector{Float64}`: best point found.
- `minimum::Float64`: its objective value (without penalty).
- `violation::Float64`: its total constraint violation (0 when feasible).
- `feasible::Bool`: `violation ≤ feastol`.
- `minimum_before_localsearch`, `violation_before_localsearch`: best point of the EDA stage.
- `evaluations::Int`: calls of the objective, including evaluated initial samples and the
  local search.
- `iterations::Int`: tournaments (compact optimiser) or generations (UMDA, eCGA) of the
  last complete run.
- `runs::Int`: number of runs (1 without `budget`; with `budget`, the restarts started,
  including the one the budget interrupted).
- `stopreason::Symbol`: why the EDA stage stopped — `:converged` (the model or population
  converged), `:stagnation` (the last `popsize` winners had identical fitness, or no
  improvement for `stall` generations), `:generations` or `:evaluations`; `:budget` when
  restarts were stopped by `budget`.
- `initial_probabilities`, `final_probabilities`: bit probabilities of the model before and
  after the EDA stage (for the IEEE-aware model, the marginals of the sign/exponent bits).
- `mean_group_size::Float64`: mean size of the linkage groups (eCGA; 1 otherwise).
- `options::NamedTuple`: the options of the run.
"""
struct MCEDAResult
    minimizer::Vector{Float64}
    minimum::Float64
    violation::Float64
    feasible::Bool
    minimum_before_localsearch::Float64
    violation_before_localsearch::Float64
    evaluations::Int
    iterations::Int
    runs::Int
    stopreason::Symbol
    initial_probabilities::Vector{Float64}
    final_probabilities::Vector{Float64}
    mean_group_size::Float64
    options::NamedTuple
end

function Base.show(io::IO, ::MIME"text/plain", r::MCEDAResult)
    o = r.options
    println(io, "MCEDAResult ($(o.optimizer), $(o.model) model, $(o.handling))")
    println(io, "  minimizer   : ", r.minimizer)
    println(io, "  minimum     : ", r.minimum)
    println(io, "  violation   : ", r.violation, r.feasible ? " (feasible)" : " (infeasible)")
    println(io, "  before LS   : ", r.minimum_before_localsearch,
            " (violation ", r.violation_before_localsearch, ")")
    println(io, "  evaluations : ", r.evaluations)
    println(io, "  iterations  : ", r.iterations, " (stopped: ", r.stopreason, ")")
    r.runs > 1 && println(io, "  runs        : ", r.runs)
end

const DEFAULT_POPSIZE = (cga = 500, umda = 250, ecga = 250)

struct BudgetSpent <: Exception end

"Counts evaluations over restarts, keeps the best point, and stops when the budget is spent."
mutable struct BudgetTracker{F}
    f::F
    n::Int
    limit::Int
    best::Tuple{Float64,Float64}
    bestx::Vector{Float64}
end
function (t::BudgetTracker)(x)
    t.n >= t.limit && throw(BudgetSpent())
    r = fitness(t.f(x)); t.n += 1
    better(r, t.best) && (t.best = r; t.bestx = copy(x))
    r
end

"""
    mceda(f, lower, upper; kwargs...) -> MCEDAResult

Minimise `f` over the box `lower ≤ x ≤ upper` with a machine-coded estimation of
distribution algorithm.  Candidates are encoded as the IEEE-754 single-precision bit
strings of their coordinates.  A run has three stages:

1. an initial probability model (or population) is built from `maxsamples` uniform points
   of the box (or from the feasible ones, `init = :feasible`);
2. an EDA (`optimizer`) refines it;
3. a derivative-free local search polishes the result.

With `budget`, complete runs are repeated with fresh random numbers until `budget`
evaluations are spent, and the best solution over all runs is returned.

`f(x)` returns either a number (unconstrained problem) or a tuple `(objective, violation)`
with `violation ≥ 0` the total constraint violation; [`constrained`](@ref) builds such a
function from inequality and equality constraints.  The box is always enforced: points are
clamped into it before `f` is called and the distance moved is added to the violation.

# Keyword arguments
- `optimizer = :cga`: `:cga` (compact GA, i.e. MCCGA), `:umda` (univariate marginal
  distribution algorithm) or `:ecga` (extended compact GA, learns groups of linked bits).
- `model = :ieee`: `:bits` (one probability per bit, as in the original MCCGA) or `:ieee`
  (the sign and exponent bits of each variable are modelled jointly as one categorical
  variable). The bit model is biased towards zero and towards numbers with few nonzero
  bits; it is better when the optimum is at the origin, the IEEE-aware model elsewhere.
- `handling = :eps`: how constraints are compared — `:rules` (Deb's feasibility rules),
  `:eps` (ε-level comparisons with a decreasing ε in the selection step, strict rules
  elsewhere; see [`EpsSchedule`](@ref)) or `:penalty` (static penalty `f + penalty * v`).
  Without constraints all three reduce to ordinary minimisation (apart from the box).
- `init = :uniform`: `:uniform` or `:feasible` (build the initial model from the feasible
  samples, or the least-violating fraction `init_keep` if too few are feasible; these
  samples are evaluated and counted).
- `popsize`: virtual population size `N` of the compact GA (step `1/N`; default 500) or
  population size of UMDA/eCGA (default 250).
- `localsearch = :hj_mads`: the local search of stage 3 — `:hj_mads` (Hooke–Jeeves, then
  MADS from its result; the best option in the experiments of the accompanying article),
  `:hj` (Hooke–Jeeves, coordinate directions, as in MCCGA), `:mads` (MADS-type poll with random orthonormal directions;
  better when the optimum lies on several active constraints not aligned with the axes),
  `:rosenbrock` (Rosenbrock's rotating coordinates), or `false` for none (`true` means
  `:hj_mads`).
- `hjstart = :both`: start the local search from the best solution (`:best`), from a
  solution sampled from the final model (`:sampled`, as in the original MCCGA) or from both
  (`:both`; the better result is kept).
- `budget = nothing`: total number of evaluations for restarts (see above).
- `maxsamples = 10_000`, `init_keep = 0.05`, `maxevals = 5_000_000` (budget of the EDA
  stage of one run), `hjmaxevals = 1_000_000` (budget of each local search), `penalty = 1e6`,
  `epsschedule = EpsSchedule()`, `tournamentsize = 4`, `maxgens = 1000`, `stall = 50`
  (UMDA/eCGA), `feastol = 1e-8`.
- `seed`: an integer for a reproducible run, or `rng` to pass a random number generator.

# Examples
```julia
using MCEDA

# unconstrained
r = mceda(x -> (x[1] - 3.14159)^2 + (x[2] - 2.71828)^2, [-10.0, -10.0], [10.0, 10.0]; seed = 1)
r.minimizer

# constrained: minimise x₁² + x₂² subject to x₁ + x₂ ≥ 5
fv = constrained(x -> x[1]^2 + x[2]^2; inequalities = x -> [5 - x[1] - x[2]])
r = mceda(fv, [-10.0, -10.0], [10.0, 10.0]; optimizer = :umda, seed = 1)
r.minimum, r.feasible
```
"""
function mceda(f, lower::AbstractVector{<:Real}, upper::AbstractVector{<:Real};
               optimizer::Symbol = :cga, model::Symbol = :ieee, handling::Symbol = :eps,
               init::Symbol = :uniform, popsize::Union{Nothing,Integer} = nothing,
               localsearch::Union{Bool,Symbol} = :hj_mads, hjstart::Symbol = :both,
               budget::Union{Nothing,Integer} = nothing,
               maxsamples::Integer = 10_000, init_keep::Real = 0.05,
               maxevals::Integer = 5_000_000, hjmaxevals::Integer = 1_000_000,
               penalty::Real = 1e6, epsschedule::EpsSchedule = EpsSchedule(),
               tournamentsize::Integer = 4, maxgens::Integer = 1000, stall::Integer = 50,
               feastol::Real = 1e-8, seed::Union{Nothing,Integer} = nothing,
               rng::AbstractRNG = seed === nothing ? Random.default_rng() : Xoshiro(seed))
    length(lower) == length(upper) || throw(DimensionMismatch("lower and upper differ in length"))
    all(lower .<= upper) || throw(ArgumentError("lower must not exceed upper"))
    optimizer in (:cga, :umda, :ecga) || throw(ArgumentError("optimizer must be :cga, :umda or :ecga"))
    model in (:bits, :ieee) || throw(ArgumentError("model must be :bits or :ieee"))
    handling in (:rules, :eps, :penalty) || throw(ArgumentError("handling must be :rules, :eps or :penalty"))
    init in (:uniform, :feasible) || throw(ArgumentError("init must be :uniform or :feasible"))
    hjstart in (:best, :sampled, :both) || throw(ArgumentError("hjstart must be :best, :sampled or :both"))
    ls = localsearch === true ? :hj_mads : localsearch === false ? :none : localsearch
    ls in (:none, LOCALSEARCH...) ||
        throw(ArgumentError("localsearch must be one of $(LOCALSEARCH), true or false"))
    budget === nothing || budget > 0 || throw(ArgumentError("budget must be positive"))
    lb = Float64.(collect(lower)); ub = Float64.(collect(upper))
    N = popsize === nothing ? DEFAULT_POPSIZE[optimizer] : Int(popsize)

    fb = boxed(f, lb, ub)
    fs = handling === :penalty ? penalised(fb, penalty) : fb
    eps = handling === :eps ? epsschedule : nothing
    common = (; maxsamples, init, init_keep, localsearch = ls, maxevals, hjmaxevals, eps,
              hjstart, model)
    run(g) = optimizer === :cga ? run_cga(g, lb, ub, rng; N, common...) :
             run_population(g, lb, ub, rng; n = N, linkage = optimizer === :ecga,
                            tournamentsize, maxgens, stall, common...)
    runs = 1
    if budget === nothing
        r = run(fs)
    else
        tr = BudgetTracker(fs, 0, Int(budget), (Inf, Inf), zeros(length(lb)))
        last = nothing; runs = 0
        try
            while true
                runs += 1
                last = run(tr)
            end
        catch e
            e isa BudgetSpent || rethrow()
        end
        nb = length(lb) * NBITS
        r = (x = tr.bestx, fit = tr.best, pre = (NaN, NaN), evals = tr.n,
             iterations = last === nothing ? 0 : last.iterations, reason = :budget,
             initialprobs = last === nothing ? fill(NaN, nb) : last.initialprobs,
             finalprobs = last === nothing ? fill(NaN, nb) : last.finalprobs,
             meangroup = last === nothing ? 1.0 : last.meangroup)
    end

    # report the objective and violation of the problem itself, not of the penalty
    final = fitness(fb(r.x))
    pre = handling === :penalty ? (NaN, NaN) : r.pre
    MCEDAResult(r.x, final[1], final[2], final[2] <= feastol, pre[1], pre[2], r.evals,
                r.iterations, runs, r.reason, r.initialprobs, r.finalprobs, r.meangroup,
                (; optimizer, model, handling, init, popsize = N, localsearch = ls, hjstart, budget))
end

"""
    mccga(f, lower, upper; popsize = 100, kwargs...) -> MCEDAResult

The machine-coded compact genetic algorithm (Satman & Akadal, 2020): [`mceda`](@ref) with
`optimizer = :cga`, the bit model, Deb's feasibility rules and Hooke–Jeeves.  Other keywords are passed
to `mceda`; `hjstart = :sampled` gives the local-search start of the original algorithm.
"""
mccga(f, lower, upper; popsize = 100, model = :bits, handling = :rules, localsearch = :hj, kwargs...) =
    mceda(f, lower, upper; optimizer = :cga, popsize, model, handling, localsearch, kwargs...)

"""
    mccga(; lower, upper, costfunction, popsize, maxsamples = 10000, constraintfunction = nothing)

Keyword form of version 0.1 of the package, kept for compatibility.
`constraintfunction(x)` returned a vector of deviations that are zero when feasible; their
absolute values are summed into the violation.  Prefer `mccga(f, lower, upper; ...)`.
"""
function mccga(; lower, upper, costfunction, popsize = 100, maxsamples = 10_000,
               constraintfunction = nothing, kwargs...)
    Base.depwarn("mccga(; lower, upper, costfunction, ...) is deprecated, use " *
                 "mccga(f, lower, upper; ...) or mceda(f, lower, upper; ...)", :mccga)
    f = constraintfunction === nothing ? costfunction :
        x -> (costfunction(x), sum(abs, constraintfunction(x); init = 0.0))
    mccga(f, lower, upper; popsize, maxsamples, kwargs...)
end
