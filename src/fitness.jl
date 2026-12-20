# Every candidate is judged by a fitness tuple (objective, violation).  Comparisons use
# Deb's (2000) feasibility rules, optionally relaxed to ε-level comparisons
# (Takahama & Sakai, 2006) in the selection step.

"""Fitness tuple of a value returned by the objective: a number, or (objective, violation).
Non-finite objectives become `Inf`; violations are clipped at 0."""
@inline fitness(r::Real) = (isfinite(r) ? Float64(r) : Inf, 0.0)
@inline function fitness(r::Tuple)
    f = Float64(r[1]); v = Float64(r[2])
    (isfinite(f) ? f : Inf, isfinite(v) ? max(v, 0.0) : Inf)
end

"""
    better(a, b) -> Bool

Deb's feasibility rules for fitness tuples (objective, violation): a feasible point beats an
infeasible one, of two infeasible points the smaller violation wins, of two feasible points
the smaller objective wins.  Without constraints (violation 0) this is minimisation.
"""
@inline better(a::Tuple, b::Tuple) = a[2] < b[2] || (a[2] == b[2] && a[1] < b[1])

"""
    better(a, b, eps) -> Bool

ε-level comparison: if both violations are at most `eps`, or equal, the smaller objective
wins; otherwise the smaller violation wins.  `eps = 0` gives the feasibility rules.
"""
@inline better(a::Tuple, b::Tuple, eps::Float64) =
    ((a[2] <= eps && b[2] <= eps) || a[2] == b[2]) ? a[1] < b[1] : a[2] < b[2]

"""
    EpsSchedule(; theta = 0.2, Tc = 20_000, cp = 5.0)

Decreasing tolerance for ε-level selection (Takahama & Sakai, 2006).  The initial level
ε₀ is the `theta` quantile of the violations of uniformly drawn points; after `t`
evaluations the level is `ε₀ (1 - t/Tc)^cp` for `t < Tc` and 0 afterwards.  The level is
used in the selection step only; the best-so-far record and the local search always use
the strict feasibility rules.
"""
Base.@kwdef struct EpsSchedule
    theta::Float64 = 0.2
    Tc::Int = 20_000
    cp::Float64 = 5.0
end
eps0(s::EpsSchedule, viols) = quantile(collect(viols), s.theta)
eps0(::Nothing, viols) = 0.0
epsat(s::EpsSchedule, e0, t) = t >= s.Tc ? 0.0 : e0 * (1 - t / s.Tc)^s.cp
epsat(::Nothing, e0, t) = 0.0

"""
    constrained(f; inequalities = x -> Float64[], equalities = x -> Float64[], eqtol = 1e-4)

Wrap an objective `f(x)` and constraint functions into a function returning
`(f(x), v(x))`, the form [`mceda`](@ref) uses for constrained problems.  `inequalities(x)`
returns a vector of values `g_i(x)` that are feasible when `≤ 0`; `equalities(x)` returns
values `h_j(x)` that are feasible when `|h_j(x)| ≤ eqtol`.  The total violation is

    v(x) = Σ max(0, g_i(x)) + Σ max(0, |h_j(x)| - eqtol).

```julia
# minimise x₁² + x₂² subject to x₁ + x₂ ≥ 5
fv = constrained(x -> x[1]^2 + x[2]^2; inequalities = x -> [5 - x[1] - x[2]])
fv([2.5, 2.5])      # (12.5, 0.0)
```
"""
function constrained(f; inequalities = x -> Float64[], equalities = x -> Float64[],
                     eqtol::Real = 1e-4)
    function fv(x)
        v = 0.0
        for g in inequalities(x)
            v += max(0.0, g)
        end
        for h in equalities(x)
            v += max(0.0, abs(h) - eqtol)
        end
        (f(x), v)
    end
    fv
end

"""Clamp points into the box before evaluating `f`; the distance moved is added to the
violation, so the feasibility rules drive the search back into the box."""
function boxed(f, lb, ub)
    function fb(x)
        xc = clamp.(x, lb, ub)
        r = fitness(f(xc))
        (r[1], r[2] + sum(abs.(x .- xc)))
    end
    fb
end

"""Static penalty: the objective becomes f + rho * v and the violation 0."""
penalised(f, rho) = x -> (r = fitness(f(x)); (r[1] + rho * r[2], 0.0))
