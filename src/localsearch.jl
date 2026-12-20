# Direction-adapting local searches (alternatives to Hooke–Jeeves) and the dispatcher.

"""
    rosenbrock_search(f, x0; startstep = 5.0, endstep = 1e-4, alpha = 3.0, beta = -0.5,
                      maxevals = 1_000_000)

Rosenbrock's (1960) rotating-coordinates method with Deb's feasibility rules.  Each
direction has its own step: a successful trial multiplies it by `alpha`, a failed one by
`beta` (reversing it).  A stage ends when every direction has had a success and a failure;
the directions are then rotated (Gram–Schmidt on the accumulated moves) so that the first
points along the total progress of the stage.  Stops when every |step| < `endstep` or the
budget is spent.  Returns the same named tuple as `hj`.
"""
function rosenbrock_search(f, x0::Vector{Float64}; startstep = 5.0, endstep = 1e-4,
                           alpha = 3.0, beta = -0.5, maxevals = 1_000_000, maxstages = 10_000)
    n = length(x0)
    evals = 0; capped = false
    fc(x) = (evals += 1; fitness(f(x)))
    x = copy(x0); fx = fc(x)
    d = Matrix{Float64}(I, n, n)                 # columns are the directions
    step = fill(startstep, n)
    for _ in 1:maxstages
        lam = zeros(n); succ = falses(n); fail = falses(n)
        while !(all(succ) && all(fail))
            for i in 1:n
                evals >= maxevals && (capped = true; break)
                xt = x .+ step[i] .* @view(d[:, i])
                ft = fc(xt)
                if better(ft, fx)
                    x, fx = xt, ft
                    lam[i] += step[i]; step[i] *= alpha; succ[i] = true
                else
                    step[i] *= beta; fail[i] = true
                end
            end
            (capped || maximum(abs, step) < endstep) && break
        end
        (capped || maximum(abs, step) < endstep) && break
        # rotate: A_i = sum_{j >= i} lam_j d_j, then Gram-Schmidt
        if count(!iszero, lam) >= 1
            A = similar(d)
            acc = zeros(n)
            for i in n:-1:1
                acc .+= lam[i] .* @view(d[:, i])
                A[:, i] = acc
            end
            newd = similar(d); ok = true
            for i in 1:n
                v = A[:, i]
                if norm(v) < 1e-12 * max(1.0, norm(acc))   # no progress along i: keep old direction
                    v = d[:, i]
                end
                for j in 1:i-1
                    v .-= dot(v, @view(newd[:, j])) .* @view(newd[:, j])
                end
                nv = norm(v)
                nv < 1e-12 && (ok = false; break)
                newd[:, i] = v ./ nv
            end
            ok && (d = newd)
        end
    end
    (par = x, fit = fx, evals = evals, capped = capped)
end

"""
    mads_search(f, x0, rng; startstep = 5.0, endstep = 1e-4, maxevals = 1_000_000)

Simplified MADS-type poll (after Audet & Dennis, 2006) with Deb's feasibility rules: in
every iteration the poll directions are ±q_i for a random orthonormal basis Q (a
Householder reflection of a random unit vector), polled opportunistically with step Δ.  A
success moves the point and doubles Δ (and tries a step twice as long in the same
direction), a failure multiplies Δ by `shrink` (0.8; halving stopped too early at corners
of the feasible region).  No mesh and no search step.  Stops when Δ < `endstep` or the budget is
spent.  Returns the same named tuple as `hj`.
"""
function mads_search(f, x0::Vector{Float64}, rng; startstep = 5.0, endstep = 1e-6,
                     maxevals = 1_000_000, maxstep = 1e6, shrink = 0.8)
    n = length(x0)
    evals = 0; capped = false
    fc(x) = (evals += 1; fitness(f(x)))
    x = copy(x0); fx = fc(x)
    delta = startstep
    while delta >= endstep
        u = randn(rng, n); u ./= norm(u)
        Q = Matrix{Float64}(I, n, n) .- 2 .* (u * u')
        moved = false
        for k in randperm(rng, 2n)
            evals >= maxevals && (capped = true; break)
            dir = (k <= n ? 1 : -1) .* @view(Q[:, (k - 1) % n + 1])
            xt = x .+ delta .* dir; ft = fc(xt)
            if better(ft, fx)
                x, fx = xt, ft; moved = true
                xs = x .+ (2delta) .* dir; fs = fc(xs)          # speculative longer step
                better(fs, fx) && ((x, fx) = (xs, fs))
                break
            end
        end
        capped && break
        delta = moved ? min(2delta, maxstep) : delta * shrink
    end
    (par = x, fit = fx, evals = evals, capped = capped)
end

const LOCALSEARCH = (:hj, :rosenbrock, :mads, :hj_mads)

"""Run local search `method` from `x0`; all methods share the result format of `hj`."""
function local_search(f, x0::Vector{Float64}, method::Symbol, rng; maxevals)
    method === :hj && return hj(f, x0; maxevals)
    method === :rosenbrock && return rosenbrock_search(f, x0; maxevals)
    method === :mads && return mads_search(f, x0, rng; maxevals)
    if method === :hj_mads                      # Hooke–Jeeves, then MADS from its result
        r1 = hj(f, x0; maxevals)
        r2 = mads_search(f, r1.par, rng; maxevals = max(1, maxevals - r1.evals))
        return (par = r2.par, fit = r2.fit, evals = r1.evals + r2.evals, capped = r1.capped || r2.capped)
    end
    throw(ArgumentError("localsearch must be one of $(LOCALSEARCH), true or false"))
end
