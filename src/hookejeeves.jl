function exploratory_search(f, base::Vector{Float64}, step::Float64)
    x = copy(base)
    fx = f(x)
    for i in eachindex(x)
        xl = copy(x); xl[i] -= step
        fl = f(xl)
        if better(fl, fx)
            x, fx = xl, fl
            continue
        end
        xr = copy(x); xr[i] += step
        fr = f(xr)
        if better(fr, fx)
            x, fx = xr, fr
        end
    end
    x, fx
end

"""
    hookejeeves(f, x0; startstep = 5.0, endstep = 1e-4, maxiter = 1000, maxevals = 1_000_000)

Hooke–Jeeves pattern search (Hooke & Jeeves, 1961) starting from `x0`.  `f` returns a
number or a tuple `(objective, violation)`; points are compared by Deb's feasibility rules,
so from a feasible start the search never accepts an infeasible point, and from an
infeasible start it first reduces the violation.  The step is halved when no exploratory
move improves and the search stops when it falls below `endstep`, after `maxiter`
iterations or after `maxevals` calls of `f`.

Returns a named tuple `(x, minimum, violation, evaluations, capped)`; `capped` tells
whether the evaluation budget ended the search.
"""
function hookejeeves(f, x0::AbstractVector{<:Real}; startstep = 5.0, endstep = 1e-4,
                     maxiter = 1000, maxevals = 1_000_000)
    r = hj(f, Float64.(x0); startstep, endstep, maxiter, maxevals)
    (x = r.par, minimum = r.fit[1], violation = r.fit[2], evaluations = r.evals, capped = r.capped)
end

function hj(f, x0::Vector{Float64}; maxiter = 1000, startstep = 5.0, endstep = 1e-4,
            maxevals = 1_000_000)
    n = Ref(0)
    capped = Ref(false)
    fc = x -> (n[] += 1; fitness(f(x)))
    out() = n[] >= maxevals && (capped[] = true)
    step = startstep
    base = copy(x0)
    fbase = fc(base)
    iter = 0
    while iter < maxiter
        out() && break
        xnew, fnew = exploratory_search(fc, base, step)
        if better(fnew, fbase)
            while true
                out() && break
                xpattern = xnew .+ (xnew .- base)
                xtrial, ftrial = exploratory_search(fc, xpattern, step)
                base, fbase = xnew, fnew
                if better(ftrial, fnew)
                    xnew, fnew = xtrial, ftrial
                else
                    break
                end
            end
        else
            step /= 2
        end
        step < endstep && break
        iter += 1
    end
    (par = base, fit = fbase, evals = n[], capped = capped[])
end
