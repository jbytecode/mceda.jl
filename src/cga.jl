# Compact optimiser: the machine-coded compact genetic algorithm (Satman & Akadal, 2020)
# with a bit or IEEE-aware probability model.

function run_cga(f, lb, ub, rng; N, maxsamples, init, init_keep, localsearch, maxevals,
                 hjmaxevals, eps, hjstart, model)
    D = length(lb)
    mutation = 1 / N
    F(x) = fitness(f(x))

    # stage 1: initial model from the encoded uniform (or feasible) samples
    pts, pfit, evals, allv = initial_samples(f, lb, ub, rng; maxsamples, init, init_keep)
    p = build_model(Val(model), pts)
    initialprobs = probabilities(p)
    bestfit, bestx = (Inf, Inf), zeros(D)
    if pfit !== nothing                       # evaluated samples are candidates too
        for i in eachindex(pts)
            better(pfit[i], bestfit) && ((bestfit, bestx) = (pfit[i], copy(pts[i])))
        end
    end

    # N uniform points are evaluated before the CGA starts (as in the reference
    # implementation); they also fill the ring buffer of recent winners
    width = ub .- lb
    bufx = Vector{Vector{Float64}}(undef, N)
    buff = Vector{Tuple{Float64,Float64}}(undef, N)
    for i in 1:N
        bufx[i] = lb .+ width .* rand(rng, D)
        buff[i] = F(bufx[i]); evals += 1
        better(buff[i], bestfit) && ((bestfit, bestx) = (buff[i], copy(bufx[i])))
    end
    allequal_f() = all(==(buff[1]), buff)
    # ε0 from uniform points only (the kept feasible samples would give ε0 ≈ 0)
    e0 = eps0(eps, allv === nothing ? [t[2] for t in buff] : vcat(allv, [t[2] for t in buff]))
    iteration = 1
    reason = :none
    if evals >= maxevals
        reason = :evaluations
    elseif allequal_f()
        reason = :stagnation
    end

    # stage 2: pairwise tournaments
    while reason === :none
        iteration += 1
        ch1 = sample(p, rng); ch2 = sample(p, rng)
        x1 = floats(ch1); f1 = F(x1)
        x2 = floats(ch2); f2 = F(x2)
        evals += 2
        if better(f2, f1, epsat(eps, e0, evals))
            winner, loser, xw, fw = ch2, ch1, x2, f2
        else
            winner, loser, xw, fw = ch1, ch2, x1, f1
        end
        k = 1 + iteration % N
        bufx[k] = xw; buff[k] = fw
        better(fw, bestfit) && ((bestfit, bestx) = (fw, xw))
        update!(p, winner, loser, mutation)
        if evals >= maxevals
            reason = :evaluations
        elseif allequal_f()
            reason = :stagnation
        elseif converged(p, mutation)
            reason = :converged
        end
    end
    pre = bestfit

    # stage 3: local search from the best solution, a string sampled from the final model,
    # or both
    if localsearch !== :none && reason !== :evaluations
        starts = hjstart === :best ? [copy(bestx)] :
                 hjstart === :sampled ? [floats(sample(p, rng))] :
                 [copy(bestx), floats(sample(p, rng))]
        for x0 in starts
            r = local_search(f, x0, localsearch, rng; maxevals = hjmaxevals)
            evals += r.evals
            better(r.fit, bestfit) && ((bestfit, bestx) = (r.fit, r.par))
        end
    end
    (x = bestx, fit = bestfit, pre = pre, evals = evals, iterations = iteration,
     reason = reason, initialprobs = initialprobs, finalprobs = probabilities(p),
     meangroup = 1.0)
end
