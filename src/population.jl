# Population-based optimisers: the univariate marginal distribution algorithm (UMDA;
# Mühlenbein & Paaß, 1996) and the extended compact GA (eCGA; Harik, Lobo & Sastry, 2006),
# both on IEEE-754 bit strings.  eCGA learns a marginal product model by greedy
# minimisation of a minimum-description-length score; UMDA treats every bit alone.  With
# the IEEE-aware model the sign and exponent bits of each variable form a fixed group.

# ---------------------------------------------------------------- entropy helpers
@inline plogp(c, n) = c == 0 ? 0.0 : -(c / n) * log2(c / n)

# entropy (bits) of a column-key vector; keys < 2^k
function key_entropy!(cnt::Vector{Int}, keys::Vector{UInt32}, k::Int)
    n = length(keys)
    if k <= 12
        m = 1 << k
        @inbounds for i in 1:m
            cnt[i] = 0
        end
        @inbounds for key in keys
            cnt[key+1] += 1
        end
        h = 0.0
        @inbounds for i in 1:m
            h += plogp(cnt[i], n)
        end
        return h
    else
        s = sort(keys)
        h = 0.0
        run = 1
        @inbounds for i in 2:n
            if s[i] == s[i-1]
                run += 1
            else
                h += plogp(run, n)
                run = 1
            end
        end
        return h + plogp(run, n)
    end
end

mutable struct Group
    bits::Vector{Int}
    keys::Vector{UInt32}
    H::Float64
end

merged_keys(a::Group, b::Group) = (a.keys .<< length(b.bits)) .| b.keys

"""
    build_mpm(sel) -> Vector{Vector{Int}}

Greedy MDL search for a marginal product model over the columns of the
selected population `sel` (n × l BitMatrix).  Combined complexity
    CC = log2(n+1) Σ(2^|g| - 1)  +  n Σ H(g).
Groups whose merge does not decrease CC are kept apart; converged bits
(entropy 0) are never merged; groups are capped at floor(log2 n) bits.
"""
function build_mpm(sel::BitMatrix)
    n, l = size(sel)
    pen = log2(n + 1)
    kmax = max(1, floor(Int, log2(n)))
    cnt = zeros(Int, 1 << 12)

    groups = Vector{Group}(undef, l)
    cols = [sel[:, j] for j in 1:l]            # BitVectors for fast popcount
    ones_ = [count(cols[j]) for j in 1:l]
    for j in 1:l
        p = ones_[j]
        groups[j] = Group([j], UInt32.(cols[j]), plogp(p, n) + plogp(n - p, n))
    end
    active = trues(l)
    live = [j for j in 1:l if groups[j].H > 0]  # only non-converged bits can gain

    delta = fill(Inf, l, l)
    # singleton pairs: joint counts from popcounts
    @inbounds for ai in 1:length(live), bi in ai+1:length(live)
        a, b = live[ai], live[bi]
        n11 = count(cols[a] .& cols[b])
        n10 = ones_[a] - n11
        n01 = ones_[b] - n11
        n00 = n - n11 - n10 - n01
        hab = plogp(n11, n) + plogp(n10, n) + plogp(n01, n) + plogp(n00, n)
        d = pen * (3 - 1 - 1) + n * (hab - groups[a].H - groups[b].H)
        delta[a, b] = d
        delta[b, a] = d
    end
    for j in 1:l
        groups[j].H == 0 && (active[j] = true)   # converged: active but never merged
    end
    livemask = falses(l)
    livemask[live] .= true

    while true
        best = 0.0
        bi = bj = 0
        @inbounds for i in 1:l
            livemask[i] || continue
            for j in i+1:l
                livemask[j] || continue
                d = delta[i, j]
                if d < best
                    best = d; bi = i; bj = j
                end
            end
        end
        bi == 0 && break
        a, b = groups[bi], groups[bj]
        k = length(a.bits) + length(b.bits)
        keys = merged_keys(a, b)
        groups[bi] = Group(vcat(a.bits, b.bits), keys, key_entropy!(cnt, keys, k))
        livemask[bj] = false
        active[bj] = false
        delta[bj, :] .= Inf
        delta[:, bj] .= Inf
        g = groups[bi]
        @inbounds for j in 1:l
            (livemask[j] && j != bi) || continue
            h = groups[j]
            kk = k + length(h.bits)
            if kk > kmax
                d = Inf
            else
                mk = merged_keys(g, h)
                hab = key_entropy!(cnt, mk, kk)
                d = pen * ((2^kk - 1) - (2^k - 1) - (2^length(h.bits) - 1)) + n * (hab - g.H - h.H)
            end
            delta[bi, j] = d
            delta[j, bi] = d
        end
    end
    [groups[j].bits for j in 1:l if active[j]]
end

# ---------------------------------------------------------------- model structure
"""
    model_groups(sel, D, linkage, model)

Linkage groups for resampling.  model = :bits: every bit alone (UMDA) or a learned MPM
(eCGA).  model = :ieee: the sign and exponent bits of each variable form one fixed group
(sampled jointly from the selected strings, i.e. a categorical distribution); the mantissa
bits are single (UMDA) or grouped by the MPM search restricted to the mantissa bits (eCGA).
"""
function model_groups(sel::BitMatrix, D::Int, linkage::Bool, model::Symbol)
    l = NBITS * D
    model === :bits && return linkage ? build_mpm(sel) : [[j] for j in 1:l]
    model === :ieee || throw(ArgumentError("model must be :bits or :ieee"))
    fixed = [collect((v-1)*NBITS+1:(v-1)*NBITS+NSE) for v in 1:D]
    mant = [j for v in 1:D for j in (v-1)*NBITS+NSE+1:v*NBITS]
    mg = linkage ? [mant[g] for g in build_mpm(sel[:, mant])] : [[j] for j in mant]
    vcat(fixed, mg)
end

# ---------------------------------------------------------------- main loop
function tournament!(sel::BitMatrix, pop::BitMatrix, fit::Vector{Tuple{Float64,Float64}}, s::Int, rng,
                     eps::Float64 = 0.0)
    n = size(pop, 1)
    k = 0
    while k < n
        perm = randperm(rng, n)                 # tournament without replacement
        for t in 1:s:n-s+1
            k >= n && break
            cand = @view perm[t:t+s-1]
            w = cand[1]
            for c in cand
                better(fit[c], fit[w], eps) && (w = c)
            end
            k += 1
            sel[k, :] = @view pop[w, :]
        end
    end
    sel
end

function sample_mpm!(pop::BitMatrix, sel::BitMatrix, groups, rng)
    n = size(pop, 1)
    @inbounds for g in groups, i in 1:n
        r = rand(rng, 1:n)
        for j in g
            pop[i, j] = sel[r, j]
        end
    end
    pop
end

function run_population(f, lb, ub, rng; n, linkage, maxsamples, init, init_keep,
                        localsearch, maxevals, hjmaxevals, eps, hjstart, model,
                        tournamentsize = 4, maxgens = 1000, stall = 50)
    D = length(lb)
    l = NBITS * D
    s = tournamentsize
    evals = Ref(0)
    fc = x -> (evals[] += 1; fitness(f(x)))
    bestf, bestx = (Inf, Inf), zeros(D)

    # stage 1: the first population is made of encoded uniform (or feasible) samples
    pop = BitMatrix(undef, n, l)
    e0u = nothing
    if init === :uniform
        @inbounds for i in 1:n
            pt = [lb[v] + rand(rng) * (ub[v] - lb[v]) for v in 1:D]
            pop[i, :] = bits(pt)
        end
    else
        pts, pfit, used, allv = initial_samples(f, lb, ub, rng; maxsamples, init, init_keep)
        e0u = allv
        evals[] += used
        for i in eachindex(pts)
            better(pfit[i], bestf) && ((bestf, bestx) = (pfit[i], copy(pts[i])))
        end
        idx = length(pts) >= n ? randperm(rng, length(pts))[1:n] : rand(rng, 1:length(pts), n)
        for (i, k) in enumerate(idx)
            pop[i, :] = bits(pts[k])
        end
    end
    initialprobs = vec(mean(pop; dims = 1))
    sel = similar(pop)
    fit = Vector{Tuple{Float64,Float64}}(undef, n)
    x = zeros(D)
    gen = 0
    since = 0
    gsizes = Float64[]
    e0 = 0.0
    reason = :none
    while true
        for i in 1:n
            decode!(x, pop, i)
            fit[i] = fc(x)
            if better(fit[i], bestf)
                bestf = fit[i]; bestx .= x; since = 0
            end
        end
        gen += 1
        since += 1
        gen == 1 && (e0 = eps0(eps, e0u === nothing ? [t[2] for t in fit] : e0u))
        conv = all(j -> (c = count(@view pop[:, j]); c == 0 || c == n), 1:l)
        if conv
            reason = :converged
        elseif gen >= maxgens
            reason = :generations
        elseif evals[] + n > maxevals
            reason = :evaluations
        elseif since > stall
            reason = :stagnation
        end
        reason === :none || break
        tournament!(sel, pop, fit, s, rng, epsat(eps, e0, evals[]))
        groups = model_groups(sel, D, linkage, model)
        push!(gsizes, mean(length.(groups)))
        sample_mpm!(pop, sel, groups, rng)
    end
    pre = bestf
    if localsearch !== :none && isfinite(bestf[1])
        rnd() = decode!(zeros(D), pop, rand(rng, 1:n))
        starts = hjstart === :best ? [copy(bestx)] : hjstart === :sampled ? [rnd()] : [copy(bestx), rnd()]
        for x0 in starts
            r = local_search(fc, x0, localsearch, rng; maxevals = hjmaxevals)
            better(r.fit, bestf) && ((bestf, bestx) = (r.fit, copy(r.par)))
        end
    end
    (x = bestx, fit = bestf, pre = pre, evals = evals[], iterations = gen, reason = reason,
     initialprobs = initialprobs, finalprobs = vec(mean(pop; dims = 1)),
     meangroup = isempty(gsizes) ? 1.0 : mean(gsizes))
end
