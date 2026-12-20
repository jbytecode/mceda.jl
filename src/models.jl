# Probability models of the bit string used by the compact (CGA) optimiser.
#
# BitModel  — one probability per bit (the original MCCGA).
# IEEEModel — for each variable, the sign and the eight exponent bits form one categorical
#             variable with 512 values; the 23 mantissa bits keep one probability each.
#             All exponent bits of a number can change together (127 = 01111111 and
#             128 = 10000000 lie on the two sides of |x| = 2); a bit model fitted to both
#             then generates mixtures such as 00000000 (zero or subnormal numbers), which
#             the categorical model only produces if that exponent was seen.

uniform_point(lb, ub, rng) = map((l, u) -> l + rand(rng) * (u - l), lb, ub)

"""
Draw `maxsamples` uniform points.  `init = :uniform` keeps all of them without evaluating
them.  `init = :feasible` evaluates every point and keeps the feasible ones, or the
`ceil(init_keep * maxsamples)` least-violating points if too few are feasible.  Returns
(points, fitnesses or nothing, evaluations used, violations of all samples or nothing).
"""
function initial_samples(f, lb, ub, rng; maxsamples = 10_000, init = :uniform, init_keep = 0.05)
    pts = [uniform_point(lb, ub, rng) for _ in 1:maxsamples]
    init === :uniform && return (pts, nothing, 0, nothing)
    init === :feasible || throw(ArgumentError("init must be :uniform or :feasible"))
    fit = [fitness(f(x)) for x in pts]
    nkeep = ceil(Int, init_keep * maxsamples)
    feas = findall(t -> t[2] == 0.0, fit)
    keep = length(feas) >= nkeep ? feas : partialsortperm(map(t -> t[2], fit), 1:nkeep)
    (pts[keep], fit[keep], maxsamples, map(t -> t[2], fit))
end

function bitfreq(pts)
    ones_ = zeros(Int, NBITS * length(first(pts)))
    for pt in pts
        ones_ .+= bits(pt)
    end
    ones_ ./ length(pts)
end

struct BitModel
    p::Vector{Float64}
end

struct IEEEModel
    q::Matrix{Float64}        # NCAT × D: categorical probabilities of sign+exponent
    pm::Vector{Float64}       # NMANT*D mantissa bit probabilities
end

@inline secat(b, v) = (c = 0; @inbounds for k in 1:NSE; c = (c << 1) | b[(v-1)*NBITS+k]; end; c)

build_model(::Val{:bits}, pts) = BitModel(bitfreq(pts))
function build_model(::Val{:ieee}, pts)
    D = length(first(pts))
    q = zeros(NCAT, D); pm = zeros(NMANT * D)
    for pt in pts
        b = bits(pt)
        for v in 1:D
            q[secat(b, v)+1, v] += 1
            @inbounds for k in 1:NMANT
                pm[(v-1)*NMANT+k] += b[(v-1)*NBITS+NSE+k]
            end
        end
    end
    IEEEModel(q ./ length(pts), pm ./ length(pts))
end
build_model(::Val{M}, pts) where {M} = throw(ArgumentError("model must be :bits or :ieee, got :$M"))

sample(m::BitModel, rng) = Int8[rand(rng) < pj ? 1 : 0 for pj in m.p]
function sample(m::IEEEModel, rng)
    D = size(m.q, 2)
    b = Vector{Int8}(undef, NBITS * D)
    @inbounds for v in 1:D
        u = rand(rng); c = 0; acc = m.q[1, v]
        while acc < u && c < NCAT - 1
            c += 1; acc += m.q[c+1, v]
        end
        while m.q[c+1, v] == 0.0 && c > 0      # guard against rounding past the last mass
            c -= 1
        end
        for k in 1:NSE
            b[(v-1)*NBITS+k] = (c >> (NSE - k)) & 1
        end
        for k in 1:NMANT
            b[(v-1)*NBITS+NSE+k] = rand(rng) < m.pm[(v-1)*NMANT+k] ? 1 : 0
        end
    end
    b
end

function update!(m::BitModel, winner, loser, step)
    p = m.p
    @inbounds for j in eachindex(p)
        if winner[j] != loser[j]
            p[j] += winner[j] == 1 ? step : -step
            p[j] = clamp(p[j], 0.0, 1.0)
        end
    end
    m
end
function update!(m::IEEEModel, winner, loser, step)
    D = size(m.q, 2)
    @inbounds for v in 1:D
        cw = secat(winner, v); cl = secat(loser, v)
        if cw != cl                     # move mass from the loser's to the winner's category
            d = min(step, m.q[cl+1, v])
            m.q[cl+1, v] -= d; m.q[cw+1, v] += d
        end
        for k in 1:NMANT
            j = (v-1)*NBITS + NSE + k; jm = (v-1)*NMANT + k
            if winner[j] != loser[j]
                m.pm[jm] = clamp(m.pm[jm] + (winner[j] == 1 ? step : -step), 0.0, 1.0)
            end
        end
    end
    m
end

converged(m::BitModel, step) = all(q -> q <= step || q >= 1.0 - step, m.p)
converged(m::IEEEModel, step) =
    all(v -> maximum(@view m.q[:, v]) >= 1.0 - step, 1:size(m.q, 2)) &&
    all(q -> q <= step || q >= 1.0 - step, m.pm)

"""Bit probabilities of a model (for IEEEModel, the marginals of the sign+exponent bits)."""
probabilities(m::BitModel) = copy(m.p)
function probabilities(m::IEEEModel)
    D = size(m.q, 2)
    p = zeros(NBITS * D)
    for v in 1:D, c in 0:NCAT-1, k in 1:NSE
        ((c >> (NSE - k)) & 1) == 1 && (p[(v-1)*NBITS+k] += m.q[c+1, v])
    end
    for v in 1:D, k in 1:NMANT
        p[(v-1)*NBITS+NSE+k] = m.pm[(v-1)*NMANT+k]
    end
    p
end
