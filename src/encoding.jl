const NBITS = 32               # bits per variable (IEEE-754 single precision)
const NSE = 9                  # sign + exponent bits
const NMANT = NBITS - NSE      # mantissa bits
const NCAT = 1 << NSE          # categories of the sign+exponent block

"""
    bits(x::Real) -> Vector{Int8}
    bits(x::AbstractVector) -> Vector{Int8}

The 32 bits of `Float32(x)`, most significant (sign) bit first.  For a vector, the bit
strings of its elements are concatenated.

```julia
julia> bits(1.0)[1:9]          # sign and exponent of 1.0f0
9-element Vector{Int8}: 0 0 1 1 1 1 1 1 1
```
"""
function bits(x::Real)::Vector{Int8}
    u = reinterpret(Int32, Float32(x))
    Int8[(u >> i) & 1 for i in 31:-1:0]
end
bits(xs::AbstractVector) = reduce(vcat, (bits(x) for x in xs); init = Int8[])

"""
    floats(b::AbstractVector{<:Integer}) -> Vector{Float64}

Decode consecutive 32-bit blocks of `b` (as produced by [`bits`](@ref)) into numbers.
Decoding is a reinterpretation of the bits; no scaling is involved.
"""
function floats(b::AbstractVector{<:Integer})::Vector{Float64}
    D = length(b) ÷ NBITS
    x = Vector{Float64}(undef, D)
    @inbounds for v in 1:D
        u = UInt32(0)
        for k in 1:NBITS
            u = (u << 1) | UInt32(b[(v-1)*NBITS+k])
        end
        x[v] = Float64(reinterpret(Float32, u))
    end
    x
end

"""Decode row `row` of a population bit matrix into `x` (in place)."""
@inline function decode!(x::Vector{Float64}, pop::BitMatrix, row::Int)
    @inbounds for v in eachindex(x)
        u = UInt32(0)
        base = (v - 1) * NBITS
        for b in 1:NBITS
            u = (u << 1) | UInt32(pop[row, base+b])
        end
        x[v] = Float64(reinterpret(Float32, u))
    end
    x
end
