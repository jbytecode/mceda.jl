"""
    MCEDA

Machine-coded estimation of distribution algorithms for real-valued, box-constrained and
generally constrained optimisation.  Decision variables are encoded as their IEEE-754
single-precision bit strings, so no discretisation, precision parameter or decoding range
is needed.  See [`mceda`](@ref) for the main entry point and [`mccga`](@ref) for the
original machine-coded compact genetic algorithm.
"""
module MCEDA

using Random
using Statistics
using LinearAlgebra

export mceda, mccga, MCEDAResult
export constrained, EpsSchedule
export hookejeeves
export bits, floats

include("encoding.jl")
include("fitness.jl")
include("models.jl")
include("hookejeeves.jl")
include("localsearch.jl")
include("cga.jl")
include("population.jl")
include("api.jl")

end # module
