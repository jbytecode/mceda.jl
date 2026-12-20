using MCEDA
using Random
using Test

sphere(x) = sum(abs2, x)
shifted(x) = (x[1] - 3.14159)^2 + (x[2] - 2.71828)^2

@testset "MCEDA" begin
    @testset "encoding" begin
        @test length(bits(1.0)) == 32
        @test bits(1.0)[1:9] == Int8[0, 0, 1, 1, 1, 1, 1, 1, 1]
        @test bits(-2.0)[1] == 1
        x = [3.5, -0.25, 1e-3, 123.0]
        @test floats(bits(x)) == Float64.(Float32.(x))
        @test floats(zeros(Int8, 32)) == [0.0]
    end

    @testset "comparisons and constraints" begin
        @test MCEDA.better((1.0, 0.0), (0.0, 0.1))          # feasible beats infeasible
        @test MCEDA.better((5.0, 0.1), (0.0, 0.2))          # smaller violation wins
        @test MCEDA.better((1.0, 0.0), (2.0, 0.0))          # smaller objective wins
        @test MCEDA.better((1.0, 0.05), (2.0, 0.0), 0.1)    # within ε: objective decides
        @test MCEDA.fitness(NaN) == (Inf, 0.0)
        fv = constrained(x -> x[1] + x[2]; inequalities = x -> [1 - x[1]],
                         equalities = x -> [x[2] - 2], eqtol = 1e-4)
        @test fv([1.0, 2.0]) == (3.0, 0.0)
        @test fv([0.0, 2.5])[2] ≈ 1.0 + 0.5 - 1e-4
        fb = MCEDA.boxed(x -> sum(x), [0.0], [1.0])
        @test fb([2.0]) == (1.0, 1.0)
        s = EpsSchedule(theta = 0.5, Tc = 100, cp = 1.0)
        @test MCEDA.epsat(s, 2.0, 50) == 1.0
        @test MCEDA.epsat(s, 2.0, 100) == 0.0
    end

    @testset "Hooke-Jeeves" begin
        r = hookejeeves(shifted, [0.0, 0.0])
        @test r.minimum < 1e-6
        @test !r.capped
        fv = constrained(sphere; inequalities = x -> [5 - x[1] - x[2]])
        r = hookejeeves(fv, [4.0, 4.0])                     # feasible start stays feasible
        @test r.violation == 0.0
        @test r.minimum < 32.0                              # improves on the start (f = 32)
        @test hookejeeves(sphere, [3.0, 3.0]; maxevals = 10).capped
    end

    lb, ub = [-10.0, -10.0], [10.0, 10.0]
    @testset "unconstrained, $opt, $model" for opt in (:cga, :umda, :ecga), model in (:bits, :ieee)
        r = mceda(shifted, lb, ub; optimizer = opt, model = model, seed = 1)
        @test r.feasible
        @test r.minimum < 1e-4
        @test all(lb .<= r.minimizer .<= ub)
        @test r.evaluations > 0
        @test r.stopreason in (:converged, :stagnation, :generations, :evaluations)
        @test length(r.initial_probabilities) == 64
    end

    @testset "constrained, $handling, $init" for handling in (:rules, :eps, :penalty), init in (:uniform, :feasible)
        fv = constrained(sphere; inequalities = x -> [5 - x[1] - x[2]])
        r = mceda(fv, lb, ub; handling = handling, init = init, seed = 3)
        @test r.feasible
        @test abs(r.minimum - 12.5) < 0.05
    end

    @testset "options" begin
        a = mceda(sphere, lb, ub; seed = 7)
        b = mceda(sphere, lb, ub; seed = 7)
        @test a.minimizer == b.minimizer && a.evaluations == b.evaluations
        c = mceda(sphere, lb, ub; seed = 7, localsearch = false)
        @test c.minimum == c.minimum_before_localsearch
        d = mceda(sphere, lb, ub; seed = 7, maxevals = 2_000)
        @test d.stopreason == :evaluations
        for hs in (:best, :sampled, :both)
            @test mceda(shifted, lb, ub; seed = 2, hjstart = hs).minimum < 1e-4
        end
        @test_throws ArgumentError mceda(sphere, lb, ub; optimizer = :boa)
        @test_throws ArgumentError mceda(sphere, lb, ub; model = :gauss)
        @test_throws ArgumentError mceda(sphere, ub, lb)
        @test_throws DimensionMismatch mceda(sphere, [0.0], [1.0, 2.0])
    end

    @testset "local search $ls" for ls in (:hj, :mads, :hj_mads, :rosenbrock)
        r = mceda(shifted, lb, ub; localsearch = ls, seed = 4)
        @test r.minimum < 1e-4
        fv = constrained(sphere; inequalities = x -> [5 - x[1] - x[2]])
        r = mceda(fv, lb, ub; localsearch = ls, seed = 4)
        @test r.feasible && abs(r.minimum - 12.5) < 0.05
    end

    @testset "budget and restarts" begin
        fv = constrained(sphere; inequalities = x -> [5 - x[1] - x[2]])
        r = mceda(fv, lb, ub; optimizer = :umda, localsearch = :mads, budget = 60_000, seed = 1)
        @test r.evaluations == 60_000
        @test r.runs > 1 && r.stopreason == :budget
        @test r.feasible && abs(r.minimum - 12.5) < 1e-3
        r = mceda(sphere, lb, ub; budget = 500, seed = 1)       # interrupted in the first run
        @test r.evaluations == 500 && r.runs == 1
        @test_throws ArgumentError mceda(sphere, lb, ub; budget = 0)
        @test_throws ArgumentError mceda(sphere, lb, ub; localsearch = :nelder)
        @test mceda(sphere, lb, ub; localsearch = false, seed = 1).options.localsearch == :none
    end

    @testset "mccga" begin
        r = mccga(shifted, lb, ub; seed = 1)
        @test r.options.optimizer == :cga && r.options.model == :bits && r.options.popsize == 100
        @test r.minimum < 1e-4
        r = @test_deprecated mccga(lower = lb, upper = ub, costfunction = shifted, popsize = 100)
        @test r.minimum < 1e-4
        r = @test_deprecated mccga(lower = lb, upper = ub, costfunction = sphere, popsize = 100,
                                   constraintfunction = x -> [min(0.0, x[1] + x[2] - 5)])
        @test r.feasible
    end
end
