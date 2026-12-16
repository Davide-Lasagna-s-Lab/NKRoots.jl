# trust=:dennis against a dense implementation of Algorithm A6.4.5 of Dennis and Schnabel (1996),
# written apart from NKRoots: the exact hookstep of each radius by the SVD of the Jacobian, the test
# of acceptance f(x + s) ≤ f(x) + 1e-4 gᵀs with f = ‖F‖²/2 and g = Jᵀ F, the quadratic fit of a
# rejected trial within a tenth and a half of the radius, the doubling within a Newton step while the
# model predicts the fall to a tenth, the return to the trial before a doubled one that is not lower,
# and the radius of the next Newton step from the ratio of the falls. In two unknowns the Krylov
# space is the whole space, its model is exact, and the two searches must take the same steps.
#
# The problem is a narrow curved valley whose floor holds a root and, beyond a hump, a local minimum
# of ‖F‖ where F ≠ 0 (a ghost): F(z) = (z₂ - z₁², ε g(z₁)) with g(x) = x ((x - 3/2)² + 5/12) and
# ε = 1e-2. Towards the root the search crawls along the floor; towards the minimum it stops there.
#
# Where no dense algorithm applies, the rules are checked in the trace of searches of up to fifty
# unknowns, with Krylov spaces cut by their tolerance, a preconditioner with either bound, small and
# large first radii and caps of the radius; and the test of acceptance at its threshold on arctan in one
# unknown.

# ---- the problem ----
const DS_EPS = 1e-2

ds_g(x)  = x * ((x - 3/2)^2 + 5/12)
ds_g′(x) = (x - 3/2)^2 + 5/12 + 2x * (x - 3/2)

function ds_valley!(out, z)
    out[1] = z[2] - z[1]^2
    out[2] = DS_EPS * ds_g(z[1])

    return out
end

ds_jac(z) = [-2z[1] 1.0; DS_EPS*ds_g′(z[1]) 0.0]


# ---- the exact hookstep of radius Δ, s(μ) = -(JᵀJ + μ I)⁻¹ Jᵀ F, with μ = 0 when the Newton step is
#      no longer than Δ and otherwise the μ of ‖s(μ)‖ = Δ by bisection; the step and whether it is
#      the Newton step ----
function ds_hook(J, F, Δ)
    U, σ, V = svd(J)
    c       = U' * F
    step(μ) = -(V * (σ ./ (σ.^2 .+ μ) .* c))

    norm(step(0.0)) <= Δ &&
        return step(0.0), true

    lo = 0.0
    hi = norm(J' * F) / Δ
    for _ in 1:200
        mid = (lo + hi) / 2
        norm(step(mid)) > Δ ? (lo = mid) : (hi = mid)
    end

    return step(hi), false
end


# ---- Algorithm A6.4.5, a Newton step at a time, from the radius Δ; the residual norms of the points,
#      and the number of trials of each Newton step ----
function ds_search(z₀; Δ, Δmax, tol, maxiter)
    z     = copy(z₀)
    res   = [norm(ds_valley!(zeros(2), z))]
    tried = Int[]

    for _ in 1:maxiter
        res[end] < tol &&
            break

        # ---- the model at z ----
        F  = ds_valley!(zeros(2), z)
        J  = ds_jac(z)
        f  = norm(F)^2 / 2
        g  = J' * F
        ℓN = norm(J \ F)

        # ---- the trials of this Newton step; retcode as in A6.4.5: 4 at the start, 2 after a rejected
        #      trial, 3 after a doubling, 0 when a trial is kept ----
        s, newton = ds_hook(J, F, Δ)
        newton && (Δ = min(Δ, ℓN))
        retcode   = 4
        zprev     = z
        fprev     = Inf
        znew      = z
        push!(tried, 0)
        while true
            tried[end] += 1
            znew        = z .+ s
            fnew        = norm(ds_valley!(zeros(2), znew))^2 / 2
            Δf    = fnew - f
            slope = dot(g, s)

            if retcode == 3 && (fnew >= fprev || Δf > 1e-4 * slope)
                # the doubled trial is not lower, or not accepted: the trial before, half the radius (9a)
                znew = zprev
                Δ    = Δ / 2
                break
            elseif Δf > 1e-4 * slope
                # rejected: the quadratic fit within a tenth and a half of the radius (9b)
                retcode   = 2
                Δ         = clamp(-slope * norm(s) / (2 * (Δf - slope)), Δ / 10, Δ / 2)
                s, newton = ds_hook(J, F, Δ)
                newton && (Δ = min(Δ, ℓN))
            else
                # accepted: double within this Newton step while the model predicts well, or keep it (9c)
                Δfpred = slope + norm(J * s)^2 / 2
                if retcode != 2 && (abs(Δfpred - Δf) <= abs(Δf) / 10 || Δf <= slope) && !newton && Δ <= 0.99 * Δmax
                    retcode   = 3
                    zprev     = znew
                    fprev     = fnew
                    Δ         = min(2Δ, Δmax)
                    s, newton = ds_hook(J, F, Δ)
                    newton && (Δ = min(Δ, ℓN))
                else
                    Δ = Δf >= Δfpred / 10    ? Δ / 2 :
                        Δf <= 3 * Δfpred / 4 ? min(2Δ, Δmax) :
                                               Δ
                    break
                end
            end
        end

        z = znew
        push!(res, norm(ds_valley!(zeros(2), z)))
    end

    return (res = res, tried = tried)
end


# ---- the problems of the rules, of up to fifty unknowns: two equations in two unknowns; arctan from far,
#      whose GMRES step overshoots; the Rosenbrock function; the Broyden tridiagonal function; the Bratu
#      problem by second differences on 30 points, with their matrix as preconditioner ----
ds_two!(out, x)        = (out[1] = x[1]^2 + x[2]^2 - 2; out[2] = exp(x[1] - 1) + x[2]^3 - 2; out)
ds_arctan!(out, x)     = (out .= atan.(x); out)
ds_rosenbrock!(out, x) = (out[1] = 10*(x[2] - x[1]^2); out[2] = 1 - x[1]; out)

function ds_broyden!(out, x)
    n = length(x)
    for i in 1:n
        out[i] = (3 - 2x[i])*x[i] + 1 - (i > 1 ? x[i - 1] : 0.0) - 2*(i < n ? x[i + 1] : 0.0)
    end

    return out
end

const DS_N = 30
const DS_H = 1/(DS_N + 1)
const DS_A = Tridiagonal(fill(1/DS_H^2, DS_N - 1), fill(-2/DS_H^2, DS_N), fill(1/DS_H^2, DS_N - 1))

ds_bratu!(out, u) = (mul!(out, DS_A, u); out .+= exp.(u); out)


# ---- the rules of A6.4.5 in a search of trust=:dennis from the radius Δ, a Newton step at a time, with
#      the trace `t` of the search, which keeps the iterates, and the points at which the residual was
#      called, in order. The trials of a Newton step are put in the order they were made: the kept one
#      is the last, or the one before the last when the doubled trial after it was given back. Then a
#      decrease of the radius between two trials is a rejection, to between a tenth and a half of it;
#      an increase is a doubling, of an accepted hookstep on the boundary that the model predicted well,
#      below 0.99 Δmax and never after a rejection; a doubled trial that is not accepted or not lower
#      gives back the trial before, and half its radius; the kept trial sets the radius of the next
#      Newton step by its ratio, and that step starts from it, or from its GMRES step inside it. In
#      ratios: a trial is accepted when ρ ≥ 1e-4 c, with c = gᵀs/Δf_pred between 1 and 2, and the model
#      predicts well when 1/1.1 ≤ ρ ≤ 1/0.9 or ρ ≥ c. The number of each event is returned ----
function ds_rules(F!, t, points, Δ, Δmax)
    events = Dict(e => 0 for e in ("rejected", "doubled", "given back, refused", "given back, higher",
                                   "newton", "barred by Δmax"))
    next   = min(Δ, Δmax) # the radius that the next Newton step starts from, NaN on a threshold

    for k in 2:length(t)
        # ---- the trials of the Newton step in the order they were made, the kept one among them ----
        ℓN    = t.steplength[k] / t.fraction[k]                      # the length of the GMRES step
        made  = points[t.residuals[k - 1] + 1:t.residuals[k]]        # the points of the trials
        kept  = findfirst(==(t.x[k]), made)
        order = insert!(copy(t.trials[k]), kept, (t.radius[k], t.ratio[k]))
        @test length(order) == length(made)
        @test kept >= length(order) - 1

        # ---- the first trial: the radius left by the Newton step before, or the GMRES step inside it ----
        isnan(next) || @test isapprox(order[1][1], min(next, ℓN); rtol=1e-10)

        # ---- each change of the radius: a rejection, or a doubling ----
        shrunk = false
        for i in 1:length(order) - 1
            (r, ρ), (r′, _) = order[i], order[i + 1]
            if r′ < r
                @test ρ < 2 * NKRoots.ARMIJO
                @test r / 10 * (1 - 1e-12) <= r′ <= r / 2 * (1 + 1e-12)
                shrunk = true
                events["rejected"] += 1
            else
                @test !shrunk
                @test r < ℓN * (1 - 1e-12)
                @test r <= 0.99 * Δmax
                @test ρ >= 1/1.1 - 1e-9
                @test isapprox(r′, min(2r, Δmax, ℓN); rtol=1e-10)
                events["doubled"] += 1
            end
        end

        # ---- the kept trial: accepted, as long as its radius, which a GMRES step sets to its length ----
        r, ρ = order[kept]
        @test ρ >= NKRoots.ARMIJO
        @test isapprox(t.radius[k], t.steplength[k]; rtol=1e-8)
        t.step[k] == "newton" &&
            (events["newton"] += 1)

        if kept == length(order)
            # ---- the last trial is kept: a hookstep on the boundary predicted well, with no rejection
            #      before it, stays only at Δmax; the radius of the next Newton step halves below a ratio
            #      of 1/10, doubles above 3/4 and stays between ----
            well = 1/1.1 + 1e-9 < ρ < 1/0.9 - 1e-9 || ρ >= 2
            if !shrunk && t.step[k] == "hook" && well
                @test r > 0.99 * Δmax
                events["barred by Δmax"] += 1
            end
            next = abs(ρ - 0.1) < 1e-9 || abs(ρ - 0.75) < 1e-9 ? NaN :
                   ρ < 0.1                                      ? r / 2 :
                   ρ > 0.75                                     ? min(2r, Δmax) :
                                                                  r
        else
            # ---- the doubled trial after the kept one is given back: refused, or not lower; the next
            #      Newton step starts from half its radius ----
            r′, ρ′ = order[end]
            res′   = norm(F!(similar(made[end]), made[end]))
            @test ρ′ < 2 * NKRoots.ARMIJO || res′ >= t.res[k]
            ρ′ < NKRoots.ARMIJO &&
                (events["given back, refused"] += 1)
            ρ′ >= 2 * NKRoots.ARMIJO &&
                (events["given back, higher"] += 1)
            next = r′ / 2
        end
    end

    return events
end


@testset verbose=true "trust=:dennis" begin

@testset "the same steps, after the same trials, as the dense algorithm" begin
    # ---- the two guesses on the floor of the valley: towards the root, and beyond the hump towards the
    #      local minimum. From the radius 1 the first trials are rejected; from 1e-3 the radius doubles
    #      within the Newton steps and doubled trials are given back, and a cap of 0.05 bars the
    #      doubling ----
    for (z₀, steps) in (([0.55, 0.55^2 + 0.1], 30), ([2.1, 2.1^2 + 0.1], 20)), (Δ, cap) in ((1.0, false),
                                                                                         (1e-3, false),
                                                                                         (1e-3, true))
        Δmax = cap ? 0.05 : 1e3 * max(norm(z₀), 1.0)

        # ---- the dense implementation, and NKRoots with a Krylov space of the whole space ----
        dense = ds_search(z₀; Δ=Δ, Δmax=Δmax, tol=1e-12, maxiter=steps)
        trace = Trace()
        z     = copy(z₀)
        nkroot!(ds_valley!, z; jacobian=:ad,
                               trust=:dennis,
                               Δ=Δ,
                               Δmax=Δmax,
                               krylov_dim=2,
                               krylov_tol=1e-14,
                               tol=1e-12,
                               maxiter=steps,
                               verbose=false,
                               callback=trace)

        # ---- the same residual at every Newton step, after the same number of trials ----
        n = min(length(dense.res), length(trace.res))
        @test n >= min(steps, 15)
        @test all(isapprox.(trace.res[1:n], dense.res[1:n]; rtol=1e-6))
        @test diff(trace.residuals)[1:n - 1] == dense.tried[1:n - 1]
    end
end

@testset "towards the root it crawls, and converges" begin
    z     = [0.55, 0.55^2 + 0.1]
    trace = Trace()
    out   = nkroot!(ds_valley!, z; jacobian=:ad, trust=:dennis, Δ=1.0, krylov_dim=2, krylov_tol=1e-14,
                                   tol=1e-12, maxiter=100, verbose=false, callback=trace)
    @test out.status === :converged
    @test out.iter > 10
end

@testset "its rules hold at every trial, in Krylov spaces that do not fill the space, with a preconditioner" begin
    # ---- name, residual, guess and keywords: small and large first radii, Krylov spaces cut by their
    #      tolerance, the preconditioner with either bound, and caps of the radius ----
    bratu₀ = [10sin(π*i*DS_H) for i in 1:DS_N]
    cases  = [(name = "two, small radius",     F! = ds_two!,        x₀ = [2.5, 2.0],           kw = (Δ = 1e-3, Δmax = Inf)),
              (name = "two",                   F! = ds_two!,        x₀ = [2.5, 2.0],           kw = (Δ = 1.0,  Δmax = Inf)),
              (name = "two, capped",           F! = ds_two!,        x₀ = [2.5, 2.0],           kw = (Δ = 1.0,  Δmax = 0.1)),
              (name = "arctan, large radius",  F! = ds_arctan!,     x₀ = [10.0, -4.0, 7.0],    kw = (Δ = 1e3,  Δmax = Inf)),
              (name = "rosenbrock",            F! = ds_rosenbrock!, x₀ = [-1.2, 1.0],          kw = (Δ = 1.0,  Δmax = Inf)),
              (name = "broyden",               F! = ds_broyden!,    x₀ = fill(-1.0, 50),
               kw = (Δ = 1.0,  Δmax = Inf, krylov_tol = 1e-6)),
              (name = "broyden, small radius", F! = ds_broyden!,    x₀ = fill(-1.0, 50),
               kw = (Δ = 1e-3, Δmax = Inf, krylov_tol = 1e-6)),
              (name = "bratu",                 F! = ds_bratu!,      x₀ = bratu₀,
               kw = (Δ = 1.0,  Δmax = Inf, krylov_tol = 1e-6, precond = lu(DS_A))),
              (name = "bratu, coordinates",    F! = ds_bratu!,      x₀ = bratu₀,
               kw = (Δ = 1.0,  Δmax = Inf, krylov_tol = 1e-6, precond = lu(DS_A), bound = :coordinates)),
              (name = "valley",                F! = ds_valley!,     x₀ = [0.55, 0.55^2 + 0.1], kw = (Δ = 1.0,  Δmax = Inf)),
              (name = "valley, capped",        F! = ds_valley!,     x₀ = [0.55, 0.55^2 + 0.1], kw = (Δ = 1.0,  Δmax = 0.02))]

    total = Dict{String, Int}()
    for c in cases
        @testset "$(c.name)" begin
            # ---- the search, with the points of the residual recorded; the products, by dual numbers,
            #      call it on other numbers ----
            points = Vector{Float64}[]
            seen!  = (out, x) -> (x isa Vector{Float64} && push!(points, copy(x)); c.F!(out, x))
            trace  = Trace(keep=true)
            out    = nkroot!(seen!, copy(c.x₀); jacobian=:ad,
                                                trust=:dennis,
                                                tol=1e-10,
                                                maxiter=500,
                                                verbose=false,
                                                callback=trace,
                                                c.kw...)
            @test out.status === :converged

            mergewith!(+, total, ds_rules(c.F!, trace, points, c.kw.Δ, c.kw.Δmax))
        end
    end

    # ---- every event of the rules happened ----
    @test all(>(0), values(total))
end

@testset "a step that lowers f by 1e-4 of what its slope predicts is accepted, below eta; one that lowers it less halves the radius" begin
    # ---- arctan from x₀, whose Newton step lands at x₁ = x₀ - atan(x₀)(1 + x₀²), near -x₀: its ratio is
    #      ρ = 1 - (atan(x₁)/atan(x₀))², and a Newton step has gᵀs = 2 Δf_pred, so the threshold of the
    #      test is ρ = 2e-4. The x₀ of a ratio, by bisection ----
    ratio(x₀) = 1 - (atan(x₀ - atan(x₀)*(1 + x₀^2)) / atan(x₀))^2
    for (ρ, accepted) in ((5e-4, true), (1e-4, false))
        lo = 1.0
        hi = 1.4
        for _ in 1:100
            mid = (lo + hi)/2
            ratio(mid) > ρ ? (lo = mid) : (hi = mid)
        end

        # ---- the first Newton step, by both rules, with eta = 1e-3 ----
        dennis    = Trace()
        classical = Trace()
        for (trust, trace) in ((:dennis, dennis), (:classical, classical))
            nkroot!(ds_arctan!, [lo]; jacobian=:ad, trust=trust, Δ=10.0, eta=1e-3, maxiter=1, verbose=false, callback=trace)
        end
        @test classical.trials[2][1][2] ≈ ρ rtol=1e-6

        if accepted
            # ---- the GMRES step is kept by the rule of Dennis and Schnabel, and refused by the classical rule ----
            @test dennis.step[2] == "newton"
            @test isempty(dennis.trials[2])
            @test dennis.ratio[2] ≈ ρ rtol=1e-6
        else
            # ---- refused, and f falls: the minimum of the quadratic lies beyond half the step, and the
            #      radius is half its length ----
            @test dennis.trials[2][1][2] ≈ ρ rtol=1e-6
            @test dennis.radius[2] == dennis.trials[2][1][1] / 2
        end
    end
end

@testset "eta plays no part" begin
    for (F!, x₀, Δ) in ((ds_two!, [2.5, 2.0], 1e-3), (ds_arctan!, [10.0, -4.0, 7.0], 1e3))
        traces = [Trace() for _ in 1:2]
        for (trace, eta) in zip(traces, (1e-3, 0.5))
            nkroot!(F!, copy(x₀); jacobian=:ad, trust=:dennis, Δ=Δ, eta=eta, maxiter=50, verbose=false, callback=trace)
        end
        @test traces[1].res == traces[2].res
        @test traces[1].trials == traces[2].trials
        @test traces[1].radius == traces[2].radius
    end
end

@testset "the geodesic acceleration is not offered with it" begin
    @test_throws ArgumentError nkroot!(ds_valley!, [0.55, 0.4]; jacobian=:ad, trust=:dennis,
                                       acceleration=:geodesic, verbose=false)
end

end
