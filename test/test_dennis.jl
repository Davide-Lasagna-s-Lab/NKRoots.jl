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


# ---- Algorithm A6.4.5, a Newton step at a time, from the radius Δ; the residual norms of the points ----
function ds_search(z₀; Δ, Δmax, tol, maxiter)
    z   = copy(z₀)
    res = [norm(ds_valley!(zeros(2), z))]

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
        while true
            znew  = z .+ s
            fnew  = norm(ds_valley!(zeros(2), znew))^2 / 2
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

    return res
end


@testset "trust=:dennis" begin
    # ---- the two guesses on the floor of the valley: towards the root, and beyond the hump towards the
    #      local minimum ----
    for (z₀, steps) in (([0.55, 0.55^2 + 0.1], 30), ([2.1, 2.1^2 + 0.1], 20))
        Δmax = 1e3 * max(norm(z₀), 1.0)

        # ---- the dense implementation, and NKRoots with a Krylov space of the whole space ----
        dense = ds_search(z₀; Δ=1.0, Δmax=Δmax, tol=1e-12, maxiter=steps)
        trace = Trace()
        z     = copy(z₀)
        nkroot!(ds_valley!, z; jacobian=:ad,
                               trust=:dennis,
                               Δ=1.0,
                               Δmax=Δmax,
                               krylov_dim=2,
                               krylov_tol=1e-14,
                               tol=1e-12,
                               maxiter=steps,
                               verbose=false,
                               callback=trace)

        # ---- the same residual at every Newton step ----
        n = min(length(dense), length(trace.res))
        @test n >= min(steps, 15)
        @test all(isapprox.(trace.res[1:n], dense[1:n]; rtol=1e-6))
    end

    # ---- towards the root it crawls, and converges ----
    z     = [0.55, 0.55^2 + 0.1]
    trace = Trace()
    out   = nkroot!(ds_valley!, z; jacobian=:ad, trust=:dennis, Δ=1.0, krylov_dim=2, krylov_tol=1e-14,
                                   tol=1e-12, maxiter=100, verbose=false, callback=trace)
    @test out.status === :converged
    @test out.iter > 10

    # ---- the geodesic acceleration is not offered with it ----
    @test_throws ArgumentError nkroot!(ds_valley!, [0.55, 0.4]; jacobian=:ad, trust=:dennis,
                                       acceleration=:geodesic, verbose=false)
end
