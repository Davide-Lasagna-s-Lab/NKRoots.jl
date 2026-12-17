# trust=:scan, scan=:longest: the longest step of the path of the hookstep that lowers ‖F‖, found by a
# scan of its multiplier μ. The path and the multiplier of a length are checked against dense algebra.
# The trials of every iteration are then replayed by the rules of the scan, written here apart from
# NKRoots: the length of the first one, that of the last accepted step with scan_start=:length or that
# of the step of its multiplier with scan_start=:multiplier, twice the length while none is rejected,
# half while none is accepted, then the geometric mean of the longest accepted and of the shortest
# rejected length, until the two are within a factor √2. The longest accepted trial must be the step
# taken.
module LongestTest

using LinearAlgebra
using NKRoots
using Random
using Test


# ---- the problems, with their Jacobians as matrices: a curved valley with a ghost, well conditioned and
#      close to singular, two equations in two unknowns, the Rosenbrock function and the Broyden
#      tridiagonal function ----
g(x)  = x * ((x - 1)^2 + 1/4)
g′(x) = (x - 1)^2 + 1/4 + 2x * (x - 1)

valley(ε)     = (out, z) -> (out[1] = z[2] - z[1]^2; out[2] = ε*g(z[1]); out)
valley_jac(ε) = z -> [-2z[1] 1.0; ε*g′(z[1]) 0.0]

two!(out, x) = (out[1] = x[1]^2 + x[2]^2 - 2; out[2] = exp(x[1] - 1) + x[2]^3 - 2; out)
two_jac(x)   = [2x[1] 2x[2]; exp(x[1] - 1) 3x[2]^2]

rosenbrock!(out, x) = (out[1] = 10*(x[2] - x[1]^2); out[2] = 1 - x[1]; out)
rosenbrock_jac(x)   = [-20x[1] 10.0; -1.0 0.0]

function broyden!(out, x)
    n = length(x)
    for i in 1:n
        out[i] = (3 - 2x[i])*x[i] + 1 - (i > 1 ? x[i - 1] : 0.0) - 2*(i < n ? x[i + 1] : 0.0)
    end

    return out
end
broyden_jac(x) = Matrix(Tridiagonal(fill(-1.0, length(x) - 1), 3 .- 4 .* x, fill(-2.0, length(x) - 1)))

const PROBLEMS = [
    (name = "valley, well conditioned",  F! = valley(1.0),  J = valley_jac(1.0),  x₀ = [0.43, 0.21]),
    (name = "valley, close to singular", F! = valley(1e-2), J = valley_jac(1e-2), x₀ = [0.43, 0.21]),
    (name = "two",                       F! = two!,         J = two_jac,          x₀ = [2.5, 2.0]),
    (name = "rosenbrock",                F! = rosenbrock!,  J = rosenbrock_jac,   x₀ = [-1.2, 1.0]),
    (name = "broyden",                   F! = broyden!,     J = broyden_jac,      x₀ = fill(-1.0, 8)),
]


# ---- the dense step of multiplier μ from x, and the multiplier of the step of length ℓ, zero from the
#      length of the Newton step on, by bisection in log μ ----
step(J, r, μ) = μ == 0 ? -(J \ r) : -((J'J + μ*I) \ (J'r))

function multiplier(J, r, ℓ)
    norm(step(J, r, 0.0)) <= ℓ * (1 + 1e-12) &&
        return 0.0

    lo, hi = 1e-30, norm(J'r) / ℓ
    for _ in 1:200
        mid = sqrt(lo * hi)
        norm(step(J, r, mid)) > ℓ ? (lo = mid) : (hi = mid)
    end

    return hi
end


# ---- the trials of an iteration, pairs of length and ratio, replayed by the rules of the scan from the
#      length ℓ of the first one, up to the longest length `cap`. Every length that the rules ask for must
#      be among the trials, and every trial must be asked for. Two lengths a factor √2 apart may take one
#      mean more, as rounding decides. The length of the step to keep, and the events of the scan ----
function replay(trials, ℓ, cap, eta, events)
    left = copy(trials)
    ℓa   = 0.0 # the longest accepted length
    ℓr   = Inf # the shortest rejected length
    over = 0   # trials after the end of the scan
    while !isempty(left)
        i = argmin([abs(q[1] - ℓ) for q in left])
        @test isapprox(left[i][1], ℓ; rtol=1e-7)
        _, ρ = popat!(left, i)
        ρ > eta ? (ℓa = ℓ) : (ℓr = ℓ)

        # ---- the next length, by what has been accepted and rejected so far ----
        if ℓr == Inf
            ended = ℓa >= cap * (1 - 1e-12)
            ℓ     = min(2ℓa, cap)
            ended || (events["doubled"] += 1)
        elseif ℓa == 0
            ended = false
            ℓ     = ℓr / 2
            events["halved"] += 1
        else
            ended = ℓr <= sqrt(2) * ℓa * (1 + 1e-7)
            ℓ     = sqrt(ℓa * ℓr)
            ended || (events["mean"] += 1)
        end
        ended && (over += 1)
        isempty(left) && @test ended
    end
    @test over <= 2

    return ℓa
end


@testset verbose=true "the longest step" begin

@testset "the steps of the path are the damped least-squares solutions, shorter as μ grows" begin
    Random.seed!(4)
    H = randn(6, 5)
    b = randn(6)
    S = svd(H)
    @test NKRoots._path(S, b, 0.0) ≈ H \ b
    for μ in (1e-6, 1e-2, 1.0, 1e3)
        @test NKRoots._path(S, b, μ) ≈ (H'H + μ*I) \ (H'b)
    end
    @test issorted([norm(NKRoots._path(S, b, μ)) for μ in [0.0; 10.0 .^ (-8:4)]]; rev=true)

    # ---- singular values whose squares vanish in double precision leave the step of μ = 0 as it is ----
    S = svd([1.0 0.0; 0.0 1e-170])
    @test NKRoots._path(S, [1.0, 1.0], 0.0) ≈ [1.0, 1e170]
end

@testset "the multiplier of a length gives the step of that length, and zero from the GMRES step on" begin
    Random.seed!(5)
    H  = randn(6, 5)
    b  = randn(6)
    S  = svd(H)
    ℓN = norm(H \ b)
    for ℓ in ℓN .* (1e-6, 1e-2, 0.5, 0.999)
        μ = NKRoots._multiplier(S, b, ℓ)
        @test μ > 0
        @test isapprox(norm(NKRoots._path(S, b, μ)), ℓ; rtol=1e-10)
    end
    @test all(NKRoots._multiplier(S, b, ℓ) == 0 for ℓ in (1.001ℓN, 10ℓN, Inf))
end

@testset "every trial follows the rules of the scan, and the step taken is the dense one" begin
    events = Dict("doubled" => 0, "halved" => 0, "mean" => 0)
    for p in PROBLEMS, start in (:length, :multiplier), (Δ, Δmax) in ((1.0, Inf), (1e-3, Inf), (Inf, Inf), (1.0, 0.1))
        @testset "$(p.name), scan_start = $start, Δ = $Δ, Δmax = $Δmax" begin
            t   = Trace(keep=true)
            out = nkroot!(p.F!, copy(p.x₀); jacobian=:ad,
                                            krylov_dim=length(p.x₀),
                                            krylov_tol=0.0,
                                            trust=:scan,
                                            scan=:longest,
                                            scan_start=start,
                                            Δ=Δ,
                                            Δmax=Δmax,
                                            tol=1e-10,
                                            maxiter=200,
                                            verbose=false,
                                            callback=t)
            @test out.status === :converged

            μ = 0.0 # the multiplier of the last accepted step, that of the Newton step at the start
            for k in 2:length(t)
                # ---- the Newton system at the point the iteration starts from ----
                x   = t.x[k - 1]
                r   = p.F!(similar(x), x)
                J   = p.J(x)
                ℓN  = norm(step(J, r, 0.0))
                cap = min(Δmax, ℓN)

                # ---- the first trial is as long as the last accepted step, or has its multiplier, the others
                #      follow the rules, and the longest accepted one is the step taken ----
                trials = [t.trials[k]; (t.radius[k], t.ratio[k])]
                ℓ₁     = start === :length ? t.radius[k - 1] : norm(step(J, r, μ))
                ℓ      = replay(trials, min(ℓ₁, cap), cap, 1e-3, events)
                @test isapprox(ℓ, t.radius[k]; rtol=1e-7)

                # ---- which is the step of the path of that length ----
                μ = multiplier(J, r, ℓ)
                @test isapprox(t.x[k] - x, step(J, r, μ); rtol=1e-5, atol=1e-11*(1 + norm(x)))
            end
        end
    end

    # ---- every event of the scan happened ----
    @test all(>(5), values(events))
end

end

end
