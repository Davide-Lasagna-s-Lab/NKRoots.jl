# The trust-region problem in the Krylov space, as in ReSolver.jl.
#
# With the SVD H = U D Vᵀ and p = Uᵀg, min ‖g - H y‖ subject to ‖y‖ ≤ Δ decouples along the
# singular directions. Its solution is a step of the path of the hookstep,
#
#     y(μ) = V (p d / (d² + μ)),     ‖y(μ)‖ = ‖p d / (d² + μ)‖,
#
# where μ ≥ 0 is the Lagrange multiplier of the constraint: μ = 0 gives the least-squares (GMRES)
# solution V (p / d), and larger μ damp the directions of small singular values, shortening the
# step and turning it towards steepest descent. When H is singular the least-squares solution is the
# shortest one, with no part along the directions of zero singular value, to which the path tends as
# μ goes to zero. The SVD of H is given, to be reused for several μ in the same space.

# the step y(μ) of the path
function _path(SH::SVD, g::Vector, μ::Real)
    U, d, V = SH
    p       = U' * g

    # at μ = 0 the least-squares solution, without the squares of small singular values
    return μ == 0 ? V * ifelse.(d .> 0, p ./ d, 0.0) : V * (p .* d ./ (d.^2 .+ μ))
end

# the multiplier μ of the step of length ℓ, zero if the least-squares solution is no longer than ℓ.
# Otherwise it is the root of ‖y(μ)‖ = ℓ, found by bisection, since the length decreases
# monotonically in μ, on [0, ‖p‖ max(d) / ℓ], where ‖y(μ)‖ ≤ ‖p‖ max(d) / μ guarantees a sign change
function _multiplier(SH::SVD, g::Vector, ℓ::Real)
    U, d, _ = SH
    p       = U' * g

    # ---- ‖y(μ)‖ - ℓ, decreasing in μ ----
    fun(μ) = norm(ifelse.(d .> 0, p .* d ./ (d.^2 .+ μ), 0.0)) - ℓ

    # ---- the least-squares solution, if it is no longer than ℓ ----
    fun(0.0) <= 0 && return 0.0

    # ---- the root of fun by bisection ----
    lo = 0.0
    hi = norm(p) * maximum(d) / ℓ
    for _ in 1:100
        μ = (lo + hi) / 2
        fun(μ) > 0 ? (lo = μ) : (hi = μ)
    end

    # hi keeps ‖y‖ ≤ ℓ
    return hi
end

# R and R⁻¹ for the length of a step, ‖Zₙ y‖ = ‖R y‖ with Zₙ the vectors zⱼ = M⁻¹ qⱼ, without the
# directions that rounding sets: there the zⱼ depend on each other, the hookstep would take long
# steps for nothing, and R⁻¹ maps the coordinates u of the kept directions back to y. The columns
# are scaled to unit length first, D the lengths of the zⱼ, so that the short vectors are kept
# beside the long ones that a preconditioner stretches when it solves a few slow directions
# exactly; a cut relative to the largest length would drop them, and with them the GMRES step.
# Returned with them: the condition number of the vectors scaled to unit length, the largest
# singular value of Zₙ D⁻¹ over the smallest, and how many directions were cut.
#
# From R, upper triangular with Zₙ = Wₙ R (flexible): the SVD of R D⁻¹, without the singular values
# below ϵ times the largest.
function _root(R::UpperTriangular, ϵ::Real)
    # ---- the lengths of the columns of R, those of the vectors zⱼ ----
    D = [max(norm(view(R, :, j)), floatmin()) for j in axes(R, 2)]

    # ---- the SVD of R D⁻¹, without the directions that rounding sets ----
    _, s, V = svd(R ./ D')
    keep    = s .> ϵ * maximum(s)
    κ       = maximum(s) / minimum(s)
    s       = s[keep]
    V       = V[:, keep]

    # ‖R y‖ = ‖diag(s) Vᵀ D y‖
    return s .* V' .* D', (V ./ s') ./ D, κ, count(!, keep)
end

# From the Gram matrix G = Rᵀ R (gram): the eigenvalues of D⁻¹ G D⁻¹, without those below ϵ times
# the largest. A Gram matrix squares the condition of the vectors, so the directions along which
# the zⱼ, scaled to unit length, depend on each other below √ϵ are lost; flexible GMRES keeps them.
function _root(G::Symmetric, ϵ::Real)
    # ---- the lengths of the vectors zⱼ ----
    D = [sqrt(max(G[j, j], floatmin())) for j in axes(G, 2)]

    # ---- the eigenvalues of D⁻¹ G D⁻¹, without the directions that rounding sets; the condition
    #      number of the vectors is the root of that of G, as far as rounding lets G show it ----
    λ, V = eigen(Symmetric(G ./ D ./ D'))
    keep = λ .> ϵ * maximum(λ)
    κ    = sqrt(maximum(λ) / max(minimum(λ), floatmin()))
    s    = sqrt.(λ[keep])
    V    = V[:, keep]

    # ‖R y‖ = ‖diag(s) Vᵀ D y‖
    return s .* V' .* D', (V ./ s') ./ D, κ, count(!, keep)
end
