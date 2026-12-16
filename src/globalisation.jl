# The globalisations of nkroot!: the rules that turn the linear model of one Newton system into an
# accepted step.
#
#   globalisation=:hookstep, trust=:classical   the hookstep, with the classical rule of the radius
#   globalisation=:hookstep, trust=:delayed     the hookstep, with a radius that widens much after an
#                                               accepted step and narrows little after a rejected one
#   globalisation=:hookstep, trust=:scan        the hookstep at several radii, in the same Krylov space:
#                                               the one of smallest residual, scan=:greedy, or the
#                                               longest that lowers the residual, scan=:longest
#   globalisation=:backtracking                 the GMRES step, halved until the residual falls enough
#   globalisation=:none                         the GMRES step, classical Newton
#
# Each rule tries steps of the model by `trial!(y, μ)`, with y the coordinates of the velocity and μ
# its multiplier, which writes the trial point and its residual into ws.xn and ws.rn and returns
# the norm of the residual, the ratio ρ of the actual to the predicted reduction of ‖r‖² and the
# length of the step, the velocity or with the geodesic acceleration more, until it accepts one
# with ρ > eta (classical Newton accepts any step of finite residual). The radii bound the velocity.
# It returns the accepted trial: the length `steplength` of its step, its `kind`, "newton" for
# the GMRES step, "hook" for a hookstep on the boundary of the trust region and "line" for a GMRES
# step shortened by backtracking, its ratio `ρ`, the radius `used` with which it was computed (its
# length without a trust region), the radius `Δ` of the next iteration, its point `x`, residual `r`
# and residual norm `res`, and the radius and ratio of every other trial; or `accepted = false` when
# the step falls below `Δmin`, the rounding of x, or the residual of classical Newton is not finite.
# The fraction of the GMRES step that the accepted step is comes from the lengths of the two, in
# nkroot!, for every rule alike.

# the factors of the radius tried by scan=:greedy, 1/8 to 8 in steps of √2
const SCAN = 2.0 .^ (-3:0.5:3)

# the factors of trust=:delayed, those of Transtrum and Sethna (2012, section 2.1) for larger problems
const WIDEN  = 5.0 # the radius grows by this after an accepted step
const NARROW = 1.5 # and shrinks by this after a rejected one

# the accepted step of the model, by the rule of globalisation and, for the hookstep, of trust and scan
function _step(trial!, model, ws, Δ; globalisation, trust, scan, Δmax, eta, Δmin)
    globalisation === :none &&
        return _full(trial!, model, ws, Δ)
    globalisation === :backtracking &&
        return _backtracking(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
    trust === :classical &&
        return _classical(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
    trust === :delayed &&
        return _delayed(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
    scan === :greedy &&
        return _greedy(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)

    return _longest(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
end


# ---------------------------------------------------------------------------- #
# the hookstep                                                                 #
# ---------------------------------------------------------------------------- #

# trust=:classical: from the ratio of each trial, Δ shrinks by 4 below 1/4 and doubles above 3/4 on the
# boundary; the first trial with ρ > eta is accepted, the others give a shorter hookstep. A rejected
# step inside the region is the same for every radius above its length, so Δ falls below that
# length at once, with no new residual of the same point. A radius that stays infinite after a
# rejection has no shorter step to give, and the region has collapsed
function _classical(trial!, model, ws, Δ; Δmax, eta, Δmin)
    trials    = Tuple{Float64, Float64}[]
    used      = Δ
    y, at, μ  = model.hook(Δ)
    while true
        res, ρ, ℓs = trial!(y, μ)

        # ---- the radius: a ratio that is not a number counts as a poor step, and a rejected trial
        #      shrinks the radius whatever eta is, or the same trial would come back ----
        if !(ρ >= 1/4) || !(ρ > eta)
            Δ /= 4
        elseif ρ > 3/4 && at
            Δ = min(2Δ, Δmax)
        end

        # ---- accepted, or a shorter hookstep in the same space unless the region has collapsed ----
        accepted = ρ > eta
        accepted || push!(trials, (used, ρ))
        if !accepted && !at
            ℓ = model.len(y)
            isinf(Δ) && (Δ = ℓ)
            while Δ >= max(ℓ, Δmin)
                Δ /= 4
            end
        end
        (accepted || !(Δmin <= Δ < Inf)) &&
            return (accepted   = accepted,
                    steplength = ℓs,
                    kind       = at ? "hook" : "newton",
                    ρ          = ρ,
                    used       = used,
                    Δ          = Δ,
                    x          = ws.xn,
                    r          = ws.rn,
                    res        = res,
                    trials     = trials)
        y, at, μ = model.hook(Δ)
        used     = Δ
    end
end

# trust=:delayed: the update of delayed gratification of Transtrum and Sethna (2012, section 2.1),
# which they give for the damping of Levenberg–Marquardt and for a radius alike, on the radius of the
# hookstep. The first trial with ρ > eta is accepted, and the radius then grows by WIDEN, whatever
# the ratio. A rejected trial shrinks it by NARROW only, and gives a shorter hookstep in the same
# space. The radius thus opens fast and closes slowly: the steps stay long, and a step that is too
# long costs a few residuals more than with the classical rule. A rejected step inside the region
# is the same for every radius above its length, so the radius falls below that length at once
function _delayed(trial!, model, ws, Δ; Δmax, eta, Δmin)
    trials   = Tuple{Float64, Float64}[]
    used     = Δ
    y, at, μ = model.hook(Δ)
    while true
        res, ρ, ℓs = trial!(y, μ)
        accepted  = ρ > eta

        # ---- the radius: wider after an accepted step, a little narrower after a rejected one, from
        #      the length of the step when it lay inside the region ----
        if accepted
            Δ = min(WIDEN*Δ, Δmax)
        else
            push!(trials, (used, ρ))
            at ||
                (Δ = min(Δ, model.len(y)))
            Δ /= NARROW
        end
        (accepted || !(Δmin <= Δ < Inf)) &&
            return (accepted   = accepted,
                    steplength = ℓs,
                    kind       = at ? "hook" : "newton",
                    ρ          = ρ,
                    used       = used,
                    Δ          = Δ,
                    x          = ws.xn,
                    r          = ws.rn,
                    res        = res,
                    trials     = trials)
        y, at, μ = model.hook(Δ)
        used     = Δ
    end
end

# trust=:scan, scan=:greedy: the hooksteps at the radii Δ p for the factors p of SCAN, capped by Δmax
# and by the length of the GMRES step, which every larger radius gives. Among the trials with
# ρ > eta, a step that lowers ‖F‖, the scan accepts the one of smallest residual, and the next radius
# is the length of its step. If none has ρ > eta, the scan starts again below the smallest radius
# tried
function _greedy(trial!, model, ws, Δ; Δmax, eta, Δmin)
    yN, _ = model.hook(Inf)
    ℓN    = isfinite(model.len(yN)) ? model.len(yN) : Inf
    tried = Tuple{Float64, Float64}[] # radius and ratio of every trial
    while true
        best  = 0          # the best trial of this scan
        resb  = Inf        # its residual norm
        yb    = yN         # its velocity
        ℓb    = NaN        # the length of its step
        atb   = false      # and whether it lies on the boundary
        for ρr in unique(min.(Δ .* SCAN, Δmax, ℓN))
            # at the cap ℓN the step is the GMRES step itself: the hookstep of that radius would be it
            # or a step on the boundary beside it as rounding decides, and the acceleration with it
            yr, at, μr = model.hook(ρr < ℓN ? ρr : Inf)
            res, q, ℓs = trial!(yr, μr)
            push!(tried, (ρr, q))

            # a step that lowers ‖F‖, of smaller residual than the best so far
            if q > eta && res < resb
                best    = length(tried)
                resb    = res
                yb      = yr
                ℓb      = ℓs
                atb     = at
                ws.xb  .= ws.xn
                ws.rb  .= ws.rn
            end
        end

        # ---- the best trial, or a scan below the smallest radius tried unless the region has
        #      collapsed ----
        best > 0 &&
            return (accepted   = true,
                    steplength = ℓb,
                    kind       = atb ? "hook" : "newton",
                    ρ          = tried[best][2],
                    used       = tried[best][1],
                    Δ          = min(model.len(yb), Δmax),
                    x          = ws.xb,
                    r          = ws.rb,
                    res        = resb,
                    trials     = tried[[1:best - 1; best + 1:end]])
        Δ = minimum(first.(tried)) / 8
        Δmin <= Δ < Inf ||
            return (accepted   = false,
                    steplength = ℓb,
                    kind       = "hook",
                    ρ          = NaN,
                    used       = Δ,
                    Δ          = Δ,
                    x          = ws.xb,
                    r          = ws.rb,
                    res        = resb,
                    trials     = tried)
    end
end


# trust=:scan, scan=:longest: the largest radius whose hookstep lowers ‖F‖, ρ > eta, found by
# expansion and bisection in log Δ. From Δ, the length of the last accepted step, the radius doubles
# while the trial is accepted, up to Δmax and to the length of the GMRES step, which every larger
# radius gives, or it halves while the trial is rejected, until one is accepted or the radius falls
# below Δmin. The bracket between the largest accepted radius and the smallest rejected one is then
# halved in log Δ until its ends are within a factor √2. Every accepted radius stays below every
# rejected one, and the largest accepted trial is kept; the next radius is the length of its step.
# It takes a few residuals where a scan of the radii of SCAN takes up to thirteen. The longest step
# may lower ‖F‖ less now and keep longer steps open after it, as in the delayed gratification of
# Transtrum, Machta and Sethna (2011, section VIII C) for the damping of Levenberg–Marquardt
function _longest(trial!, model, ws, Δ; Δmax, eta, Δmin)
    yN, _ = model.hook(Inf)
    ℓN    = isfinite(model.len(yN)) ? model.len(yN) : Inf
    cap   = min(Δmax, ℓN)
    tried = Tuple{Float64, Float64}[] # radius and ratio of every trial
    best  = 0                         # the accepted trial of largest radius
    yb    = yN                        # its velocity
    ℓb    = NaN                       # the length of its step
    atb   = false                     # whether it lies on the boundary
    resb  = Inf                       # and its residual norm
    lo    = 0.0                       # the largest accepted radius
    hi    = Inf                       # the smallest rejected radius
    ρr    = min(Δ, cap)               # the radius of the next trial
    isfinite(ρr) || (ρr = model.len(yN))

    while true
        # ---- one trial: an accepted one is the longest so far, since it lies below hi ----
        # at the length ℓN of the GMRES step the step is the GMRES step itself, as in the greedy scan
        y, at, μ  = model.hook(ρr < ℓN ? ρr : Inf)
        res, q, ℓs = trial!(y, μ)
        push!(tried, (ρr, q))
        if q > eta
            best   = length(tried)
            yb     = y
            ℓb     = ℓs
            atb    = at
            resb   = res
            lo     = ρr
            ws.xb .= ws.xn
            ws.rb .= ws.rn
        else
            hi = ρr
        end

        # ---- the next radius: double while none is rejected, halve while none is accepted, then
        #      bisect in log Δ until the bracket is within a factor √2 ----
        if hi == Inf
            lo >= cap &&
                break
            ρr = min(2lo, cap)
        elseif best == 0
            ρr = hi / 2
            ρr >= Δmin ||
                return (accepted   = false,
                        steplength = ℓb,
                        kind       = "hook",
                        ρ          = NaN,
                        used       = ρr,
                        Δ          = ρr,
                        x          = ws.xb,
                        r          = ws.rb,
                        res        = resb,
                        trials     = tried)
        else
            hi > sqrt(2) * lo ||
                break
            ρr = sqrt(lo * hi)
        end
    end

    return (accepted   = true,
            steplength = ℓb,
            kind       = atb ? "hook" : "newton",
            ρ          = tried[best][2],
            used       = tried[best][1],
            Δ          = min(model.len(yb), Δmax),
            x          = ws.xb,
            r          = ws.rb,
            res        = resb,
            trials     = tried[[1:best - 1; best + 1:end]])
end

# ---------------------------------------------------------------------------- #
# the GMRES step                                                               #
# ---------------------------------------------------------------------------- #

# globalisation=:backtracking: the GMRES step, its length capped by Δmax, halved until ρ > eta. It
# only shortens the Newton step, where the hookstep also turns it towards the steepest descent of
# ‖F‖. The step collapses when its length falls below Δmin. The radius Δ is kept as it is
function _backtracking(trial!, model, ws, Δ; Δmax, eta, Δmin)
    yN, _  = model.hook(Inf)
    ℓ      = model.len(yN)
    λ      = min(1.0, Δmax / ℓ)
    trials = Tuple{Float64, Float64}[]
    while true
        res, ρ, ℓs = trial!(λ .* yN, 0.0)
        accepted   = ρ > eta
        accepted || push!(trials, (λ * ℓ, ρ))

        # ---- accepted, or half the step unless it has collapsed; a length that is not a number, as the
        #      GMRES step of a Jacobian that vanishes has, counts as a collapse, or the loop would not end ----
        (accepted || !(λ * ℓ / 2 >= Δmin)) &&
            return (accepted   = accepted,
                    steplength = ℓs,
                    kind       = λ == 1 ? "newton" : "line",
                    ρ          = ρ,
                    used       = λ * ℓ,
                    Δ          = Δ,
                    x          = ws.xn,
                    r          = ws.rn,
                    res        = res,
                    trials     = trials)
        λ /= 2
    end
end

# globalisation=:none: the GMRES step, whatever its residual, as classical Newton takes it; a
# residual that is not finite ends the search. The radius Δ is kept as it is
function _full(trial!, model, ws, Δ)
    yN, _       = model.hook(Inf)
    res, ρ, ℓs = trial!(yN, 0.0)

    return (accepted   = isfinite(res),
            steplength = ℓs,
            kind       = "newton",
            ρ          = ρ,
            used       = model.len(yN),
            Δ          = Δ,
            x          = ws.xn,
            r          = ws.rn,
            res        = res,
            trials     = Tuple{Float64, Float64}[])
end
