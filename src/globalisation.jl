# The globalisations of nkroot!: the rules that turn the linear model of one Newton system into an
# accepted step.
#
#   globalisation=:hookstep, trust=:classical   the hookstep, with the classical rule of the radius
#   globalisation=:hookstep, trust=:delayed     the hookstep, with a radius that widens much after an
#                                               accepted step and narrows little after a rejected one
#   globalisation=:hookstep, trust=:dennis      the hookstep, with the update of the radius of Dennis
#                                               and Schnabel (1996, Algorithm A6.4.5), which doubles
#                                               it within a Newton step while the model predicts well
#   globalisation=:hookstep, trust=:scan        several hooksteps of the same Krylov space: the one of
#                                               smallest residual among thirteen radii, scan=:greedy,
#                                               or the longest that lowers the residual, by a scan of
#                                               its multiplier μ, scan=:longest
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
# step shortened by backtracking, its ratio `ρ`, its multiplier `μ`, zero for a GMRES step, the radius
# `used` with which it was computed (its length without a trust region), the radius `Δ` of the next
# iteration, its point `x`, residual `r` and residual norm `res`, and the radius and ratio of every
# other trial; or `accepted = false` when the step falls below `Δmin`, the rounding of x, or the
# residual of classical Newton is not finite.
# The fraction of the GMRES step that the accepted step is comes from the lengths of the two, in
# nkroot!, for every rule alike.

# the factors of the radius tried by scan=:greedy, 1/8 to 8 in steps of √2
const SCAN = 2.0 .^ (-3:0.5:3)

# the factors of trust=:delayed, those of Transtrum and Sethna (2012, section 2.1) for larger problems
const WIDEN  = 5.0 # the radius grows by this after an accepted step
const NARROW = 1.5 # and shrinks by this after a rejected one

# the α of the test of acceptance of trust=:dennis, f(x + s) ≤ f(x) + α gᵀs with f = ‖r‖²/2 and
# g = Jᵀ r, that of Dennis and Schnabel (1996, eq. 6.4.14), with their value
const ARMIJO = 1e-4

# the accepted step of the model, by the rule of globalisation and, for the hookstep, of trust and scan,
# from the radius Δ and the multiplier μ of the last accepted step
function _step(trial!, model, ws, Δ, μ; globalisation, trust, scan, scan_start, Δmax, eta, Δmin)
    globalisation === :none &&
        return _full(trial!, model, ws, Δ)
    globalisation === :backtracking &&
        return _backtracking(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
    trust === :classical &&
        return _classical(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
    trust === :delayed &&
        return _delayed(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)
    trust === :dennis &&
        return _dennis(trial!, model, ws, Δ; Δmax=Δmax, Δmin=Δmin)
    scan === :greedy &&
        return _greedy(trial!, model, ws, Δ; Δmax=Δmax, eta=eta, Δmin=Δmin)

    return _longest(trial!, model, ws, Δ, μ; start=scan_start, Δmax=Δmax, eta=eta, Δmin=Δmin)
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
                    μ          = μ,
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
                    μ          = μ,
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

# trust=:dennis: the update of the radius of Dennis and Schnabel (1996, Algorithm A6.4.5), with the
# exact hookstep of each radius in place of their approximate one (A6.4.2), as in their HOOKDRIVER
# (A6.4.1). With f = ‖r‖²/2, g = Jᵀ r, the change Δf of f at a trial s and the change Δf_pred that
# the model predicts, a trial is accepted by their test Δf ≤ ARMIJO gᵀs, not by ρ > eta. A rejected
# trial gives a shorter hookstep, of the radius at the minimum of the quadratic in the length along s
# that has the value, the slope gᵀs and the trial of f, kept between a tenth and a half of the radius
# (step 9b). An accepted hookstep on the boundary doubles the radius within the Newton step when the
# model has predicted Δf to a tenth, |Δf_pred - Δf| ≤ |Δf|/10, or f has fallen more than the slope
# says, Δf ≤ gᵀs, unless a trial of this Newton step has been rejected or the radius is above
# 0.99 Δmax; the doubled trial is kept if it is accepted and lower, and otherwise the trial before
# it, with the radius halved (steps 9a and 9c). Once a trial is kept, the radius of the next Newton
# step halves if Δf ≥ Δf_pred/10, doubles if Δf ≤ 3Δf_pred/4 and stays otherwise. A GMRES step
# inside the region sets the radius to its length (A6.4.2), and the radius never exceeds Δmax, their
# maxstep. The step thus lengthens only while each longer trial is lower: the doubling is greedy
function _dennis(trial!, model, ws, Δ; Δmax, Δmin)
    trials = Tuple{Float64, Float64}[] # radius and ratio of every trial but the one kept
    shrunk = false                     # whether a trial of this Newton step has been rejected
    before = nothing                   # the accepted trial before a doubling, its point in ws.xb and ws.rb

    while true
        # ---- the hookstep of radius Δ; a GMRES step inside the region sets the radius to its length ----
        y, at, μ = model.hook(Δ)
        ℓ        = model.len(y)
        at || !isfinite(ℓ) ||
            (Δ = min(Δ, ℓ))

        # ---- the trial: the change of f, the change that the model predicts, from the ratio of the two,
        #      and the slope gᵀs; a change that is not a number fails the test ----
        res, ρ, ℓs = trial!(y, μ)
        Δfpred     = -abs(model.predicted(y)) / 2
        Δf         = ρ * Δfpred
        slope      = model.slope(y)
        accepted   = Δf <= ARMIJO * slope

        # ---- a doubled trial that is not accepted, or not lower: the trial before it, and half the radius ----
        if before !== nothing && !(accepted && res < before.res)
            push!(trials, (Δ, ρ))
            return (accepted   = true,
                    steplength = before.steplength,
                    kind       = "hook",
                    ρ          = before.ρ,
                    μ          = before.μ,
                    used       = before.used,
                    Δ          = Δ / 2,
                    x          = ws.xb,
                    r          = ws.rb,
                    res        = before.res,
                    trials     = trials)
        end
        before === nothing ||
            push!(trials, (before.used, before.ρ))
        before = nothing

        if !accepted
            # ---- rejected: the radius at the minimum of the quadratic, within a tenth and a half of the
            #      radius, unless the region has collapsed; a radius that stays infinite, as with a GMRES
            #      step that is not a number, has no shorter step to give, and the region has collapsed ----
            push!(trials, (Δ, ρ))
            Δ      = isfinite(Δf) ? clamp(-slope * ℓ / (2 * (Δf - slope)), Δ / 10, Δ / 2) : Δ / 10
            shrunk = true
            Δmin <= Δ < Inf ||
                return (accepted   = false,
                        steplength = ℓs,
                        kind       = at ? "hook" : "newton",
                        ρ          = ρ,
                        μ          = μ,
                        used       = Δ,
                        Δ          = Δ,
                        x          = ws.xn,
                        r          = ws.rn,
                        res        = res,
                        trials     = trials)
        elseif !shrunk && at && Δ <= 0.99 * Δmax && (abs(Δfpred - Δf) <= abs(Δf) / 10 || Δf <= slope)
            # ---- accepted and predicted well: kept, and the radius doubled within the Newton step ----
            before = (res = res, ρ = ρ, μ = μ, steplength = ℓs, used = Δ)
            ws.xb .= ws.xn
            ws.rb .= ws.rn
            Δ      = min(2Δ, Δmax)
        else
            # ---- accepted: the radius of the next Newton step, by how much of the predicted fall came ----
            return (accepted   = true,
                    steplength = ℓs,
                    kind       = at ? "hook" : "newton",
                    ρ          = ρ,
                    μ          = μ,
                    used       = Δ,
                    Δ          = Δf >= Δfpred / 10    ? Δ / 2 :
                                 Δf <= 3 * Δfpred / 4 ? min(2Δ, Δmax) :
                                                        Δ,
                    x          = ws.xn,
                    r          = ws.rn,
                    res        = res,
                    trials     = trials)
        end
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
        μb    = 0.0        # its multiplier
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
                μb      = μr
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
                    μ          = μb,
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
                    μ          = NaN,
                    used       = Δ,
                    Δ          = Δ,
                    x          = ws.xb,
                    r          = ws.rb,
                    res        = resb,
                    trials     = tried)
    end
end


# trust=:scan, scan=:longest: the longest step y(μ) of the path of the hookstep that lowers ‖F‖,
# ρ > eta, the step of the smallest such μ, found by a scan of μ in the same Krylov space. The step
# shortens as μ grows, and each trial takes the μ whose step has a chosen length. With start=:length the
# first step is as long as Δ, the length of the last accepted step, or is the GMRES step, μ = 0, if
# that is shorter. With start=:multiplier it has the multiplier μ of the last accepted step instead,
# which is zero at the first iteration and after a GMRES step. While the trials are accepted μ
# decreases, so that the step doubles in length, down to μ = 0 or to the step of length Δmax. While
# they are rejected μ increases, so that the step halves in length, until one is accepted or the step
# falls below Δmin. The scan then tries the geometric mean of the lengths of the steps of the smallest
# μ accepted and of the largest μ rejected, until the two are within a factor √2. Every accepted μ
# stays above every rejected one, and the step of the smallest μ accepted is kept; its length is the
# next Δ. The scan takes a few residuals where one of the radii of SCAN takes up to thirteen. The
# longest step may lower ‖F‖ less now and keep longer steps open after it, as in the delayed
# gratification of Transtrum, Machta and Sethna (2011, section VIII C) for the damping of
# Levenberg–Marquardt
function _longest(trial!, model, ws, Δ, μ; start, Δmax, eta, Δmin)
    # ---- the length of the GMRES step, the step of μ = 0, and the longest step of the scan ----
    ℓN  = model.len(model.path(0.0))
    ℓN  = isfinite(ℓN) ? ℓN : Inf
    cap = min(Δmax, ℓN)

    tried = Tuple{Float64, Float64}[] # length and ratio of every trial
    best  = 0                         # the accepted trial of smallest μ
    μa    = Inf                       # its multiplier
    ℓa    = 0.0                       # the length of its step
    ℓb    = NaN                       # that length with the acceleration
    resb  = Inf                       # and its residual norm
    ℓr    = Inf                       # the length of the step of the largest μ rejected

    # ---- the length of the first step, Δ or that of the step of the last μ ----
    ℓ = min(start === :multiplier ? model.len(model.path(μ)) : Δ, cap)
    isfinite(ℓ) ||
        (ℓ = model.len(model.path(0.0)))

    while true
        # ---- one trial, the step of length ℓ on the path, at ℓN the GMRES step itself as in the greedy
        #      scan; an accepted one has the smallest μ so far, since no longer step was accepted ----
        μ          = ℓ < ℓN ? model.multiplier(ℓ) : 0.0
        res, ρ, ℓs = trial!(model.path(μ), μ)
        push!(tried, (ℓ, ρ))
        if ρ > eta
            best   = length(tried)
            μa     = μ
            ℓa     = ℓ
            ℓb     = ℓs
            resb   = res
            ws.xb .= ws.xn
            ws.rb .= ws.rn
        else
            ℓr = ℓ
        end

        # ---- the next μ, by the length of its step: twice as long while none is rejected, half as long
        #      while none is accepted, then the geometric mean of the two lengths until they are within
        #      a factor √2 ----
        if ℓr == Inf
            ℓa >= cap &&
                break
            ℓ = min(2ℓa, cap)
        elseif best == 0
            ℓ = ℓr / 2
            ℓ >= Δmin ||
                return (accepted   = false,
                        steplength = ℓb,
                        kind       = "hook",
                        ρ          = NaN,
                        μ          = NaN,
                        used       = ℓ,
                        Δ          = ℓ,
                        x          = ws.xb,
                        r          = ws.rb,
                        res        = resb,
                        trials     = tried)
        else
            ℓr > sqrt(2) * ℓa ||
                break
            ℓ = sqrt(ℓa * ℓr)
        end
    end

    return (accepted   = true,
            steplength = ℓb,
            kind       = μa > 0 ? "hook" : "newton",
            ρ          = tried[best][2],
            μ          = μa,
            used       = tried[best][1],
            Δ          = min(model.len(model.path(μa)), Δmax),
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
                    μ          = 0.0,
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
            μ          = 0.0,
            used       = model.len(yN),
            Δ          = Δ,
            x          = ws.xn,
            r          = ws.rn,
            res        = res,
            trials     = Tuple{Float64, Float64}[])
end
