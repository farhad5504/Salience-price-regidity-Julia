using Base.Threads
using Printf
using Random
using Statistics
using Plots

# ==============================================================================
# 1. MODEL PARAMETERS (Bellman + Rational Inattention Outer Block)
# ==============================================================================
Base.@kwdef struct ModelParams
    # Core pricing & political-salience parameters
    phi::Float64        = 1.0      # Fiscal / efficiency distortion weight
    eps::Float64        = 0.25     # Base economic price elasticity (e.g., gasoline)
    kappa0::Float64     = 0.025    # Fixed salience/political cost parameter
    kappa1::Float64     = 0.020    # Marginal salience/political cost parameter
    S_bar::Float64      = 0.20     # Active salience floor (updated by RI gamma)
    rho::Float64        = 0.96     # Monthly salience memory persistence
    theta::Float64      = 3.50     # Salience trauma sensitivity to large jumps
    p_tilde::Float64    = 0.07     # Active attention threshold (updated by RI gamma)
    delta::Float64      = 0.985    # Policymaker discount factor (monthly)

    # Endogenous Rational Inattention (Pfauti-style) parameters
    sigma_crit::Float64 = 0.045    # Critical volatility sqrt(lambda / omega)
    p_tilde_max::Float64 = 0.080   # Threshold when gamma = 0 (inattentive households)
    p_tilde_min::Float64 = 0.035   # Threshold when gamma = 1 (fully attentive households)
    S_bar_min::Float64  = 0.15     # Structural salience floor when gamma = 0
    S_bar_max::Float64  = 0.40     # Structural salience floor when gamma = 1

    # Discrete monthly inflation shock distribution (mean = 3%/month)
    pi_shocks::NTuple{3, Float64} = (0.02, 0.03, 0.04)
    pi_probs::NTuple{3, Float64}  = (0.25, 0.50, 0.25)
end

# Map household equilibrium attention gamma in [0, 1] -> active (p_tilde, S_bar)
function with_attention(p::ModelParams, gamma::Float64)
    g_clamped   = clamp(gamma, 0.0, 1.0)
    new_p_tilde = p.p_tilde_max - (p.p_tilde_max - p.p_tilde_min) * g_clamped
    new_S_bar   = p.S_bar_min   + (p.S_bar_max   - p.S_bar_min)   * g_clamped
    return ModelParams(
        phi=p.phi, eps=p.eps, kappa0=p.kappa0, kappa1=p.kappa1,
        S_bar=new_S_bar, rho=p.rho, theta=p.theta, p_tilde=new_p_tilde,
        delta=p.delta, sigma_crit=p.sigma_crit,
        p_tilde_max=p.p_tilde_max, p_tilde_min=p.p_tilde_min,
        S_bar_min=p.S_bar_min, S_bar_max=p.S_bar_max,
        pi_shocks=p.pi_shocks, pi_probs=p.pi_probs
    )
end

@inline function implied_attention(sigma_dp::Float64, sigma_crit::Float64)
    if sigma_dp <= sigma_crit
        return 0.0
    end
    return clamp(1.0 - (sigma_crit / sigma_dp)^2, 0.0, 1.0)
end

# ==============================================================================
# 2. STATE GRID (Fixed for Warm-Start) & DYNAMIC CONTROL GRID (Split at p_tilde)
# ==============================================================================
struct StateGrid
    g_grid::Vector{Float64}
    S_grid::Vector{Float64}
    g_min::Float64
    g_max::Float64
    dg::Float64
    ng::Int
    S_min::Float64
    S_max::Float64
    dS::Float64
    nS::Int
end

function build_state_grid(; ng=113, nS=41, g_min=-0.30, g_max=1.10, S_min=0.15)
    g_grid = collect(range(g_min, g_max, length=ng))
    S_grid = collect(range(S_min, 1.0, length=nS))
    return StateGrid(
        g_grid, S_grid,
        g_min, g_max, (g_max - g_min) / (ng - 1), ng,
        S_min, 1.0, (1.0 - S_min) / (nS - 1), nS
    )
end

# Rebuild control grid around active p_tilde so exact bunching is preserved
function build_dp_grid(p_tilde::Float64)
    dp_sub   = collect(range(0.005, p_tilde, length=20))
    dp_super = collect(range(p_tilde + 0.004, 1.15, length=110))
    return vcat([0.0], dp_sub, dp_super)
end

# ==============================================================================
# 3. FAST O(1) BILINEAR INTERPOLATION & BELLMAN SOLVER (WARM-STARTABLE)
# ==============================================================================
@inline function bilinear_interp(V::Matrix{Float64}, gr::StateGrid, g::Float64, S::Float64)
    if g <= gr.g_min
        ig, wg = 1, 0.0
    elseif g >= gr.g_max
        ig, wg = gr.ng - 1, 1.0
    else
        pos_g = (g - gr.g_min) / gr.dg
        ig = min(floor(Int, pos_g) + 1, gr.ng - 1)
        wg = pos_g - (ig - 1)
    end

    if S <= gr.S_min
        iS, wS = 1, 0.0
    elseif S >= gr.S_max
        iS, wS = gr.nS - 1, 1.0
    else
        pos_S = (S - gr.S_min) / gr.dS
        iS = min(floor(Int, pos_S) + 1, gr.nS - 1)
        wS = pos_S - (iS - 1)
    end

    @inbounds begin
        v00 = V[ig,     iS    ]
        v10 = V[ig + 1, iS    ]
        v01 = V[ig,     iS + 1]
        v11 = V[ig + 1, iS + 1]
    end
    return (1.0 - wg) * (1.0 - wS) * v00 +
           wg         * (1.0 - wS) * v10 +
           (1.0 - wg) * wS         * v01 +
           wg         * wS         * v11
end

@inline function flow_loss(g::Float64, S::Float64, dp::Float64, p::ModelParams)
    dist_loss = 0.5 * p.phi * (g - dp)^2
    pol_loss  = dp > 0.0 ? ((p.kappa0 + p.kappa1 * dp) * (S / p.eps)) : 0.0
    return dist_loss, pol_loss
end

@inline function next_salience(S::Float64, dp::Float64, p::ModelParams)
    trauma = dp > p.p_tilde ? (p.theta * dp * dp) : 0.0
    return min(1.0, (1.0 - p.rho) * p.S_bar + p.rho * S + trauma)
end

@inline function bellman_rhs(g::Float64, S::Float64, dp::Float64,
                             V::Matrix{Float64}, gr::StateGrid, p::ModelParams)
    dist_loss, pol_loss = flow_loss(g, S, dp, p)
    S_next = next_salience(S, dp, p)

    ev = 0.0
    @inbounds for k in eachindex(p.pi_shocks)
        ev += p.pi_probs[k] * bilinear_interp(V, gr, g - dp + p.pi_shocks[k], S_next)
    end
    return dist_loss + pol_loss + p.delta * ev
end

function solve_bellman(p::ModelParams, gr::StateGrid;
                       V_init::Union{Nothing, Matrix{Float64}}=nothing,
                       tol=1e-6, max_iter=250, howard_steps=15)
    dp_grid = build_dp_grid(p.p_tilde)
    V       = isnothing(V_init) ? zeros(Float64, gr.ng, gr.nS) : copy(V_init)
    V_new   = similar(V)
    dp_star = zeros(Float64, gr.ng, gr.nS)

    diff = Inf
    iter = 0
    while diff > tol && iter < max_iter
        iter += 1

        @threads for iS in 1:gr.nS
            S = gr.S_grid[iS]
            @inbounds for ig in 1:gr.ng
                g = gr.g_grid[ig]
                best_val = Inf
                best_dp  = 0.0
                for dp in dp_grid
                    val = bellman_rhs(g, S, dp, V, gr, p)
                    if val < best_val
                        best_val = val
                        best_dp  = dp
                    end
                end
                V_new[ig, iS]   = best_val
                dp_star[ig, iS] = best_dp
            end
        end

        diff = maximum(abs.(V_new .- V))
        V .= V_new

        if diff > tol
            for _ in 1:howard_steps
                @threads for iS in 1:gr.nS
                    S = gr.S_grid[iS]
                    @inbounds for ig in 1:gr.ng
                        g  = gr.g_grid[ig]
                        dp = dp_star[ig, iS]
                        V_new[ig, iS] = bellman_rhs(g, S, dp, V, gr, p)
                    end
                end
                V .= V_new
            end
        end
    end

    return V, dp_star
end

# ==============================================================================
# 4. COMMON-RANDOM-NUMBERS SIMULATION (STATIONARY VOLATILITY + WELFARE)
# ==============================================================================
function generate_crn_shocks(p::ModelParams; n_sim=250, T_total=240, seed=2026)
    rng = MersenneTwister(seed)
    cdf = cumsum(collect(p.pi_probs))
    shocks = Matrix{Float64}(undef, T_total, n_sim)
    for j in 1:n_sim
        for t in 1:T_total
            u = rand(rng)
            idx = findfirst(x -> u <= x, cdf)
            shocks[t, j] = p.pi_shocks[idx]
        end
    end
    return shocks
end

function evaluate_policy_crn(dp_policy::Matrix{Float64}, gr::StateGrid,
                             p_eval::ModelParams, shocks_mat::Matrix{Float64};
                             delta_social=0.985, T_burn=60, T_welfare=120,
                             g0=0.05, S0=0.55)
    T_total, n_sim = size(shocks_mat)
    T_stat = T_total - T_burn
    disc_vec = [delta_social^(t - 1) for t in 1:T_welfare]

    # Store stationary price changes for exact unconditional sigma_dp
    stat_dp = Vector{Float64}(undef, T_stat * n_sim)
    stat_S  = Vector{Float64}(undef, T_stat * n_sim)

    npv_vec   = Vector{Float64}(undef, n_sim)
    dist_vec  = Vector{Float64}(undef, n_sim)
    pol_vec   = Vector{Float64}(undef, n_sim)

    idx_s = 0
    @inbounds for j in 1:n_sim
        g = g0
        S = max(S0, p_eval.S_bar)
        npv = 0.0
        d_sum = 0.0
        p_sum = 0.0

        for t in 1:T_total
            ig = clamp(round(Int, (g - gr.g_min) / gr.dg) + 1, 1, gr.ng)
            iS = clamp(round(Int, (S - gr.S_min) / gr.dS) + 1, 1, gr.nS)
            dp = dp_policy[ig, iS]

            d_loss, p_loss = flow_loss(g, S, dp, p_eval)

            if t <= T_welfare
                npv   += disc_vec[t] * (d_loss + p_loss)
                d_sum += d_loss
                p_sum += p_loss
            end

            if t > T_burn
                idx_s += 1
                stat_dp[idx_s] = dp
                stat_S[idx_s]  = S
            end

            S = next_salience(S, dp, p_eval)
            g = g - dp + shocks_mat[t, j]
        end

        npv_vec[j]  = npv
        dist_vec[j] = d_sum / T_welfare
        pol_vec[j]  = p_sum / T_welfare
    end

    jumps = stat_dp[stat_dp .> 0.0]
    sigma_dp = std(stat_dp)

    return (
        sigma_dp   = sigma_dp,
        freq       = mean(stat_dp .> 0.0) * 100.0,
        mean_jump  = isempty(jumps) ? 0.0 : mean(jumps) * 100.0,
        max_jump   = isempty(jumps) ? 0.0 : maximum(jumps) * 100.0,
        mean_S     = mean(stat_S),
        avg_dist   = mean(dist_vec),
        avg_pol    = mean(pol_vec),
        avg_total  = mean(dist_vec) + mean(pol_vec),
        npv_social = mean(npv_vec),
    )
end

# ==============================================================================
# 5. OUTER RATIONAL-INATTENTION FIXED-POINT SOLVER
# ==============================================================================
function solve_ri_fixed_point(p_pol_base::ModelParams, p_eval_base::ModelParams,
                              gr::StateGrid, shocks_mat::Matrix{Float64};
                              gamma_init=0.50, damp=0.50, tol=1e-3, max_outer=30,
                              label="Regime")
    gamma = gamma_init
    V_warm = nothing
    stats = nothing
    p_eval_curr = p_eval_base

    converged = false
    outer_iter = 0
    for it in 1:max_outer
        outer_iter = it
        p_pol_curr  = with_attention(p_pol_base,  gamma)
        p_eval_curr = with_attention(p_eval_base, gamma)

        V_warm, dp_star = solve_bellman(p_pol_curr, gr; V_init=V_warm)
        stats = evaluate_policy_crn(dp_star, gr, p_eval_curr, shocks_mat)

        gamma_imp = implied_attention(stats.sigma_dp, p_eval_curr.sigma_crit)
        err = abs(gamma_imp - gamma)

        if err < tol
            gamma = gamma_imp
            converged = true
            break
        end
        gamma = (1.0 - damp) * gamma + damp * gamma_imp
    end

    # Final exact evaluation at converged gamma*
    p_pol_star  = with_attention(p_pol_base,  gamma)
    p_eval_star = with_attention(p_eval_base, gamma)
    _, dp_star  = solve_bellman(p_pol_star, gr; V_init=V_warm)
    stats       = evaluate_policy_crn(dp_star, gr, p_eval_star, shocks_mat)
    gamma_check = implied_attention(stats.sigma_dp, p_eval_star.sigma_crit)

    @printf("[%-26s | γ0=%.1f] %s in %2d outer iters -> γ*=%.3f (check=%.3f), σ_Δp=%.2f%%, p̃*=%.2f%%\n",
            label, gamma_init, converged ? "Conv" : "MaxIt", outer_iter,
            gamma, gamma_check, stats.sigma_dp * 100, p_eval_star.p_tilde * 100)

    return (
        gamma   = gamma,
        p_tilde = p_eval_star.p_tilde,
        S_bar   = p_eval_star.S_bar,
        stats   = stats,
    )
end

# Compute entire implied volatility curve sigma_dp(gamma) across gamma in [0, 1]
function trace_volatility_curve(p_pol_base::ModelParams, p_eval_base::ModelParams,
                                gr::StateGrid, shocks_mat::Matrix{Float64},
                                gamma_grid::Vector{Float64})
    n = length(gamma_grid)
    sigma_curve = zeros(n)
    V_warm = nothing
    for i in 1:n
        g_val = gamma_grid[i]
        p_pol  = with_attention(p_pol_base,  g_val)
        p_eval = with_attention(p_eval_base, g_val)
        V_warm, dp_star = solve_bellman(p_pol, gr; V_init=V_warm)
        st = evaluate_policy_crn(dp_star, gr, p_eval, shocks_mat)
        sigma_curve[i] = st.sigma_dp
    end
    return sigma_curve
end

# ==============================================================================
# 6. MAIN EXECUTION
# ==============================================================================
function main()
    t_start = time()
    println("Running RI Fixed-Point Analysis on $(nthreads()) Julia thread(s)...")

    gr = build_state_grid()

    # Define base policy regimes (baseline sigma_crit = 4.5%)
    p_myopic  = ModelParams(delta=0.65,  sigma_crit=0.045)
    p_forward = ModelParams(delta=0.985, sigma_crit=0.045)
    p_partial = ModelParams(delta=0.985, kappa0=0.011, kappa1=0.014, sigma_crit=0.045)
    p_rule    = ModelParams(delta=0.985, kappa0=0.005, kappa1=0.010, sigma_crit=0.045)

    shocks_mat = generate_crn_shocks(p_forward; n_sim=250, T_total=240, seed=2026)

    # --------------------------------------------------------------------------
    # A. Solve RI Fixed Points (Baseline sigma_crit = 4.5%)
    # --------------------------------------------------------------------------
    println("\n--- A. Solving Rational Inattention Fixed Points (Baseline σ_crit = 4.5%) ---")
    res_m     = solve_ri_fixed_point(p_myopic,  p_forward, gr, shocks_mat; gamma_init=0.5, label="1. Myopic (δ=0.65)")
    res_f     = solve_ri_fixed_point(p_forward, p_forward, gr, shocks_mat; gamma_init=0.5, label="2. Forward (δ=0.985)")
    res_p_lo  = solve_ri_fixed_point(p_partial, p_partial, gr, shocks_mat; gamma_init=0.0, label="3a. Partial Rule (low γ0)")
    res_p_hi  = solve_ri_fixed_point(p_partial, p_partial, gr, shocks_mat; gamma_init=0.9, label="3b. Partial Rule (high γ0)")
    res_r_lo  = solve_ri_fixed_point(p_rule,    p_rule,    gr, shocks_mat; gamma_init=0.0, label="4a. De-Salience (low γ0)")
    res_r_hi  = solve_ri_fixed_point(p_rule,    p_rule,    gr, shocks_mat; gamma_init=0.9, label="4b. De-Salience (high γ0)")

    # Print comprehensive RI Fixed-Point Table
    println("\n" * "="^118)
    println("ENDOGENOUS ATTENTION (RI) FIXED-POINT EQUILIBRIA  |  σ_crit = 4.5%  |  Common Social δ = 0.985")
    println("="^118)
    @printf("%-26s | %5s | %6s | %6s | %6s | %7s | %8s | %6s | %8s | %7s | %7s\n",
            "Policy Regime", "γ*", "p̃*(%)", "S_bar*", "σ_Δp%", "Freq%", "AvgJmp%",
            "Mean S", "AvgDist", "SocNPV", "Gain%")
    println("-"^118)

    base_npv = res_m.stats.npv_social
    rows = [
        ("1. Myopic Discretionary",    res_m),
        ("2. Forward-Looking Opt.",    res_f),
        ("3a. Partial Rule (γ0=0.0)",  res_p_lo),
        ("3b. Partial Rule (γ0=0.9)",  res_p_hi),
        ("4a. De-Salience (γ0=0.0)",   res_r_lo),
        ("4b. De-Salience (γ0=0.9)",   res_r_hi),
    ]
    for (name, r) in rows
        st = r.stats
        gain = (base_npv - st.npv_social) / base_npv * 100.0
        @printf("%-26s | %5.2f | %5.2f%% | %6.2f | %5.2f%% | %6.1f%% | %7.1f%% | %6.2f | %8.5f | %7.3f | %+6.1f%%\n",
                name, r.gamma, r.p_tilde * 100, r.S_bar, st.sigma_dp * 100,
                st.freq, st.mean_jump, st.mean_S, st.avg_dist, st.npv_social, gain)
    end
    println("="^118)

    # --------------------------------------------------------------------------
    # B. High-Vigilance Check (sigma_crit = 3.0%: Does bunching wake up households?)
    # --------------------------------------------------------------------------
    println("\n--- B. High-Vigilance Stress Test (σ_crit = 3.0% — Very Low Attention Cost) ---")
    p_m_hv = ModelParams(delta=0.65,  sigma_crit=0.030)
    p_f_hv = ModelParams(delta=0.985, sigma_crit=0.030)
    p_r_hv = ModelParams(delta=0.985, kappa0=0.005, kappa1=0.010, sigma_crit=0.030)

    hv_m = solve_ri_fixed_point(p_m_hv, p_f_hv, gr, shocks_mat; gamma_init=0.5, label="HV Myopic")
    hv_f = solve_ri_fixed_point(p_f_hv, p_f_hv, gr, shocks_mat; gamma_init=0.5, label="HV Forward")
    hv_r = solve_ri_fixed_point(p_r_hv, p_r_hv, gr, shocks_mat; gamma_init=0.5, label="HV De-Salience")

    # --------------------------------------------------------------------------
    # C. Trace Best-Response Curves & Generate Publication Plot
    # --------------------------------------------------------------------------
    println("\n--- C. Tracing Best-Response Attention Maps across γ ∈ [0, 1] ---")
    gamma_grid = collect(range(0.0, 1.0, length=21))

    sig_m = trace_volatility_curve(p_myopic,  p_forward, gr, shocks_mat, gamma_grid)
    sig_f = trace_volatility_curve(p_forward, p_forward, gr, shocks_mat, gamma_grid)
    sig_p = trace_volatility_curve(p_partial, p_partial, gr, shocks_mat, gamma_grid)
    sig_r = trace_volatility_curve(p_rule,    p_rule,    gr, shocks_mat, gamma_grid)

# Panel A: Fixed-point best-response map at baseline sigma_crit = 4.5%
    br_m_base = [implied_attention(s, 0.045) for s in sig_m]
    br_f_base = [implied_attention(s, 0.045) for s in sig_f]
    br_p_base = [implied_attention(s, 0.045) for s in sig_p]
    br_r_base = [implied_attention(s, 0.045) for s in sig_r]

    p1 = plot(gamma_grid, gamma_grid, ls=:dash, color=:black, lw=1.4, label="45° Line")
    plot!(p1, gamma_grid, br_m_base, lw=2.3, color=:crimson, label="Myopic (δ=0.65)")
    plot!(p1, gamma_grid, br_f_base, lw=2.0, color=:navy, ls=:dot, label="Forward (δ=0.985)")
    plot!(p1, gamma_grid, br_p_base, lw=2.0, color=:darkorange, ls=:dashdot, label="Partial Rule")
    plot!(p1, gamma_grid, br_r_base, lw=2.5, color=:teal, label="De-Salience Rule")
    plot!(p1,
        title = "A. RI Attention Fixed Point (σ_crit = 4.5%)",
        xlabel = "Conjectured Household Attention (γ)",
        ylabel = "Implied Optimal Attention γ*(σ_Δp)",
        xlim = (0, 1),
        ylim = (-0.05, 1.05),
        legend = :outerbottom,
        legend_column = 2,
        legendfontsize = 8,
        titlefontsize = 11,
        guidefontsize = 10,
        foreground_color_legend = nothing,
        background_color_legend = :transparent
    )

    # Panel B: Implied Price Volatility sigma_dp(gamma) + Critical Thresholds
    p2 = plot(gamma_grid, sig_m .* 100, lw=2.3, color=:crimson, label="Myopic (δ=0.65)")
    plot!(p2, gamma_grid, sig_f .* 100, lw=2.0, color=:navy, ls=:dot, label="Forward (δ=0.985)")
    plot!(p2, gamma_grid, sig_p .* 100, lw=2.0, color=:darkorange, ls=:dashdot, label="Partial Rule")
    plot!(p2, gamma_grid, sig_r .* 100, lw=2.5, color=:teal, label="De-Salience Rule")
    hline!(p2, [4.5], ls=:dash, color=:gray, lw=1.4, label="Baseline σ_crit (4.5%)")
    hline!(p2, [3.0], ls=:dot,  color=:black, lw=1.4, label="High-Vig. σ_crit (3.0%)")
    plot!(p2,
        title = "B. Policy-Induced Price Volatility σ_Δp(γ)",
        xlabel = "Household Attention State (γ)",
        ylabel = "Monthly Price Volatility σ_Δp (%)",
        xlim = (0, 1),
        ylim = (0, 11.5),
        legend = :outerbottom,
        legend_column = 2,
        legendfontsize = 8,
        titlefontsize = 11,
        guidefontsize = 10,
        foreground_color_legend = nothing,
        background_color_legend = :transparent
    )

    fig3 = plot(
        p1, p2,
        layout = (1, 2),
        size = (1280, 620),
        dpi = 300,
        left_margin = 7Plots.mm,
        right_margin = 6Plots.mm,
        top_margin = 5Plots.mm,
        bottom_margin = 12Plots.mm
    )
    savefig(fig3, "fig3_ri_fixed_point.png")
    println("Saved fig3_ri_fixed_point.png")
    @printf("Total runtime: %.1f seconds\n", time() - t_start)
end

main()