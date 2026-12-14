using Base.Threads
using Printf
using Random
using Statistics
using Plots

# ==============================================================================
# 1. MODEL PARAMETERS (Immutable & Type-Stable for C-Speed Loops)
# ==============================================================================
Base.@kwdef struct ModelParams
    phi::Float64    = 1.0      # Fiscal / efficiency distortion weight
    eps::Float64    = 0.25     # Base economic price elasticity (e.g., gasoline)
    kappa0::Float64 = 0.025    # Fixed salience/political cost parameter
    kappa1::Float64 = 0.020    # Marginal salience/political cost parameter
    S_bar::Float64  = 0.20     # Intrinsic (structural) salience floor
    rho::Float64    = 0.96     # Monthly salience memory persistence (~17m half-life)
    theta::Float64  = 3.50     # Salience trauma sensitivity to large jumps
    p_tilde::Float64 = 0.07    # Attention threshold (7% monthly jump triggers trauma)
    delta::Float64  = 0.985    # Policymaker discount factor (monthly)
    # Discrete monthly inflation shock distribution (mean = 3%/month)
    pi_shocks::NTuple{3, Float64} = (0.02, 0.03, 0.04)
    pi_probs::NTuple{3, Float64}  = (0.25, 0.50, 0.25)
end

struct GridSpec
    g_grid::Vector{Float64}
    S_grid::Vector{Float64}
    dp_grid::Vector{Float64}
    g_min::Float64
    g_max::Float64
    dg::Float64
    ng::Int
    S_min::Float64
    S_max::Float64
    dS::Float64
    nS::Int
end

function build_grids(p::ModelParams; ng=111, nS=41, g_min=-0.20, g_max=1.10)
    g_grid = collect(range(g_min, g_max, length=ng))
    S_grid = collect(range(p.S_bar, 1.0, length=nS))

    # Split control grid: 0 (freeze), sub-threshold (<= p_tilde), super-threshold (> p_tilde)
    dp_sub   = collect(range(0.005, p.p_tilde, length=20))
    dp_super = collect(range(p.p_tilde + 0.005, 1.15, length=115))
    dp_grid  = vcat([0.0], dp_sub, dp_super)

    return GridSpec(
        g_grid, S_grid, dp_grid,
        g_min, g_max, (g_max - g_min) / (ng - 1), ng,
        p.S_bar, 1.0, (1.0 - p.S_bar) / (nS - 1), nS
    )
end

# ==============================================================================
# 2. FAST O(1) BILINEAR INTERPOLATION & BELLMAN EVALUATION
# ==============================================================================
@inline function bilinear_interp(V::Matrix{Float64}, gr::GridSpec, g::Float64, S::Float64)
    # Locate g index and weight
    if g <= gr.g_min
        ig, wg = 1, 0.0
    elseif g >= gr.g_max
        ig, wg = gr.ng - 1, 1.0
    else
        pos_g = (g - gr.g_min) / gr.dg
        ig = min(floor(Int, pos_g) + 1, gr.ng - 1)
        wg = pos_g - (ig - 1)
    end

    # Locate S index and weight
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
                             V::Matrix{Float64}, gr::GridSpec, p::ModelParams)
    dist_loss, pol_loss = flow_loss(g, S, dp, p)
    S_next = next_salience(S, dp, p)

    ev = 0.0
    @inbounds for k in eachindex(p.pi_shocks)
        ev += p.pi_probs[k] * bilinear_interp(V, gr, g - dp + p.pi_shocks[k], S_next)
    end
    return dist_loss + pol_loss + p.delta * ev
end

# ==============================================================================
# 3. MODIFIED POLICY ITERATION (VFI + HOWARD ACCELERATION)
# ==============================================================================
function solve_bellman(p::ModelParams, gr::GridSpec;
                       tol=1e-6, max_iter=300, howard_steps=15, label="Model")
    V        = zeros(Float64, gr.ng, gr.nS)
    V_new    = similar(V)
    dp_star  = zeros(Float64, gr.ng, gr.nS)

    t0 = time()
    diff = Inf
    iter = 0

    while diff > tol && iter < max_iter
        iter += 1

        # Step A: Bellman Optimality Update (Parallelized over S grid)
        @threads for iS in 1:gr.nS
            S = gr.S_grid[iS]
            @inbounds for ig in 1:gr.ng
                g = gr.g_grid[ig]
                best_val = Inf
                best_dp  = 0.0
                for dp in gr.dp_grid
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

        # Step B: Howard Policy Evaluation Steps (Huge speedup for high delta)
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

    @printf("[%-30s] Converged in %3d MPI iters (diff = %.2e) in %.2f sec\n",
            label, iter, diff, time() - t0)
    return V, dp_star
end

# ==============================================================================
# 4. SIMULATION & SOCIAL WELFARE EVALUATION
# ==============================================================================
function simulate_path(dp_policy::Matrix{Float64}, gr::GridSpec,
                       p_eval::ModelParams, shocks::Vector{Float64};
                       g0=0.05, S0=0.55)
    T = length(shocks)
    g_path    = zeros(T)
    S_path    = zeros(T)
    dp_path   = zeros(T)
    dist_path = zeros(T)
    pol_path  = zeros(T)

    g, S = g0, S0
    for t in 1:T
        # Nearest-grid lookup for discontinuous jump policy (avoids smearing freeze boundary)
        ig = clamp(round(Int, (g - gr.g_min) / gr.dg) + 1, 1, gr.ng)
        iS = clamp(round(Int, (S - gr.S_min) / gr.dS) + 1, 1, gr.nS)
        dp = dp_policy[ig, iS]

        d_loss, p_loss = flow_loss(g, S, dp, p_eval)

        g_path[t]    = g
        S_path[t]    = S
        dp_path[t]   = dp
        dist_path[t] = d_loss
        pol_path[t]  = p_loss

        # State transitions
        S = next_salience(S, dp, p_eval)
        g = g - dp + shocks[t]
    end

    return (g=g_path, S=S_path, dp=dp_path, dist=dist_path, pol=pol_path)
end

function evaluate_welfare_mc(dp_policy::Matrix{Float64}, gr::GridSpec,
                             p_eval::ModelParams;
                             delta_social=0.985, n_sim=400, T=120,
                             g0=0.05, S0=0.55, seed=2026)
    rng = MersenneTwister(seed)
    disc_vec = [delta_social^(t - 1) for t in 1:T]

    freqs, mean_jumps, max_jumps, mean_S = Float64[], Float64[], Float64[], Float64[]
    avg_dist, avg_pol, npv_social        = Float64[], Float64[], Float64[]

    # Cumulative probabilities for sampling discrete shocks
    cdf = cumsum(collect(p_eval.pi_probs))

    for _ in 1:n_sim
        shocks = Vector{Float64}(undef, T)
        for t in 1:T
            u = rand(rng)
            idx = findfirst(x -> u <= x, cdf)
            shocks[t] = p_eval.pi_shocks[idx]
        end

        sim = simulate_path(dp_policy, gr, p_eval, shocks; g0=g0, S0=S0)
        jumps = sim.dp[sim.dp .> 0.0]

        push!(freqs, mean(sim.dp .> 0.0) * 100.0)
        push!(mean_jumps, isempty(jumps) ? 0.0 : mean(jumps) * 100.0)
        push!(max_jumps,  isempty(jumps) ? 0.0 : maximum(jumps) * 100.0)
        push!(mean_S, mean(sim.S))
        push!(avg_dist, mean(sim.dist))
        push!(avg_pol,  mean(sim.pol))
        push!(npv_social, sum(disc_vec .* (sim.dist .+ sim.pol)))
    end

    return (
        freq       = mean(freqs),
        mean_jump  = mean(mean_jumps),
        max_jump   = mean(max_jumps),
        mean_S     = mean(mean_S),
        avg_dist   = mean(avg_dist),
        avg_pol    = mean(avg_pol),
        avg_total  = mean(avg_dist) + mean(avg_pol),
        npv_social = mean(npv_social),
    )
end

# ==============================================================================
# 5. MAIN EXECUTION: SOLVE THREE REGIMES, PLOT & PRINT WELFARE TABLE
# ==============================================================================
function main()
    println("Running on $(nthreads()) Julia thread(s)...")

    # Define the 3 policy regimes
    p_myopic  = ModelParams(delta=0.65)                                 # Short-sighted policymaker
    p_forward = ModelParams(delta=0.985)                                # Forward-looking policymaker
    p_rule    = ModelParams(delta=0.985, kappa0=0.005, kappa1=0.010)    # De-salience institutional rule (80% lower kappa0)

    gr = build_grids(p_forward)

    # Solve Bellman equations
    _, dp_myopic  = solve_bellman(p_myopic,  gr; label="1. Myopic (delta=0.65)")
    _, dp_forward = solve_bellman(p_forward, gr; label="2. Forward (delta=0.985)")
    _, dp_rule    = solve_bellman(p_rule,    gr; label="3. De-Salience Rule")

    # --------------------------------------------------------------------------
    # FIGURE 1: Optimal Policy Heatmaps (Inaction Band vs. Jump Region)
    # --------------------------------------------------------------------------
    # Transpose dp_star so x = g_grid, y = S_grid
 # --------------------------------------------------------------------------
    # FIGURE 1: Optimal Policy Heatmaps (Inaction Band vs. Jump Region)
    # --------------------------------------------------------------------------
    clim_max = max(maximum(dp_myopic), maximum(dp_forward)) * 100.0

    h1 = heatmap(
        gr.g_grid .* 100, gr.S_grid, permutedims(dp_myopic) .* 100;
        title = "A. Myopic Policymaker (δ = 0.65)",
        xlabel = "Accumulated Price Gap g (%)",
        ylabel = "Salience State (S)",
        colorbar_title = " \nΔp* (%)",
        titlefontsize = 11,
        guidefontsize = 10,
        tickfontsize = 9,
        c = :inferno,
        clim = (0, clim_max),
        right_margin = 10Plots.mm
    )
    h2 = heatmap(
        gr.g_grid .* 100, gr.S_grid, permutedims(dp_forward) .* 100;
        title = "B. Forward-Looking Policymaker (δ = 0.985)",
        xlabel = "Accumulated Price Gap g (%)",
        ylabel = "Salience State (S)",
        colorbar_title = " \nΔp* (%)",
        titlefontsize = 11,
        guidefontsize = 10,
        tickfontsize = 9,
        c = :inferno,
        clim = (0, clim_max),
        right_margin = 10Plots.mm
    )
    fig1 = plot(
        h1, h2,
        layout = (1, 2),
        size = (1300, 500),
        dpi = 300,
        left_margin = 6Plots.mm,
        bottom_margin = 6Plots.mm,
        top_margin = 4Plots.mm
    )
    savefig(fig1, "fig1_policy_heatmap.png")
    println("Saved fig1_policy_heatmap.png")

    # --------------------------------------------------------------------------
    # FIGURE 2: 60-Month Simulated Paths Under Identical Inflation Shocks
    # --------------------------------------------------------------------------
    T_plot = 60
    common_shocks = fill(0.03, T_plot) # Clean 3%/month baseline shock path
    sim_m = simulate_path(dp_myopic,  gr, p_myopic,  common_shocks; g0=0.05, S0=0.55)
    sim_f = simulate_path(dp_forward, gr, p_forward, common_shocks; g0=0.05, S0=0.55)
    sim_r = simulate_path(dp_rule,    gr, p_rule,    common_shocks; g0=0.05, S0=0.55)
    months = 1:T_plot

    g_min_p = minimum(vcat(sim_m.g, sim_f.g, sim_r.g)) * 100 - 4.0
    g_max_p = maximum(vcat(sim_m.g, sim_f.g, sim_r.g)) * 100 + 6.0
    dp_max_p = maximum(vcat(sim_m.dp, sim_f.dp, sim_r.dp)) * 100 + 5.0

    pA = plot(months, sim_m.g .* 100, lw=2.2, color=:crimson, label="Myopic (δ=0.65)")
    plot!(pA, months, sim_f.g .* 100, lw=2.2, color=:navy,    label="Forward-Looking (δ=0.985)")
    plot!(pA, months, sim_r.g .* 100, lw=2.0, color=:teal, ls=:dash, label="De-Salience Rule")
    plot!(pA,
        title = "A. Accumulated Price Gap (g_t)",
        ylabel = "Gap (%)",
        xlim = (1, T_plot),
        ylim = (g_min_p, g_max_p),
        legend = :outerbottom,
        legend_columns = 3,
        legendfontsize = 8,
        titlefontsize = 11,
        guidefontsize = 10,
        foreground_color_legend = :gray70,
        background_color_legend = :white
    )

    pB = plot(months, sim_m.S, lw=2.2, color=:crimson, label="Myopic (δ=0.65)")
    plot!(pB, months, sim_f.S, lw=2.2, color=:navy,    label="Forward-Looking (δ=0.985)")
    plot!(pB, months, sim_r.S, lw=2.0, color=:teal, ls=:dash, label="De-Salience Rule")
    hline!(pB, [p_forward.S_bar], ls=:dot, color=:gray, lw=1.5, label="Intrinsic Floor (S_bar)")
    plot!(pB,
        title = "B. Endogenous Salience Trajectory (S_t)",
        ylabel = "Salience (S)",
        xlim = (1, T_plot),
        ylim = (0.15, 1.06),
        legend = :outerbottom,
        legend_columns = 4,
        legendfontsize = 8,
        titlefontsize = 11,
        guidefontsize = 10,
        foreground_color_legend = :gray70,
        background_color_legend = :white
    )

    pC = plot(months, sim_m.dp .* 100, lw=2.0, color=:crimson, marker=:circle, ms=2.5, label="Myopic (δ=0.65)")
    plot!(pC, months, sim_f.dp .* 100, lw=1.8, color=:navy,    marker=:diamond, ms=2.5, label="Forward-Looking (δ=0.985)")
    plot!(pC, months, sim_r.dp .* 100, lw=1.8, color=:teal, ls=:dash, label="De-Salience Rule")
    hline!(pC, [p_forward.p_tilde * 100], ls=:dash, color=:black, lw=1.5, label="Trauma Threshold (p̃ = 7%)")
    plot!(pC,
        title = "C. Discrete Price Adjustments (Δp_t)",
        xlabel = "Month",
        ylabel = "Adjustment (%)",
        xlim = (1, T_plot),
        ylim = (-1.0, dp_max_p),
        legend = :outerbottom,
        legend_columns = 4,
        legendfontsize = 8,
        titlefontsize = 11,
        guidefontsize = 10,
        foreground_color_legend = :gray70,
        background_color_legend = :white
    )

    fig2 = plot(
        pA, pB, pC,
        layout = (3, 1),
        size = (1050, 1020),
        dpi = 300,
        left_margin = 6Plots.mm,
        right_margin = 6Plots.mm,
        top_margin = 4Plots.mm,
        bottom_margin = 6Plots.mm
    )
    savefig(fig2, "fig2_simulation_paths.png")
    println("Saved fig2_simulation_paths.png")

    # --------------------------------------------------------------------------
    # TABLE: Monte Carlo Welfare Comparison (Evaluated at Common Social δ=0.985)
    # --------------------------------------------------------------------------
    # Note: Both Myopic and Forward-Looking are evaluated under the SAME true structural
    # parameters (p_forward) and common social discount factor (0.985) for apples-to-apples welfare.
    w_m = evaluate_welfare_mc(dp_myopic,  gr, p_forward; delta_social=0.985)
    w_f = evaluate_welfare_mc(dp_forward, gr, p_forward; delta_social=0.985)
    w_r = evaluate_welfare_mc(dp_rule,    gr, p_rule;    delta_social=0.985)

    println("\n" * "="^104)
    println("MONTE CARLO POLICY & WELFARE COMPARISON (400 paths × 120 months | Common Social δ = 0.985)")
    println("="^104)
    @printf("%-28s | %7s | %8s | %8s | %6s | %9s | %10s | %9s\n",
            "Policy Regime", "Freq(%)", "AvgJump%", "MaxJump%", "Mean S",
            "FlowLoss", "Social NPV", "Gain(%)")
    println("-"^104)

    for (name, w) in [
        ("1. Myopic Discretionary",  w_m),
        ("2. Forward-Looking Opt.",  w_f),
        ("3. De-Salience Rule",      w_r),
    ]
        gain = (w_m.npv_social - w.npv_social) / w_m.npv_social * 100.0
        @printf("%-28s | %6.1f%% | %7.1f%% | %7.1f%% | %6.2f | %9.4f | %10.3f | %+8.1f%%\n",
                name, w.freq, w.mean_jump, w.max_jump, w.mean_S,
                w.avg_total, w.npv_social, gain)
    end
    println("="^104)
end

main()