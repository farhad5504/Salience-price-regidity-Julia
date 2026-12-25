# Salience-price-regidity-Julia
# Salience-Driven Price Rigidity and Dynamic Salience Traps

Replication code in **Julia** for *"Salience-Driven Price Rigidity, Asymmetric Elasticity, and Dynamic Salience Traps"* by **Farhad Ebrahimian**.

This repository solves a non-convex two-dimensional dynamic pricing Bellman equation with endogenous product salience and a jump-induced attention threshold, extended with an outer **Rational Inattention (RI) fixed-point loop** mapping policy-induced price volatility to equilibrium household attention (building on Pfäuti, 2026, *AER*).

---

## Key Findings

1. **Salience Traps Persist Under Foresight:** Making a discretionary policymaker forward-looking ($\delta = 0.985$ vs. $\delta = 0.65$) cuts discounted social loss by **27.0%** via optimal overshooting, yet large episodic jumps ($\approx 33\%$) sustain high monthly price volatility ($\sigma_{\Delta p} = 9.49\%$), keeping households attentive ($\gamma^* = 0.77$) and locking the economy inside the salience trap.
2. **Self-Confirming Multiplicity Under Partial Reforms:** An intermediate reduction in fixed political/blame costs ($\kappa_0 = 0.011$) produces multiple self-confirming equilibria depending on initial household vigilance ($\gamma^* = 0.00$ with $8.0\%$ bunching vs. $\gamma^* = 0.58$ with $18.8\%$ jumps).
3. **Unique Low-Attention Equilibrium Under Institutional De-Salience:** Strong institutional de-salience ($\kappa_0 = 0.005$) eliminates multiplicity, converges globally to $\gamma^* = 0.00$ via exact bunching at the attention threshold, lowers discounted social loss by **84.2%**, and reduces fiscal distortion loss by **97.2%**.

---

## Summary of Rational Inattention Fixed-Point Results ($\sigma_{\text{crit}} = 4.5\%$)

| Policy Regime | $\gamma^*$ | $\tilde{p}^*$ | $\sigma_{\Delta p}$ | Freq. | Avg. Jump | Mean $S$ | Soc. NPV | Gain |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. Myopic Discretionary ($\delta=0.65$) | 0.76 | 4.56% | 9.26% | 9.3% | 31.8% | 0.89 | 0.978 | — |
| 2. Forward-Looking Optimal ($\delta=0.985$) | 0.77 | 4.51% | 9.49% | 9.1% | 33.0% | 0.88 | 0.714 | +27.0% |
| 3a. Partial Rule ($\kappa_0=0.011, \gamma_0=0.0$) | 0.00 | 8.00% | 3.87% | 37.4% | 8.0% | 0.15 | 0.306 | +68.7% |
| 3b. Partial Rule ($\kappa_0=0.011, \gamma_0=0.9$) | 0.58 | 5.41% | 6.90% | 16.0% | 18.8% | 0.78 | 0.406 | +58.5% |
| 4. Full De-Salience Rule ($\kappa_0=0.005$) | 0.00 | 8.00% | 3.87% | 37.4% | 8.0% | 0.15 | 0.155 | +84.2% |


## Replication Instructions

### Requirements

* **Julia** $\ge 1.9$
* Package: `Plots` (standard libraries used: `Base.Threads`, `Printf`, `Random`, `Statistics`)

### Setup & Execution

Install `Plots` once from the Julia REPL:

```julia
using Pkg
Pkg.add("Plots")

```

Run the baseline Bellman solver and the Rational Inattention fixed-point analysis with multithreading enabled:

```bash
julia -t auto solve_salience_bellman.jl
julia -t auto solve_salience_fixedpoint.jl

```

*Runtime benchmark:* `solve_salience_fixedpoint.jl` (250 common-random-numbers Monte Carlo paths $\times$ 240 months, warm-started VFI with Howard improvement, and 21-point best-response curves) executes in **~31 seconds** on 12 CPU threads.

---

## Citation & Contact

If you reference this working paper or code, please cite:

> Ebrahimian, Farhad, *"Salience-Driven Price Rigidity, Asymmetric Elasticity, and Dynamic Salience Traps"* (June 01, 2026). Available at SSRN: https://ssrn.com/abstract=7821418 or http://dx.doi.org/10.2139/ssrn.7821418

**Contact:** Farhad Ebrahimian — `Febrahimian@gmail.com`
