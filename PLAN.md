# PLAN.md — LLM-distilled Synthetic Tabular Data

Updated 2026-05-08 after completing 2 rounds of ablation experiments (40+ runs).

## 1. Research question

Can a frontier LLM's **world-knowledge prior** replace or augment statistical
learning (TVAE/CTGAN) for tabular data synthesis when n is small?

**Core claim**: LLMs emit a human-readable parametric generation policy (per-cell
means, stds, correlations) whose SHAP feature-importance structure is
consistently closer to real data than TVAE's latent-space synthesis. This
introduces a new *interpretability–utility Pareto frontier*: you can trade AUC
for SHAP fidelity, and the LLM-TVAE mixup lets you pick any point along it.

## 2. What we've done

| Layer | Status |
|-------|--------|
| LLM zero-shot spec generator (DeepSeek V3) | Done |
| Local Gaussian-copula sampler | Done |
| Dual-channel feedback (K: SHAP+corr, U: error clusters) | Done |
| Closed-loop iteration with trust region | Done |
| GAM-based early stopping | Done |
| K/U split trust region | Done |
| 4 feedback modes × 5 seeds × 10 rounds ablation | Done |
| Mixup generator (LLM + TVAE convex combination) | Done (`--generator mixup --mixup-lambda X`) |
| Pareto frontier sweep script | Done (`scripts/06_pareto_sweep.py`) |

## 3. Key experimental results (2026-05-08)

### Baselines (football injury data, n=800)

| Variant | ρ (SHAP) | AUC | ECE | J |
|---------|----------|-----|-----|---|
| Real (ceiling) | 1.000 | 0.979 | 0.041 | 0.982 |
| TVAE | 0.580 | 0.926 | 0.140 | 0.788 |
| LLM zero-shot (R0 mean) | 0.673 | 0.857 | 0.269 | 0.761 |

### Ablation: feedback mode comparison (5 seeds, best round)

| Mode | Best J | Best ρ | Best AUC | Mean J | Notes |
|------|--------|--------|----------|--------|-------|
| k_only | 0.934 | 0.890 | 0.965 | 0.806 | One seed hit all-time best |
| u_only | 0.822 | 0.808 | 0.927 | 0.754 | Most stable |
| joint | 0.807 | 0.835 | 0.901 | 0.761 | K/U split TR helps |
| alternating | 0.799 | 0.688 | 0.866 | 0.741 | Underperforms single-channel |

### Key finding

**LLM consistently beats TVAE on SHAP fidelity (ρ 0.67–0.89 vs 0.58).**
The closed-loop feedback can improve further in some seeds (k_only seed1
ρ=0.89, AUC=0.96) but is not stable — best_round=0 in ~50% of runs.

The **K/U split trust region** improved ECE across all modes (−34% vs
uniform TR) and enabled joint mode trajectories that recover from mid-run
collapses.

## 4. Paper direction

### Target: "The Interpretability–Utility Frontier in LLM-Distilled Synthetic Tabular Data"

**Three contributions:**

1. **LLM-as-statistical-spec-generator** — a new paradigm: LLM emits
   JSON parametric spec → local copula sampler generates rows. LLMs are bad
   at exact distribution sampling ("Bad Dice Players", 2026); our architecture
   works around this by offloading precision to the local sampler.

2. **SHAP fidelity as a first-class evaluation metric** for synthetic tabular
   data. Standard metrics (KS, DCR, TSTR AUC) miss feature-attribution
   drift. Our J metric combines ρ, AUC, ECE, and Σ structure into a single
   scalar that captures both fidelity and utility.

3. **Interpretability–utility Pareto frontier** — mixup between LLM-generated
   and TVAE-generated data creates a continuous trade-off curve. Domain experts
   can pick the operating point, and the LLM-emitted spec is *human-readable*.

### Negative result (included honestly)

Closed-loop LLM feedback is unreliable: LLMs read SHAP/ECE statistics poorly
and drift away from good solutions. This is consistent with emerging literature
on LLM numerical reasoning limits.

## 5. Experiments still needed

### Must-do (for paper submission)

1. **Pareto frontier sweep** — `python scripts/06_pareto_sweep.py`
   Runs mixup at λ ∈ {0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0} × 5 seeds × 10 rounds.
   Produces the money figure: ρ vs AUC with TVAE on left, LLM on right.

2. **Second dataset** — UCI Heart Disease (n=303) or Pima Indians Diabetes (n=768).
   Run the full pipeline (LLM zero-shot + TVAE baseline + u_only loop) to show
   the ρ advantage is not football-specific.

3. **Interpretability case study** — pick one LLM spec, show the top-5 SHAP
   features and how the spec's cell means encode the same domain knowledge.
   Contrast with TVAE's opaque latent space.

### Nice-to-have

4. **CTGAN baseline** — one-line addition (SDV already installed), zero-cost
   extra baseline.
5. **GAM early-stop curves** — plot J(round) with 95% CI across seeds,
   mirroring Yamaguchi (2025) analysis.

## 6. Run commands (complete pipeline)

```bash
# ---- Setup (once) ----
bash setup_env.sh
conda activate footballllm
export DEEPSEEK_API_KEY=sk-...

# ---- Data prep + baselines ----
python scripts/01_prepare_data.py
python scripts/02_train_baseline.py

# ---- Single run (debug / quick test) ----
python scripts/03_run_loop.py --rounds 10 --feedback joint

# ---- Full ablation (4 modes × 5 seeds) ----
python scripts/04_run_ablations.py --seeds 0 1 2 3 4 --feedback joint k_only u_only alternating

# ---- Pareto sweep (mixup λ sweep) ----
python scripts/06_pareto_sweep.py --feedback u_only --seeds 0 1 2 3 4

# ---- Figures ----
python scripts/05_make_figures.py
```

## 7. Repo layout

```
configs/             base.yaml, experiment.yaml, llm.yaml
data/raw/            real data.csv (800 rows)
prompts/             system.j2 + round_template.j2 (K/U split trust region)
src/footballllm/
  data/              schema, splits
  generators/        base, tvae, llm, mixup, sampler, llm_clients
  postprocess/       constraints (BMI, ranges, NaN guard)
  models/            XGBoost wrapper
  feedback/          shap_gap, structure_gap, error_mining, prompt_builder
  metrics/           utility, fidelity, calibration, joint (J)
  pipeline/          round, loop, early_stop (GAM inverted-U)
  utils/             logging, seed, io
scripts/
  01_prepare_data.py
  02_train_baseline.py
  03_run_loop.py         (single run, supports --generator mixup --mixup-lambda)
  04_run_ablations.py    (multi-seed × multi-feedback sweep)
  05_make_figures.py
  06_pareto_sweep.py     (mixup λ sweep for Pareto frontier)
tests/               pytest unit tests
results/runs/        per-run artifacts (ignored by git)
lunwen/              reference PDFs (DO NOT MODIFY)
```
