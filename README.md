# footballLLM

Closed-loop LLM-distilled synthetic data for football injury risk prediction.

The pipeline trains an XGBoost classifier on synthetic data, evaluates it
against a held-out real split, and folds **two feedback channels** —
knowledge gap (SHAP / structure) and utility gap (errors / boundary / ECE) —
back into the next round's LLM prompt. A single scalar `J` drives early
stopping. See `PLAN.md` for the full design.

## Quick start

```bash
bash setup_env.sh
conda activate footballllm

python scripts/01_prepare_data.py
python scripts/02_train_baseline.py
python scripts/03_run_loop.py --rounds 6 --feedback joint
python scripts/05_make_figures.py
```

Without an API key, set `LLM_PROVIDER=mock` to run the loop end-to-end with a
deterministic stub LLM. With a real key:

```bash
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY=...
export LLM_PROVIDER=anthropic       # or openai
```

## Layout

```
configs/   prompts/   data/{raw,processed,synthetic}/
src/footballllm/{data,generators,postprocess,models,feedback,metrics,pipeline,utils}/
scripts/   tests/   results/{runs,figures}/
lunwen/    # reference papers (do not modify)
```

See `CLAUDE.md` for the conventions Claude follows when editing this repo.

## License

MIT.
