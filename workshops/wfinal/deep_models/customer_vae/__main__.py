"""Full run without the notebook: sweep, selection, segments, checkpoint.

Run from workshops/wfinal:  python -m deep_models.customer_vae
"""

import time

from .config import CHECKPOINT, OUT_DIR, SEED
from .data import load_data
from .evaluation import run_sweep, select, summarize
from .segments import choose_k, fit_kmeans, k_table
from .train import encode, prepare, save_checkpoint


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prepared = prepare(load_data())
    runs, models, _ = run_sweep(prepared)
    runs.to_csv(OUT_DIR / "sweep_runs.csv", index=False)
    summary = summarize(runs)
    summary.to_csv(OUT_DIR / "sweep_summary.csv", index=False)
    chosen = select(summary)
    model, _ = models[(chosen["model"], SEED)]
    mu_fit = encode(model, *prepared["parts"]["fit"])
    mu_tune = encode(model, *prepared["parts"]["tune"])
    k = choose_k(k_table(mu_fit, mu_tune))
    km = fit_kmeans(mu_fit, k)
    save_checkpoint(model, prepared["prep"], CHECKPOINT,
                    segments={"k": k, "centers": km.cluster_centers_.tolist()},
                    extra={"selected": chosen, "selected_on": "tune"})
    print(summary.round(4).to_string(index=False))
    print(f"\nselected {chosen} | k={k} | saved {CHECKPOINT} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
