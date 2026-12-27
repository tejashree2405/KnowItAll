import os
import pandas as pd


def summarize_run(csv_path: str, label: str) -> dict:
    df = pd.read_csv(csv_path)
    n = len(df)
    if n != 25:
        print(f"Warning: {csv_path} has {n} rows (expected 25).")

    correct = pd.to_numeric(df["correctness"], errors="coerce")
    halluc = pd.to_numeric(df["hallucination"], errors="coerce")
    cite = pd.to_numeric(df["citation_correctness"], errors="coerce")
    latency = pd.to_numeric(df["response_time_seconds"], errors="coerce")

    peak_rss = (
        pd.to_numeric(df["run_peak_ollama_rss_mb"], errors="coerce").max()
        if "run_peak_ollama_rss_mb" in df.columns
        else float("nan")
    )

    return {
        "variant": label,
        "measurement_mode": "warm-run",
        "accuracy_pct": round((correct.fillna(0).sum() / max(n, 1)) * 100, 2),
        "strict_accuracy_pct": round(((correct == 1.0).sum() / max(n, 1)) * 100, 2),
        "partial_count": int((correct == 0.5).sum()),
        "citation_accuracy_pct": round(
            (cite.dropna().mean() * 100) if not cite.dropna().empty else 0.0, 2
        ),
        "hallucination_rate_pct": round((halluc.fillna(0).sum() / max(n, 1)) * 100, 2),
        "avg_response_time_sec": round(float(latency.mean()), 2),
        "peak_ollama_rss_mb": round(float(peak_rss), 2) if pd.notna(peak_rss) else None,
        "graded_rows": int(correct.notna().sum()),
    }


def main() -> None:
    baseline_path = os.path.join("evaluation", "baseline_results_graded.csv")
    variant_path = os.path.join("evaluation", "variant_350_results_graded.csv")
    out_path = os.path.join("evaluation", "comparison.csv")

    rows = [
        summarize_run(baseline_path, "baseline_500_words"),
        summarize_run(variant_path, "variant_350_words"),
    ]
    comp = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    comp.to_csv(out_path, index=False)
    print(comp.to_string(index=False))
    print(f"\nSaved comparison to {out_path}")


if __name__ == "__main__":
    main()