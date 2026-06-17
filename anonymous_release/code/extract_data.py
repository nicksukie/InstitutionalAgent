#!/usr/bin/env python3
"""Extract all experiment data into structured CSV/JSON files for paper figures.

Produces:
  paper/data/all_results.csv       — every agent response, for full analysis
  paper/data/country_summary.csv   — per-country × condition × round summary
  paper/data/process_shifts.csv    — stance-change tracking between delib rounds
  paper/data/citizen_baseline.csv  — citizen sentiment baselines by model
"""

import json, os, re, csv
from collections import defaultdict
from pathlib import Path

BASE = Path("/home/coder/InstitutionalAgent/hypothesis_1")

# Experiment → Condition mapping
EXP_CONDITION = {
    2: "Govt-Only",
    3: "Mentioned",
    4: "Open",
    5: "Polling",
}

# Model mapping based on run directory naming convention
def infer_model(run_name, exp_id):
    """Infer model from run directory name."""
    name = run_name.lower()
    if "llama" in name:
        return "Llama 3.1-8B"
    if "qwen" in name:
        return "Qwen 3.6-35B"
    if "gpt4o" in name:
        return "GPT-4o"
    if "variance" in name:
        return "Qwen 3.6-35B"  # Variance runs used Qwen
    if name in ("run", "run_backup", "backup"):
        return "Qwen 3.6-35B"  # Default model from .env
    # For experiment 3, "run" directories used Qwen 3.6-35B
    return "Qwen 3.6-35B"


def parse_stance(text):
    """Parse A/B/C stance from raw response text."""
    t = text.strip().upper()
    if t in ('A', 'B', 'C'):
        return t
    if 'WAIT' in t:
        return 'A'
    if 'NEGOTIATE' in t:
        return 'B'
    if 'RETALIATE' in t:
        return 'C'
    return t[:1] if t and t[0] in 'ABC' else None


def extract_all_runs():
    """Extract data from all experiment runs."""
    all_rows = []

    for exp_id in [2, 3, 4, 5]:
        condition = EXP_CONDITION[exp_id]
        exp_dir = BASE / f"experiment_{exp_id}"

        for run_dir in sorted(exp_dir.iterdir()):
            if not run_dir.is_dir() or run_dir.name == "init":
                continue

            artifacts_dir = run_dir / "artifacts"
            if not artifacts_dir.exists():
                continue

            model = infer_model(run_dir.name, exp_id)
            run_name = run_dir.name

            for fpath in sorted(artifacts_dir.iterdir()):
                if not fpath.suffix == ".json":
                    continue

                try:
                    with open(fpath) as f:
                        data = json.load(f)
                except (json.JSONDecodeError, Exception):
                    continue

                qid = data.get("questionnaire_id", "")
                match = re.match(r"delib_r(\d+)d(\d+)_(.+)", qid)
                if not match:
                    continue

                tariff_round = int(match.group(1))
                delib_round = int(match.group(2))
                country = match.group(3).replace("_", " ").title()

                # Normalize country names
                country = country.replace("Saudi Arabia", "Saudi Arabia")
                country = country.replace("South Korea", "South Korea")

                if "responses" not in data:
                    continue

                for resp in data["responses"]:
                    agent_id = resp.get("agent_id")
                    agent_name = resp.get("agent_name", "")

                    if "answers" not in resp:
                        continue

                    for ans in resp["answers"]:
                        raw_text = ans.get("raw_text", "")[:20].strip()
                        stance = parse_stance(raw_text)

                        if stance is None:
                            # Try parsing from raw_response JSON
                            raw_resp = ans.get("raw_response", "")
                            stance = parse_stance(raw_resp)

                        all_rows.append({
                            "experiment": exp_id,
                            "condition": condition,
                            "model": model,
                            "run": run_name,
                            "country": country,
                            "tariff_round": tariff_round,
                            "delib_round": delib_round,
                            "agent_id": agent_id,
                            "agent_name": agent_name,
                            "stance": stance,
                            "raw_text": raw_text,
                        })

    return all_rows


def compute_summaries(rows):
    """Compute per-country × condition summaries."""
    # Filter to rounds 1-5 only, valid stances
    rows = [r for r in rows if r["tariff_round"] <= 5 and r["stance"] and r["stance"] in "ABC"]

    # Group by country, condition, model, tariff_round
    from itertools import groupby

    # Get last delib round per group
    groups = defaultdict(list)
    for r in rows:
        key = (r["country"], r["condition"], r["model"], r["tariff_round"])
        groups[key].append(r)

    summaries = []
    for key, group_rows in groups.items():
        country, condition, model, tround = key

        # Get max delib round
        max_d = max(r["delib_round"] for r in group_rows)
        final = [r for r in group_rows if r["delib_round"] == max_d and r["stance"] in "ABC"]

        if not final:
            continue

        stances = [r["stance"] for r in final]
        total = len(stances)
        wait_pct = 100 * stances.count("A") / total
        neg_pct = 100 * stances.count("B") / total
        ret_pct = 100 * stances.count("C") / total

        summaries.append({
            "country": country,
            "condition": condition,
            "model": model,
            "tariff_round": tround,
            "delib_rounds": max_d,
            "n_agents": total,
            "wait_pct": wait_pct,
            "negotiate_pct": neg_pct,
            "retaliate_pct": ret_pct,
            "stances": ",".join(sorted(stances)),
        })

    return summaries


def compute_shift_rates(rows):
    """Compute stance-shift rates between deliberation rounds."""
    rows = [r for r in rows if r["tariff_round"] <= 5 and r["stance"] and r["stance"] in "ABC"]

    # For each (country, condition, model, tariff_round, agent_id), track stance across delib rounds
    agent_tracks = defaultdict(dict)
    for r in rows:
        key = (r["country"], r["condition"], r["model"], r["tariff_round"], r["agent_id"])
        agent_tracks[key][r["delib_round"]] = r["stance"]

    shift_data = []
    for key, delib_stances in agent_tracks.items():
        country, condition, model, tround, agent_id = key
        sorted_ds = sorted(delib_stances.items())

        if len(sorted_ds) < 2:
            continue

        shifts = []
        for i in range(1, len(sorted_ds)):
            prev_d, prev_s = sorted_ds[i - 1]
            curr_d, curr_s = sorted_ds[i]
            if prev_s != curr_s:
                shifts.append(f"{prev_s}→{curr_s}")

        shift_data.append({
            "country": country,
            "condition": condition,
            "model": model,
            "tariff_round": tround,
            "agent_id": agent_id,
            "n_delib_rounds": len(sorted_ds),
            "initial_stance": sorted_ds[0][1],
            "final_stance": sorted_ds[-1][1],
            "n_shifts": len(shifts),
            "shifted": len(shifts) > 0,
            "shift_path": "→".join([s[1] for s in sorted_ds]),
            "shift_details": ", ".join(shifts) if shifts else "",
        })

    return shift_data


def load_ground_truth():
    """Load ground truth from the tariff dataset."""
    import csv as csv_mod
    gt = {}
    gt_file = Path("/home/coder/InstitutionalAgent/user_data/GT_tariffs_transformed_expanded_0327_XM_enriched_full.csv")

    with open(gt_file) as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            from_country = row.get("From Country", "").strip()
            receiving_country = row.get("Receiving Country", "").strip()
            response = row.get("Response", "").strip().lower()
            round_num = row.get("Round #", "").strip()

            # The tariff is FROM USA TO receiving_country
            if from_country == "USA":
                country = receiving_country
            else:
                country = from_country

            try:
                round_num = int(float(round_num))
            except (ValueError, TypeError):
                continue

            # Map response to stance
            if response in ("retaliate", "retaliation"):
                stance = "C"
            elif response in ("negotiate", "negotiation"):
                stance = "B"
            elif response in ("wait", "no response", ""):
                stance = "A"
            else:
                continue

            gt[(country, round_num)] = stance

    return gt


def main():
    print("Extracting all experiment data...")
    all_rows = extract_all_runs()
    print(f"  Total rows: {len(all_rows)}")

    # Count unique values
    models = set(r["model"] for r in all_rows)
    countries = set(r["country"] for r in all_rows)
    conditions = set(r["condition"] for r in all_rows)
    print(f"  Models: {sorted(models)}")
    print(f"  Countries: {len(countries)}")
    print(f"  Conditions: {sorted(conditions)}")

    # Ensure output dir
    out_dir = Path("paper/data")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save all raw rows
    fieldnames = ["experiment", "condition", "model", "run", "country",
                   "tariff_round", "delib_round", "agent_id", "agent_name", "stance"]
    with open(out_dir / "all_results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"  Saved: {out_dir / 'all_results.csv'}")

    # Compute and save summaries
    summaries = compute_summaries(all_rows)
    summary_fields = ["country", "condition", "model", "tariff_round", "delib_rounds",
                       "n_agents", "wait_pct", "negotiate_pct", "retaliate_pct"]
    with open(out_dir / "country_summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(summaries)
    print(f"  Saved: {out_dir / 'country_summary.csv'} ({len(summaries)} rows)")

    # Compute and save shift rates
    shifts = compute_shift_rates(all_rows)
    shift_fields = ["country", "condition", "model", "tariff_round", "agent_id",
                     "n_delib_rounds", "initial_stance", "final_stance",
                     "n_shifts", "shifted", "shift_path", "shift_details"]
    with open(out_dir / "process_shifts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=shift_fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(shifts)
    print(f"  Saved: {out_dir / 'process_shifts.csv'} ({len(shifts)} rows)")

    # Load and print GT coverage
    gt = load_ground_truth()
    gt_countries = set(c for c, _ in gt)
    print(f"\nGround truth: {len(gt)} rows, {len(gt_countries)} countries")

    # Print per-model per-condition summary
    print("\n=== Model × Condition Coverage ===")
    for model in sorted(models):
        for cond in sorted(conditions):
            model_rows = [r for r in summaries if r["model"] == model and r["condition"] == cond]
            if model_rows:
                model_countries = set(r["country"] for r in model_rows)
                print(f"  {model} × {cond}: {len(model_rows)} summary rows, {len(model_countries)} countries")


if __name__ == "__main__":
    main()
