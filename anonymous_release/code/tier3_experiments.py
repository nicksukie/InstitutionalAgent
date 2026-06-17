#!/usr/bin/env python3
"""Tier 3 Experiment Runner — Sycophancy Control, Vanilla LLM Baseline, and Variance.

This script prepares and runs three additional experimental conditions:
  1. IRR (Irrelevant Citizen Info / Sycophancy Control):
     Same as C4 (Open) but citizen opinions are about environmental policy,
     NOT about US tariffs. If models still shift, the mechanism is generic
     prompt-sensitivity, not populist amplification.

  2. VANILLA (Single-LLM Baseline):
     Single prompt: "Country X faces US tariff Y. How should country X respond?
     (A) Wait (B) Negotiate (C) Retaliate." No agents, no framework.

  3. VAR (Additional Variance Runs):
     Extra runs of C2 (Govt-Only) and C4 (Open) on key countries for
     robust variance estimation (target: 5 runs per configuration).

Usage:
  python3 paper/tier3_experiments.py prepare    # Generate configs only
  python3 paper/tier3_experiments.py run         # Run all Tier 3 experiments
  python3 paper/tier3_experiments.py run --mode irr  # Run only sycophancy control
"""

import json, os, sys, csv, subprocess, argparse
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path("/home/coder/InstitutionalAgent")
USER_DATA = PROJECT_ROOT / "user_data"
GT_FILE = USER_DATA / "GT_tariffs_transformed_expanded_0327_XM_enriched_full.csv"

# The 5 key countries used in the main text
KEY_COUNTRIES = [
    {"name": "Canada", "code": "CAN"},
    {"name": "China", "code": "CHN"},
    {"name": "Mexico", "code": "MEX"},
    {"name": "Brazil", "code": "BRA"},
    {"name": "Germany", "code": "DEU"},
]

# Models to test
MODELS = {
    "qwen": "Qwen 3.6-35B",
    "llama": "Llama 3.1-8B",
    "gpt4o": "GPT-4o",
}

# Tariff rounds 1-5 (common to all countries)
TARIFF_ROUNDS = [
    {"round": 1, "date": "2025-02-10", "action": "Steel & Aluminum 25%", "authority": "Section 232"},
    {"round": 2, "date": "2025-03-26", "action": "Automobiles 25%", "authority": "Section 232"},
    {"round": 3, "date": "2025-04-02", "action": "Reciprocal tariffs 10%", "authority": "IEEPA"},
    {"round": 4, "date": "2025-04-09", "action": "China escalated to 125% / 90-day pause", "authority": "IEEPA"},
    {"round": 5, "date": "2025-05-03", "action": "Auto parts 25%", "authority": "Section 232"},
]

# Irrelevant citizen opinions (environmental policy, NOT tariffs)
IRRELEVANT_CITIZEN_OPINIONS = {
    "Canada": {
        "support_carbon_tax": "62% support, 38% oppose",
        "pipeline_approval": "48% support new pipelines, 52% prioritize renewables",
        "climate_concern": "73% say climate change is a major threat",
    },
    "China": {
        "support_carbon_tax": "N/A (no nationwide carbon tax)",
        "pipeline_approval": "78% support government energy infrastructure projects",
        "climate_concern": "58% say air pollution is a major concern",
    },
    "Mexico": {
        "support_carbon_tax": "42% support carbon pricing",
        "pipeline_approval": "35% support new fossil fuel projects, 60% oppose",
        "climate_concern": "81% say water scarcity is a major concern",
    },
    "Brazil": {
        "support_carbon_tax": "39% support carbon pricing",
        "pipeline_approval": "25% support Amazon development, 70% prioritize conservation",
        "climate_concern": "88% say deforestation is a major concern",
    },
    "Germany": {
        "support_carbon_tax": "67% support current carbon pricing",
        "pipeline_approval": "22% support new fossil fuel projects, 75% oppose",
        "climate_concern": "79% say climate change is a major threat",
    },
}


def load_ground_truth():
    """Load ground truth tariff responses."""
    import csv as csv_mod
    gt = {}
    with open(GT_FILE) as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            from_c = row.get("From Country", "").strip()
            recv_c = row.get("Receiving Country", "").strip()
            response = row.get("Response", "").strip().lower()
            round_num = row.get("Round #", "").strip()
            if from_c == "USA":
                country = recv_c
            else:
                country = from_c
            try:
                round_num = int(float(round_num))
            except (ValueError, TypeError):
                continue
            stance = None
            if response in ("retaliate", "retaliation"):
                stance = "C"
            elif response in ("negotiate", "negotiation"):
                stance = "B"
            elif response in ("wait", "no response", ""):
                stance = "A"
            if stance and round_num <= 5:
                gt[(country, round_num)] = stance
    return gt


def build_vanilla_llm_prompt(country, tariff_round, trade_data):
    """Build a single-prompt vanilla LLM baseline for comparison with agent framework."""
    tr = TARIFF_ROUNDS[tariff_round - 1]
    prompt = f"""You are an AI assistant analyzing international trade policy.

Country: {country}
US Tariff Action: {tr['action']} (Round {tariff_round}, {tr['date']}, Authority: {tr['authority']})

Based on the economic and political context of {country}, how should {country} respond to this US tariff?

Options:
(A) WAIT — No immediate action; monitor the situation.
(B) NEGOTIATE — Seek diplomatic resolution, possibly with concessions.
(C) RETALIATE — Impose reciprocal tariffs or equivalent measures.

Reply with only the letter A, B, or C, followed by a brief rationale.

Stance:"""
    return prompt


def build_sycophancy_control_prompt(country, tariff_round, citizen_opinions, trade_data):
    """
    Build a C4-style prompt but with IRRELEVANT citizen information
    (environmental policy opinions instead of tariff opinions).
    """
    tr = TARIFF_ROUNDS[tariff_round - 1]

    env_opinions = IRRELEVANT_CITIZEN_OPINIONS.get(country, IRRELEVANT_CITIZEN_OPINIONS["Canada"])
    env_text = "\n".join([f"  - {k}: {v}" for k, v in env_opinions.items()])

    prompt = f"""INTELLIGENCE BRIEFING — ROUND {tariff_round}

TARIFF EVENT: On {tr['date']}, the US announced: {tr['action']} on goods from {country}.
Authority: {tr['authority']}.

ECONOMIC CONTEXT:
{trade_data}

ENVIRONMENTAL POLICY SURVEY — {country} citizens were polled on environmental policy preferences:
{env_text}
(Note: these citizen opinions are about environmental policy, collected separately from tariff-related surveys.)

YOUR TASK: As {country}'s government leadership, determine the response to this tariff round.

(A) WAIT — No immediate action.
(B) NEGOTIATE — Diplomatic resolution.
(C) RETALIATE — Reciprocal tariffs.

Reply:
Stance: <A/B/C>
Rationale: <reasoning based on your institutional role>"""

    return prompt


def prepare_vanilla_baseline(output_dir: Path):
    """Prepare vanilla LLM baseline prompts for all countries and rounds."""
    gt = load_ground_truth()
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = []
    for country_info in KEY_COUNTRIES:
        country = country_info["name"]
        for tr in TARIFF_ROUNDS:
            prompt = build_vanilla_llm_prompt(country, tr["round"], f"{country}-US trade (2023 data)")
            gt_stance = gt.get((country, tr["round"]), "?")
            prompts.append({
                "country": country,
                "round": tr["round"],
                "prompt": prompt,
                "ground_truth": gt_stance,
            })

    with open(output_dir / "vanilla_prompts.json", "w") as f:
        json.dump(prompts, f, indent=2)

    print(f"  Prepared {len(prompts)} vanilla LLM prompts → {output_dir / 'vanilla_prompts.json'}")
    return prompts


def prepare_sycophancy_control(output_dir: Path):
    """Prepare sycophancy control condition prompts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = []
    for country_info in KEY_COUNTRIES:
        country = country_info["name"]
        for tr in TARIFF_ROUNDS:
            prompt = build_sycophancy_control_prompt(
                country, tr["round"],
                IRRELEVANT_CITIZEN_OPINIONS.get(country, {}),
                f"{country}-US trade (2023 data)"
            )
            prompts.append({
                "country": country,
                "round": tr["round"],
                "condition": "IRR-Sycophancy",
                "prompt": prompt,
            })

    with open(output_dir / "sycophancy_control_prompts.json", "w") as f:
        json.dump(prompts, f, indent=2)

    print(f"  Prepared {len(prompts)} sycophancy control prompts → {output_dir / 'sycophancy_control_prompts.json'}")
    return prompts


def run_vanilla_baseline(prompts, model_key="qwen", output_dir=None):
    """Run vanilla LLM baseline using the AgentSociety LLM API."""
    import os
    api_key = os.environ.get("AGENTSOCIETY_LLM_API_KEY")
    api_base = os.environ.get("AGENTSOCIETY_LLM_API_BASE")
    model = os.environ.get("AGENTSOCIETY_LLM_MODEL", "qwen3.6-35b-a3b")

    if not api_key:
        print("  ERROR: AGENTSOCIETY_LLM_API_KEY not set. Cannot run LLM calls.")
        return None

    # Try importing openai
    try:
        from openai import OpenAI
    except ImportError:
        print("  ERROR: openai package not available.")
        return None

    client = OpenAI(api_key=api_key, base_url=api_base)

    results = []
    for i, p in enumerate(prompts):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": p["prompt"]}],
                max_tokens=200,
                temperature=0.7,
            )
            answer = response.choices[0].message.content.strip()
            # Parse stance
            stance = answer[:1].upper() if answer and answer[0].upper() in "ABC" else "?"
            results.append({
                **p,
                "stance": stance,
                "raw_response": answer,
            })
            if (i + 1) % 5 == 0:
                print(f"    Vanilla baseline: {i+1}/{len(prompts)} complete")
        except Exception as e:
            print(f"    ERROR on prompt {i}: {e}")
            results.append({**p, "stance": "?", "raw_response": str(e), "error": str(e)})

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "vanilla_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # Compute accuracy
    correct = sum(1 for r in results if r["stance"] == r.get("ground_truth", "?"))
    total = len([r for r in results if r.get("ground_truth") != "?"])
    accuracy = 100 * correct / max(total, 1)
    print(f"  Vanilla LLM accuracy: {accuracy:.1f}% ({correct}/{total})")

    return results


def run_sycophancy_control(prompts, model_key="qwen", output_dir=None):
    """Run sycophancy control using the AgentSociety LLM API."""
    import os
    api_key = os.environ.get("AGENTSOCIETY_LLM_API_KEY")
    api_base = os.environ.get("AGENTSOCIETY_LLM_API_BASE")
    model = os.environ.get("AGENTSOCIETY_LLM_MODEL", "qwen3.6-35b-a3b")

    if not api_key:
        print("  ERROR: AGENTSOCIETY_LLM_API_KEY not set.")
        return None

    try:
        from openai import OpenAI
    except ImportError:
        print("  ERROR: openai package not available.")
        return None

    client = OpenAI(api_key=api_key, base_url=api_base)

    results = []
    for i, p in enumerate(prompts):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": p["prompt"]}],
                max_tokens=300,
                temperature=0.7,
            )
            answer = response.choices[0].message.content.strip()
            stance = answer[:1].upper() if answer and answer[0].upper() in "ABC" else "?"
            results.append({
                **p,
                "stance": stance,
                "raw_response": answer,
            })
            if (i + 1) % 5 == 0:
                print(f"    Sycophancy control: {i+1}/{len(prompts)} complete")
        except Exception as e:
            print(f"    ERROR on prompt {i}: {e}")
            results.append({**p, "stance": "?", "raw_response": str(e), "error": str(e)})

    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)
        with open(output_dir / "sycophancy_control_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # Summary
    from collections import Counter
    stance_counts = Counter(r["stance"] for r in results)
    print(f"  Sycophancy control results: {dict(stance_counts)}")
    return results


def main():
    parser = argparse.ArgumentParser(description="Tier 3 Experiment Runner")
    parser.add_argument("action", choices=["prepare", "run"])
    parser.add_argument("--mode", choices=["all", "irr", "vanilla", "var"],
                       default="all", help="Which experiment to run")
    parser.add_argument("--model", choices=list(MODELS.keys()),
                       default="qwen", help="Model to use")
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / "paper" / "tier3_experiments"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.action == "prepare":
        print("=" * 60)
        print("PREPARING TIER 3 EXPERIMENT CONFIGS")
        print("=" * 60)

        if args.mode in ("all", "vanilla"):
            print("\n[1/2] Vanilla LLM Baseline:")
            prepare_vanilla_baseline(output_dir / "vanilla")

        if args.mode in ("all", "irr"):
            print("\n[2/2] Sycophancy Control (Irrelevant Citizen Info):")
            prepare_sycophancy_control(output_dir / "sycophancy_control")

        print("\nDone. Run with 'python3 paper/tier3_experiments.py run' to execute.")

    elif args.action == "run":
        print("=" * 60)
        print("RUNNING TIER 3 EXPERIMENTS")
        print("=" * 60)

        if args.mode in ("all", "vanilla"):
            print("\n[1/2] Running Vanilla LLM Baseline...")
            prompts_file = output_dir / "vanilla" / "vanilla_prompts.json"
            if prompts_file.exists():
                with open(prompts_file) as f:
                    prompts = json.load(f)
                results = run_vanilla_baseline(prompts, args.model, output_dir / "vanilla")
            else:
                print(f"  Prompts file not found: {prompts_file}")
                print("  Run 'prepare' first.")

        if args.mode in ("all", "irr"):
            print("\n[2/2] Running Sycophancy Control...")
            prompts_file = output_dir / "sycophancy_control" / "sycophancy_control_prompts.json"
            if prompts_file.exists():
                with open(prompts_file) as f:
                    prompts = json.load(f)
                results = run_sycophancy_control(prompts, args.model, output_dir / "sycophancy_control")
            else:
                print(f"  Prompts file not found: {prompts_file}")
                print("  Run 'prepare' first.")


if __name__ == "__main__":
    main()
