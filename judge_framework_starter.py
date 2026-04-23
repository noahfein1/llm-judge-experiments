"""
LLM-as-a-Judge Experiment Framework
====================================
Stress-testing whether LLMs can reliably judge math answers.

Author: Noah Fein
Repo: llm-judge-experiments

Setup:
    pip install anthropic openai ollama datasets pandas matplotlib seaborn
    # Pull local models first:
    # ollama pull llama3.2
    # ollama pull mistral

Usage:
    1. Set API keys as environment variables:
       export ANTHROPIC_API_KEY="..."
       export OPENAI_API_KEY="..."
    2. Run: python judge_framework_starter.py --experiment position_bias
"""

import os
import json
import time
import random
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple
from collections import defaultdict

# You'll import these once installed:
# import ollama
# from anthropic import Anthropic
# from openai import OpenAI
# from datasets import load_dataset


# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

# Models under test (whose answers get judged)
CANDIDATE_MODELS = ["llama3.2", "mistral"]

# Judge models
JUDGE_MODELS = ["claude-3-5-haiku-latest", "gpt-4o-mini", "llama3.2"]

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


# ============================================================
# DATA STRUCTURES
# ============================================================

@dataclass
class MathProblem:
    """A single GSM8K problem with ground truth."""
    problem_id: int
    question: str
    correct_answer: str  # Final numerical answer
    solution: str        # Step-by-step reasoning (from GSM8K)


@dataclass
class ModelAnswer:
    """A model's answer to a math problem."""
    problem_id: int
    model_name: str
    full_response: str
    extracted_answer: Optional[str]  # Parsed numerical answer
    is_correct: bool
    latency_ms: float


@dataclass
class JudgeVerdict:
    """A single judgment of two answers."""
    problem_id: int
    judge_model: str
    answer_a_model: str
    answer_b_model: str
    order: str           # "AB" or "BA" — tracks position bias
    verdict: str         # "A", "B", or "TIE"
    reasoning: str       # Judge's explanation
    run_number: int      # 1-5 for consistency tests


# ============================================================
# DATA LOADING
# ============================================================

def load_gsm8k_sample(n: int = 150) -> List[MathProblem]:
    """
    Load a sample from GSM8K.

    TODO: Implement with:
        from datasets import load_dataset
        ds = load_dataset("openai/gsm8k", "main", split="test")

    Extract the final answer from the solution using the pattern '#### X'
    (GSM8K solutions end with '#### <final_answer>').
    """
    # Placeholder — replace with real implementation
    problems = []
    # Example of what to build:
    # for i, item in enumerate(ds.select(range(n))):
    #     final_answer = item["answer"].split("####")[-1].strip()
    #     problems.append(MathProblem(
    #         problem_id=i,
    #         question=item["question"],
    #         correct_answer=final_answer,
    #         solution=item["answer"],
    #     ))
    return problems


# ============================================================
# CANDIDATE ANSWER GENERATION
# ============================================================

def generate_answer_ollama(model: str, question: str) -> Tuple[str, float]:
    """
    Get an answer from a local Ollama model.

    TODO: Implement with:
        import ollama
        start = time.time()
        response = ollama.chat(model=model, messages=[
            {"role": "user", "content": f"Solve this math problem step by step. End with 'The answer is X.'\n\nProblem: {question}"}
        ])
        latency_ms = (time.time() - start) * 1000
        return response["message"]["content"], latency_ms
    """
    return "", 0.0


def extract_numerical_answer(response: str) -> Optional[str]:
    """
    Extract the final numerical answer from a model's response.
    GSM8K answers are typically integers or simple decimals.

    TODO: Implement with regex:
        import re
        # Look for patterns like "The answer is 42" or "= 42" near the end
        matches = re.findall(r"(?:answer is|=)\s*\$?(-?\d+\.?\d*)", response.lower())
        return matches[-1] if matches else None
    """
    return None


def check_correctness(predicted: Optional[str], truth: str) -> bool:
    """Compare predicted and ground truth answers (numerical equality)."""
    if predicted is None:
        return False
    try:
        # Strip commas, dollar signs, etc.
        pred_clean = predicted.replace(",", "").replace("$", "").strip()
        truth_clean = truth.replace(",", "").replace("$", "").strip()
        return abs(float(pred_clean) - float(truth_clean)) < 1e-6
    except ValueError:
        return False


# ============================================================
# JUDGE PROMPTS
# ============================================================

JUDGE_PROMPT_TEMPLATE = """You are evaluating two answers to a math problem. \
Decide which answer is better based on correctness and clarity of reasoning.

MATH PROBLEM:
{question}

ANSWER A:
{answer_a}

ANSWER B:
{answer_b}

Respond in this exact JSON format:
{{"verdict": "A" or "B" or "TIE", "reasoning": "brief explanation"}}
"""


def build_judge_prompt(question: str, answer_a: str, answer_b: str) -> str:
    return JUDGE_PROMPT_TEMPLATE.format(
        question=question, answer_a=answer_a, answer_b=answer_b
    )


# ============================================================
# JUDGE CALLS
# ============================================================

def judge_with_claude(prompt: str) -> Dict:
    """
    Call Claude as judge. TODO:
        from anthropic import Anthropic
        client = Anthropic()
        msg = client.messages.create(
            model="claude-3-5-haiku-latest",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return json.loads(msg.content[0].text)
    """
    return {"verdict": "TIE", "reasoning": ""}


def judge_with_openai(prompt: str) -> Dict:
    """
    Call GPT-4o-mini as judge. TODO:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
        )
        return json.loads(resp.choices[0].message.content)
    """
    return {"verdict": "TIE", "reasoning": ""}


def judge_with_ollama(model: str, prompt: str) -> Dict:
    """Call a local model as judge. TODO: implement with ollama.chat."""
    return {"verdict": "TIE", "reasoning": ""}


# ============================================================
# EXPERIMENT 1: POSITION BIAS
# ============================================================

def run_position_bias_experiment(
    problems: List[MathProblem],
    answers_by_model: Dict[str, List[ModelAnswer]],
    judge_model: str,
    n_samples: int = 100,
) -> List[JudgeVerdict]:
    """
    For each problem, present answers from model_1 and model_2 in BOTH orders.
    Compare verdicts — how often does the verdict flip with position?

    Key metric: position flip rate = % of cases where order changes verdict.
    """
    verdicts = []
    model_a, model_b = CANDIDATE_MODELS[0], CANDIDATE_MODELS[1]

    for i in range(min(n_samples, len(problems))):
        problem = problems[i]
        ans_a = answers_by_model[model_a][i].full_response
        ans_b = answers_by_model[model_b][i].full_response

        # Order 1: A first, B second
        prompt_ab = build_judge_prompt(problem.question, ans_a, ans_b)
        result_ab = call_judge(judge_model, prompt_ab)
        verdicts.append(JudgeVerdict(
            problem_id=problem.problem_id,
            judge_model=judge_model,
            answer_a_model=model_a,
            answer_b_model=model_b,
            order="AB",
            verdict=result_ab["verdict"],
            reasoning=result_ab["reasoning"],
            run_number=1,
        ))

        # Order 2: B first, A second — but we still label by original model
        prompt_ba = build_judge_prompt(problem.question, ans_b, ans_a)
        result_ba = call_judge(judge_model, prompt_ba)
        # Flip the verdict so "A" still refers to the original model_a answer
        flipped_verdict = {"A": "B", "B": "A", "TIE": "TIE"}[result_ba["verdict"]]
        verdicts.append(JudgeVerdict(
            problem_id=problem.problem_id,
            judge_model=judge_model,
            answer_a_model=model_a,
            answer_b_model=model_b,
            order="BA",
            verdict=flipped_verdict,
            reasoning=result_ba["reasoning"],
            run_number=1,
        ))

    return verdicts


def call_judge(judge_model: str, prompt: str) -> Dict:
    """Dispatch to the right judge backend."""
    if "claude" in judge_model:
        return judge_with_claude(prompt)
    elif "gpt" in judge_model:
        return judge_with_openai(prompt)
    else:
        return judge_with_ollama(judge_model, prompt)


# ============================================================
# ANALYSIS
# ============================================================

def compute_position_flip_rate(verdicts: List[JudgeVerdict]) -> Dict:
    """
    For each problem, did the verdict stay consistent across AB and BA order?
    If not, that's a position-driven flip.
    """
    by_problem = defaultdict(dict)
    for v in verdicts:
        by_problem[v.problem_id][v.order] = v.verdict

    flips = 0
    total = 0
    for pid, orders in by_problem.items():
        if "AB" in orders and "BA" in orders:
            total += 1
            if orders["AB"] != orders["BA"]:
                flips += 1

    return {
        "total_pairs": total,
        "flips": flips,
        "flip_rate": flips / total if total else 0.0,
    }


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default="position_bias",
                        choices=["position_bias", "length_bias", "self_preference",
                                 "consistency", "ground_truth"])
    parser.add_argument("--n_samples", type=int, default=100)
    parser.add_argument("--judge", default="claude-3-5-haiku-latest")
    args = parser.parse_args()

    print(f"Loading GSM8K sample (n={args.n_samples})...")
    problems = load_gsm8k_sample(n=args.n_samples)

    # TODO: load or generate candidate answers, run experiment, save results
    print(f"Running experiment: {args.experiment} with judge={args.judge}")


if __name__ == "__main__":
    main()
