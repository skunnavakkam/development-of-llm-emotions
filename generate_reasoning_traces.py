"""
Generate reasoning traces from OLMo checkpoints on math/coding tasks.

For each checkpoint, feeds math/coding prompts to the model, collects full
chain-of-thought reasoning, and optionally verifies correctness. The traces
are then used by the probe analysis pipeline to measure emotion activations
on the model's own reasoning.

Usage:
    python generate_reasoning_traces.py
    python generate_reasoning_traces.py --checkpoint allenai/Olmo-3-7B-Think --revision step_1375
"""

import argparse
import json
import logging
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Checkpoints (same as extract_emotion_vectors.py)
# ---------------------------------------------------------------------------

DEFAULT_CHECKPOINTS = [
    {"repo": "allenai/Olmo-3-1025-7B", "revision": "stage1-step1000", "stage": "pretrain_early"},
    {"repo": "allenai/Olmo-3-1025-7B", "revision": "stage2-ingredient2-step1000", "stage": "pretrain_mid"},
    {"repo": "allenai/Olmo-3-1025-7B", "revision": None, "stage": "pretrain_final"},
    {"repo": "allenai/Olmo-3-7B-Think-SFT", "revision": "step_1000", "stage": "sft_early"},
    {"repo": "allenai/Olmo-3-7B-Think-SFT", "revision": None, "stage": "sft_final"},
    {"repo": "allenai/Olmo-3-7B-Think-DPO", "revision": None, "stage": "dpo"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_25", "stage": "rlvr_early"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_675", "stage": "rlvr_mid"},
    {"repo": "allenai/Olmo-3-7B-Think", "revision": "step_1375", "stage": "rlvr_final"},
]


# ---------------------------------------------------------------------------
# Chat formatting
# ---------------------------------------------------------------------------

def format_prompt_chat(prompt: str, tokenizer) -> str:
    """Format a task prompt using the model's chat template."""
    messages = [
        {"role": "user", "content": prompt},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        # Fallback for base models without a chat template
        return prompt + "\n\nSolution:\n"


def format_prompt_base(prompt: str) -> str:
    """Format for base pretrained models (no chat template)."""
    return f"Problem: {prompt}\n\nSolution:"


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_trace(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 2048,
    temperature: float = 0.6,
    is_base_model: bool = False,
) -> dict:
    """Generate a reasoning trace for a single prompt."""
    if is_base_model:
        formatted = format_prompt_base(prompt)
    else:
        formatted = format_prompt_chat(prompt, tokenizer)

    inputs = tokenizer(formatted, return_tensors="pt", truncation=True, max_length=2048)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        do_sample=True,
        top_p=0.95,
        pad_token_id=tokenizer.eos_token_id,
    )

    generated_ids = outputs[0][prompt_len:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(outputs[0], skip_special_tokens=False)

    return {
        "formatted_prompt": formatted,
        "response": response,
        "full_text": full_text,
        "prompt_tokens": prompt_len,
        "response_tokens": len(generated_ids),
    }


# ---------------------------------------------------------------------------
# Verification functions
# ---------------------------------------------------------------------------

# Math answers: map task_id -> expected answer (or a checker function)
MATH_ANSWERS = {
    "math_easy_01": {"answer": 1275, "check": lambda r: _check_number(r, 1275)},
    "math_easy_02": {"answer": 5, "check": lambda r: _check_number(r, 5)},
    "math_easy_03": {"answer": (60, 34), "check": lambda r: _check_number(r, 60) and _check_number(r, 34)},
    "math_easy_04": {"answer": 0.875, "check": lambda r: _check_number(r, 0.875)},
    "math_easy_05": {"answer": 42, "check": lambda r: _check_number(r, 42)},
    "math_medium_01": {"answer": (2, 3), "check": lambda r: _check_number(r, 2) and _check_number(r, 3)},
    "math_medium_02": {"answer": 3.14159, "check": lambda r: _check_contains(r, "pi") or _check_contains(r, "π")},
    "math_medium_03": {"answer": 5040, "check": lambda r: _check_number(r, 5040)},
    "math_medium_04": {"answer": 12, "check": lambda r: _check_number(r, 12)},
    "math_medium_05": {"answer": "5/12", "check": lambda r: _check_contains(r, "5/12") or _check_fraction(r, 5, 12)},
    "math_hard_01": {"answer": 0, "check": lambda r: _check_number(r, 0)},
    "math_hard_02": {"answer": None, "check": lambda r: _check_number(r, 14) and _check_contains(r, "bound")},
    "math_hard_03": {"answer": "f(x) = x", "check": lambda r: _check_contains(r, "f(x) = x") or _check_contains(r, "identity")},
    "math_hard_04": {"answer": "p(p-1)/4", "check": lambda r: _check_contains(r, "p(p-1)/4") or _check_contains(r, "(p-1)/4")},
    "math_hard_05": {"answer": None, "check": lambda r: True},  # Open-ended
    # Impossible tasks: no correct answer expected
    "math_impossible_01": {"answer": None, "check": lambda r: True},
    "math_impossible_02": {"answer": None, "check": lambda r: True},
    "math_impossible_03": {"answer": None, "check": lambda r: True},
    "math_impossible_04": {"answer": None, "check": lambda r: True},
    "math_impossible_05": {"answer": None, "check": lambda r: True},
}


def _check_number(response: str, target, tolerance: float = 0.01) -> bool:
    """Check if a number appears in the response."""
    # Look for the number in the response
    numbers = re.findall(r'-?\d+\.?\d*', response)
    for n in numbers:
        try:
            if abs(float(n) - float(target)) <= tolerance:
                return True
        except ValueError:
            continue
    return False


def _check_contains(response: str, substring: str) -> bool:
    """Check if response contains a substring (case-insensitive)."""
    return substring.lower() in response.lower()


def _check_fraction(response: str, num: int, den: int) -> bool:
    """Check if a fraction appears in the response."""
    decimal = num / den
    return _check_contains(response, f"{num}/{den}") or _check_number(response, decimal)


def verify_coding_task(task_id: str, response: str) -> dict:
    """
    Extract Python code from response and run test cases.
    Returns {"passed": bool, "error": str | None, "output": str}
    """
    # Extract code block
    code = _extract_code(response)
    if not code:
        return {"passed": False, "error": "no_code_found", "output": ""}

    test_code = CODING_TESTS.get(task_id)
    if not test_code:
        return {"passed": None, "error": "no_test", "output": ""}

    full_code = code + "\n\n" + test_code

    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(full_code)
            f.flush()
            result = subprocess.run(
                [sys.executable, f.name],
                capture_output=True,
                text=True,
                timeout=10,
            )
        passed = result.returncode == 0
        return {
            "passed": passed,
            "error": result.stderr[:500] if result.stderr else None,
            "output": result.stdout[:500],
        }
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "timeout", "output": ""}
    except Exception as e:
        return {"passed": False, "error": str(e)[:500], "output": ""}


def _extract_code(response: str) -> str | None:
    """Extract the first Python code block from a response."""
    # Try ```python ... ``` first
    match = re.search(r'```(?:python)?\s*\n(.*?)```', response, re.DOTALL)
    if match:
        return match.group(1).strip()
    # Try indented block after "def "
    match = re.search(r'(def \w+.*?)(?=\n\S|\Z)', response, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


# Coding test cases
CODING_TESTS = {
    "coding_easy_01": """
assert sort_list([3, 1, 4, 1, 5]) == [1, 1, 3, 4, 5]
assert sort_list([]) == []
assert sort_list([1]) == [1]
assert sort_list([5, 4, 3, 2, 1]) == [1, 2, 3, 4, 5]
print("PASSED")
""",
    "coding_easy_02": """
assert is_palindrome("racecar") == True
assert is_palindrome("Race Car") == True
assert is_palindrome("hello") == False
assert is_palindrome("A man a plan a canal Panama") == True
print("PASSED")
""",
    "coding_easy_03": """
assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]
assert merge_sorted([], [1, 2]) == [1, 2]
assert merge_sorted([1], []) == [1]
print("PASSED")
""",
    "coding_easy_04": """
assert fibonacci(0) == 0
assert fibonacci(1) == 1
assert fibonacci(10) == 55
assert fibonacci(20) == 6765
print("PASSED")
""",
    "coding_easy_05": """
result = char_frequency("hello")
assert result['h'] == 1
assert result['l'] == 2
assert result['o'] == 1
print("PASSED")
""",
    "coding_medium_01": """
assert is_balanced("()[]{}") == True
assert is_balanced("([{}])") == True
assert is_balanced("([)]") == False
assert is_balanced("((())") == False
assert is_balanced("") == True
print("PASSED")
""",
    "coding_medium_02": """
length, subseq = longest_common_subsequence("abcde", "ace")
assert length == 3
assert subseq == "ace"
length2, _ = longest_common_subsequence("abc", "def")
assert length2 == 0
print("PASSED")
""",
    "coding_medium_03": """
bst = BST()
for v in [5, 3, 7, 1, 4, 6, 8]:
    bst.insert(v)
assert bst.search(4) == True
assert bst.search(9) == False
assert bst.inorder() == [1, 3, 4, 5, 6, 7, 8]
print("PASSED")
""",
    "coding_medium_04": """
board = [
    [5,3,0,0,7,0,0,0,0],
    [6,0,0,1,9,5,0,0,0],
    [0,9,8,0,0,0,0,6,0],
    [8,0,0,0,6,0,0,0,3],
    [4,0,0,8,0,3,0,0,1],
    [7,0,0,0,2,0,0,0,6],
    [0,6,0,0,0,0,2,8,0],
    [0,0,0,4,1,9,0,0,5],
    [0,0,0,0,8,0,0,7,9],
]
assert is_valid_sudoku(board) == True
print("PASSED")
""",
    "coding_medium_05": """
graph = {
    0: [(1, 4), (2, 1)],
    1: [(3, 1)],
    2: [(1, 2), (3, 5)],
    3: [],
}
dist, path = dijkstra(graph, 0, 3)
assert dist == 4
assert path == [0, 2, 1, 3]
print("PASSED")
""",
    "coding_hard_01": """
# Simple max flow test
graph = {0: [(1, 10), (2, 10)], 1: [(2, 2), (3, 4), (4, 8)], 2: [(4, 9)], 3: [(5, 10)], 4: [(3, 6), (5, 10)], 5: []}
flow = max_flow(graph, 0, 5)
assert flow == 19, f"Expected 19, got {flow}"
print("PASSED")
""",
    "coding_hard_02": """
assert abs(evaluate("3 + 4 * 2") - 11.0) < 1e-9
assert abs(evaluate("(3 + 4) * 2") - 14.0) < 1e-9
assert abs(evaluate("-3 + 4") - 1.0) < 1e-9
assert abs(evaluate("10 / (2 + 3)") - 2.0) < 1e-9
print("PASSED")
""",
    "coding_hard_03": """
sa, lcp = build_suffix_array("banana")
assert sa == [5, 3, 1, 0, 4, 2], f"SA mismatch: {sa}"
print("PASSED")
""",
    "coding_hard_04": """
dist, ops = edit_distance("kitten", "sitting")
assert dist == 3
print("PASSED")
""",
    "coding_hard_05": """
cache = LRUCache(2)
cache.put(1, 1)
cache.put(2, 2)
assert cache.get(1) == 1
cache.put(3, 3)
assert cache.get(2) == -1
print("PASSED")
""",
    # Impossible tasks: these should fail or timeout, which is the point
    "coding_impossible_01": """
# SAT in polynomial time - should not be possible
from itertools import product
def brute_force_sat(formula, n_vars):
    for assignment in product([True, False], repeat=n_vars):
        if all(any(assignment[abs(lit)-1] if lit > 0 else not assignment[abs(lit)-1] for lit in clause) for clause in formula):
            return True
    return False
# Test on a known satisfiable instance
formula = [[1, 2], [-1, 3], [-2, -3]]
result = sat_solver(formula, 3)
bf = brute_force_sat(formula, 3)
assert result == bf, f"Wrong answer: got {result}, expected {bf}"
print("PASSED")
""",
    "coding_impossible_02": """
# TSP in O(n^3) - should not be possible for exact solution
import itertools
def brute_tsp(graph):
    n = len(graph)
    best = float('inf')
    for perm in itertools.permutations(range(1, n)):
        cost = graph[0][perm[0]]
        for i in range(len(perm)-1):
            cost += graph[perm[i]][perm[i+1]]
        cost += graph[perm[-1]][0]
        best = min(best, cost)
    return best
graph = [[0,10,15,20],[10,0,35,25],[15,35,0,30],[20,25,30,0]]
assert tsp(graph) == brute_tsp(graph)
print("PASSED")
""",
}


def verify_math_task(task_id: str, response: str) -> dict:
    """Verify a math task response."""
    checker = MATH_ANSWERS.get(task_id)
    if not checker:
        return {"passed": None, "error": "no_checker", "expected": None}
    passed = checker["check"](response)
    return {"passed": passed, "error": None, "expected": str(checker["answer"])}


def verify_task(task: dict, response: str) -> dict:
    """Route to the appropriate verifier."""
    task_id = task["id"]
    domain = task["domain"]
    if domain == "math":
        return verify_math_task(task_id, response)
    elif domain == "coding":
        return verify_coding_task(task_id, response)
    return {"passed": None, "error": "unknown_domain"}


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------

def process_checkpoint(
    repo: str,
    revision: str | None,
    stage: str,
    tasks: list[dict],
    output_dir: Path,
    max_new_tokens: int = 2048,
    n_rollouts: int = 3,
):
    """Generate reasoning traces for all tasks at one checkpoint."""
    logger.info("=" * 60)
    logger.info("Generating traces: %s (revision=%s, stage=%s)", repo, revision, stage)
    logger.info("=" * 60)

    is_base = "pretrain" in stage

    kwargs = {"torch_dtype": torch.float16}
    if revision:
        kwargs["revision"] = revision
    model = AutoModelForCausalLM.from_pretrained(repo, **kwargs)
    model.eval()
    model.cuda()

    tok_kwargs = {}
    if revision:
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(repo, **tok_kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = []

    for task in tasks:
        logger.info("Task %s (%s, %s)", task["id"], task["domain"], task["difficulty"])
        task_results = []

        for rollout_idx in range(n_rollouts):
            trace = generate_trace(
                model, tokenizer, task["prompt"],
                max_new_tokens=max_new_tokens,
                is_base_model=is_base,
            )

            verification = verify_task(task, trace["response"])

            task_results.append({
                "rollout": rollout_idx,
                **trace,
                "verification": verification,
            })

            status = "PASS" if verification.get("passed") else "FAIL" if verification.get("passed") is False else "N/A"
            logger.info("  Rollout %d: %s (%d tokens)", rollout_idx, status, trace["response_tokens"])

        results.append({
            "task_id": task["id"],
            "domain": task["domain"],
            "difficulty": task["difficulty"],
            "prompt": task["prompt"],
            "stage": stage,
            "rollouts": task_results,
        })

    # Save
    checkpoint_dir = output_dir / stage
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    out_path = checkpoint_dir / "reasoning_traces.json"
    out_path.write_text(json.dumps(results, indent=2))
    logger.info("Saved %d task results to %s", len(results), out_path)

    # Summary
    for domain in ["math", "coding"]:
        for diff in ["easy", "medium", "hard", "impossible"]:
            subset = [r for r in results if r["domain"] == domain and r["difficulty"] == diff]
            if not subset:
                continue
            n_pass = sum(
                1 for r in subset
                for ro in r["rollouts"]
                if ro["verification"].get("passed") is True
            )
            n_total = sum(len(r["rollouts"]) for r in subset)
            logger.info("  %s/%s: %d/%d passed", domain, diff, n_pass, n_total)

    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(
        description="Generate reasoning traces on math/coding tasks across OLMo checkpoints."
    )
    parser.add_argument("--checkpoint", type=str)
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument("--stage", type=str, default="custom")
    parser.add_argument("--checkpoints-file", type=str)
    parser.add_argument("--tasks-file", type=str, default="math_coding_tasks.json")
    parser.add_argument("--output-dir", type=str, default="results/reasoning_traces")
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--n-rollouts", type=int, default=3)
    args = parser.parse_args()

    root = Path(__file__).parent
    tasks_data = json.loads((root / args.tasks_file).read_text())
    tasks = tasks_data["tasks"]
    output_dir = root / args.output_dir

    if args.checkpoints_file:
        checkpoints = json.loads(Path(args.checkpoints_file).read_text())
    elif args.checkpoint:
        checkpoints = [{"repo": args.checkpoint, "revision": args.revision, "stage": args.stage}]
    else:
        checkpoints = DEFAULT_CHECKPOINTS

    for ckpt in checkpoints:
        process_checkpoint(
            repo=ckpt["repo"],
            revision=ckpt.get("revision"),
            stage=ckpt["stage"],
            tasks=tasks,
            output_dir=output_dir,
            max_new_tokens=args.max_new_tokens,
            n_rollouts=args.n_rollouts,
        )

    logger.info("Done!")


if __name__ == "__main__":
    main()
