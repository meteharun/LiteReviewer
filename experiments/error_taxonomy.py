"""
Error taxonomy analysis for LiteReviewer failed generated code-review comments.
Heuristic classifier with priority-ordered rules.
"""

import json, re, os, sys
import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict

# Force UTF-8 output
sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).parent
OUT  = BASE  # save results in same folder

# ── data files ──────────────────────────────────────────────────────────────
CONFIGS = [
    ("Gemma-2B",   "zero-shot", "gemma_zero.csv"),
    ("Gemma-2B",   "few-shot",  "gemma_few.csv"),
    ("Phi-3",      "zero-shot", "phi_zero.csv"),
    ("Phi-3",      "few-shot",  "phi_few.csv"),
    ("Mistral-7B", "zero-shot", "mistral_zero.csv"),
    ("Mistral-7B", "few-shot",  "mistral_few.csv"),
    ("GPT-4",      "zero-shot", "gpt_zero.csv"),
    ("GPT-4",      "few-shot",  "gpt_few.csv"),
]

CATEGORIES = [
    "hallucinated_issue",
    "vague_feedback",
    "wrong_issue_type",
    "redundant_restatement",
    "missed_important_issue",
    "context_misunderstanding",
    "other_failure",
]

ISSUE_TYPES = ["logic", "performance", "style", "documentation", "security", "other"]

# ── JSON extractor ───────────────────────────────────────────────────────────
def parse_generated(raw):
    """Return list of {type, comment} dicts extracted from model output."""
    text = str(raw).strip()
    # strip markdown code fences
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"```\s*$", "", text, flags=re.MULTILINE)
    text = text.strip()

    # attempt JSON parse
    try:
        obj = json.loads(text)
        if isinstance(obj, list):
            items = obj
        elif isinstance(obj, dict):
            items = [obj]
        else:
            items = []
        # normalise
        result = []
        for it in items:
            if isinstance(it, dict):
                result.append({
                    "type":    str(it.get("type", "")).strip().lower(),
                    "comment": str(it.get("comment", "")).strip(),
                })
        return result, None
    except Exception as e:
        pass

    # regex fallback: extract "comment" strings
    comments = re.findall(r'"comment"\s*:\s*"((?:[^"\\]|\\.)+)"', text)
    types    = re.findall(r'"type"\s*:\s*"(\w+)"', text)
    if comments:
        result = []
        for i, c in enumerate(comments):
            t = types[i] if i < len(types) else ""
            result.append({"type": t.lower(), "comment": c})
        return result, "regex_fallback"
    return [], "parse_error"


# ── keyword banks ─────────────────────────────────────────────────────────────
HUMAN_POSITIVE_PATTERNS = [
    "nice!", "nice work", "great!", "lgtm", "looks good", "good job",
    "thanks,", "thank you", "well done", "perfect", "excellent",
    "good approach", "good catch", "looks great", ":+1:", ":smile:",
    "great change", "great improvement", "nice improvement", "nice addition",
    "nice change", "good fix", "good refactor", "nice refactor",
]

MODEL_POSITIVE_PATTERNS = [
    "looks good", "lgtm", "good use", "well done", "nice implementation",
    "great job", "no issues", "no problems", "appropriate",
    "good job", "good approach", "approve", "this is fine", "that is fine",
    "good practice", "good choice", "correctly", "properly implemented",
    "good implementation", "good design", "this is correct",
    "this looks correct", "this is acceptable", "this is appropriate",
    "good refactoring", "good suggestion", "good addition",
]

DESCRIPTION_STARTS = [
    "added ", "removed ", "modified ", "changed ", "updated ", "deleted ",
    "the code now ", "the function now ", "the method now ",
    "this change ", "this adds ", "this removes ", "the new ",
    "the diff ", "the updated ",
]

DESCRIPTION_MID = [
    "has been added", "has been removed", "has been updated",
    "now includes", "now uses", "now returns", "now handles",
    "is now used", "is now set", "are now used",
]

VAGUE_PATTERNS = [
    "consider adding", "consider using", "consider refactoring",
    "consider implementing", "consider extracting",
    "ensure proper", "ensure that", "ensure the",
    "make sure to", "make sure that",
    "you might want", "you may want",
    "it might be", "it would be better",
    "for better readability", "for better maintainability",
    "for better performance", "improve readability",
    "improve performance", "improve maintainability",
    "add a docstring", "add documentation", "add comments",
    "add error handling", "add a comment",
    "is properly configured", "could be improved",
    "could be made", "handle edge cases",
    "handle the case where", "logging is properly",
    "is properly handled", "consider renaming",
    "consider separating", "improve code quality",
    "for clarity", "for consistency",
]


# ── classifier ───────────────────────────────────────────────────────────────
def classify(items, parse_err, expected_type, human_comment):
    """Return (category, reason_str)."""

    # ── other_failure: unparseable / empty ─────────────────────────────────
    if parse_err == "parse_error" and not items:
        return "other_failure", "JSON parse failed, no fallback text"

    if not items:
        return "other_failure", "empty model output"

    gen_types = [it["type"] for it in items if it["type"]]
    gen_texts = [it["comment"] for it in items if it["comment"]]
    gen_text  = " ".join(gen_texts).lower().strip()

    if not gen_text:
        return "other_failure", "empty comment text after parsing"

    human_lower = human_comment.lower().strip()

    # ── detect sentiment ────────────────────────────────────────────────────
    human_positive = any(p in human_lower for p in HUMAN_POSITIVE_PATTERNS)
    model_positive = any(p in gen_text for p in MODEL_POSITIVE_PATTERNS)

    # ── 1. missed_important_issue ──────────────────────────────────────────
    #   Model says change is fine; human found a real problem.
    if model_positive and not human_positive:
        return "missed_important_issue", "model gave approval while human identified a problem"

    # ── 2. hallucinated_issue ──────────────────────────────────────────────
    #   Human approved; model invented a concern.
    if human_positive and not model_positive:
        return "hallucinated_issue", "model raised concern when human comment was positive/approving"

    # ── 3. redundant_restatement ────────────────────────────────────────────
    #   Comment describes code changes rather than evaluating them.
    desc_start = any(gen_text.startswith(p) for p in DESCRIPTION_STARTS)
    desc_mid   = sum(1 for p in DESCRIPTION_MID   if p in gen_text)
    desc_start2= sum(1 for p in DESCRIPTION_STARTS if p in gen_text[:200])
    if desc_start or desc_mid >= 2 or desc_start2 >= 3:
        return "redundant_restatement", "comment describes code changes rather than reviewing them"

    # ── 4. wrong_issue_type ────────────────────────────────────────────────
    #   Every generated type differs from the ground-truth type.
    if gen_types and expected_type:
        all_different = all(t != expected_type.lower() for t in gen_types)
        if all_different:
            return "wrong_issue_type", f"expected '{expected_type}', model produced {gen_types}"

    # ── 5. vague_feedback ─────────────────────────────────────────────────
    #   Generic, non-actionable advice.
    vague_score = sum(1 for p in VAGUE_PATTERNS if p in gen_text)
    if vague_score >= 2:
        return "vague_feedback", f"generic advice ({vague_score} patterns matched)"

    # ── 6. context_misunderstanding (default) ─────────────────────────────
    return (
        "context_misunderstanding",
        "model engaged with code but addressed wrong aspect of the concern",
    )


# ── load + classify ──────────────────────────────────────────────────────────
records = []
for model, prompt, fname in CONFIGS:
    path = BASE / fname
    if not path.exists():
        print(f"WARNING: {fname} not found, skipping")
        continue
    df = pd.read_csv(path, encoding="utf-8-sig")
    for _, row in df.iterrows():
        if row["judge_score"] != 0:
            continue  # only failed cases
        items, perr = parse_generated(row["comment_model"])
        cat, reason = classify(
            items, perr,
            str(row["type"]).strip().lower(),
            str(row["comment_original"]),
        )
        gen_text_combined = " | ".join(it["comment"] for it in items) if items else ""
        gen_types_str     = ", ".join(it["type"] for it in items if it["type"]) if items else ""
        records.append({
            "model":         model,
            "prompt":        prompt,
            "issue_type":    str(row["type"]).strip().lower(),
            "human_comment": str(row["comment_original"]),
            "model_comment": gen_text_combined[:400],
            "model_types":   gen_types_str,
            "rouge1":        row.get("rouge1", np.nan),
            "rouge2":        row.get("rouge2", np.nan),
            "rougeL":        row.get("rougeL", np.nan),
            "failure_cat":   cat,
            "reason":        reason,
        })

df_all = pd.DataFrame(records)
n_total_comments = sum(100 for _ in CONFIGS)   # each file has 100 rows
n_failed          = len(df_all)

print(f"Total generated comments analyzed : {n_total_comments}")
print(f"Failed comments (judge_score=0)   : {n_failed}")
print(f"Success rate (not classified)     : {n_total_comments - n_failed}")
print()


# ── A: dataset summary ────────────────────────────────────────────────────────
print("=" * 72)
print("A. DATASET SUMMARY")
print("=" * 72)
print(f"Files used: {len(CONFIGS)} main CSV files in {BASE}")
for model, prompt, fname in CONFIGS:
    path = BASE / fname
    df_tmp = pd.read_csv(path, encoding="utf-8-sig")
    n = len(df_tmp[df_tmp["judge_score"] == 0])
    print(f"  {fname:25s} -> {n:3d} failed / {len(df_tmp)} total")
print(f"\nColumns used: comment_original (human), comment_model (generated),")
print(f"  type (issue category), judge_score (0/1 binary)")
print(f"Docstr subset (experiments/docstr/) excluded — 40 rows each, separate eval scope.")
print()


# ── B: overall taxonomy ───────────────────────────────────────────────────────
print("=" * 72)
print("B. OVERALL FAILURE TAXONOMY")
print("=" * 72)
counts = df_all["failure_cat"].value_counts().reindex(CATEGORIES, fill_value=0)
df_B = pd.DataFrame({
    "failure_category":          counts.index,
    "count":                      counts.values,
    "percentage_of_failed_comments": (counts.values / n_failed * 100).round(1),
})
print(df_B.to_string(index=False))
df_B.to_csv(OUT / "error_taxonomy_overall.csv", index=False)
print()


# ── C: by model ───────────────────────────────────────────────────────────────
print("=" * 72)
print("C. FAILURE TAXONOMY BY MODEL")
print("=" * 72)
model_cats = df_all.groupby(["model", "failure_cat"]).size().unstack(fill_value=0)
model_cats = model_cats.reindex(columns=CATEGORIES, fill_value=0)
model_cats["total_failed"] = model_cats.sum(axis=1)
model_cats_pct = model_cats.div(model_cats["total_failed"], axis=0).multiply(100).round(1)
model_cats_pct["total_failed"] = model_cats["total_failed"]
print(model_cats.to_string())
print()
df_C = model_cats.reset_index()
df_C.to_csv(OUT / "error_taxonomy_by_model.csv", index=False)


# ── D: by model + prompt ──────────────────────────────────────────────────────
print("=" * 72)
print("D. FAILURE TAXONOMY BY MODEL AND PROMPT")
print("=" * 72)
mp_cats = df_all.groupby(["model", "prompt", "failure_cat"]).size().unstack(fill_value=0)
mp_cats = mp_cats.reindex(columns=CATEGORIES, fill_value=0)
mp_cats["total_failed"] = mp_cats.sum(axis=1)
print(mp_cats.to_string())
print()
df_D = mp_cats.reset_index()
df_D.to_csv(OUT / "error_taxonomy_by_model_prompt.csv", index=False)


# ── E: by issue type ──────────────────────────────────────────────────────────
print("=" * 72)
print("E. FAILURE TAXONOMY BY ISSUE TYPE")
print("=" * 72)
it_cats = df_all.groupby(["issue_type", "failure_cat"]).size().unstack(fill_value=0)
it_cats = it_cats.reindex(index=ISSUE_TYPES, columns=CATEGORIES, fill_value=0)
it_cats["total_failed"] = it_cats.sum(axis=1)
print(it_cats.to_string())
print()
df_E = it_cats.reset_index()
df_E.to_csv(OUT / "error_taxonomy_by_issue_type.csv", index=False)


# ── F: by model + issue type ──────────────────────────────────────────────────
print("=" * 72)
print("F. FAILURE TAXONOMY BY MODEL AND ISSUE TYPE")
print("=" * 72)
mit_cats = df_all.groupby(["model", "issue_type", "failure_cat"]).size().unstack(fill_value=0)
mit_cats = mit_cats.reindex(columns=CATEGORIES, fill_value=0)
mit_cats["total_failed"] = mit_cats.sum(axis=1)
print(mit_cats.to_string())
print()
df_F = mit_cats.reset_index()
df_F.to_csv(OUT / "error_taxonomy_by_model_issue_type.csv", index=False)


# ── G: representative examples ────────────────────────────────────────────────
print("=" * 72)
print("G. REPRESENTATIVE EXAMPLES")
print("=" * 72)

examples_records = []
rng = np.random.default_rng(99)

for cat in CATEGORIES:
    subset = df_all[df_all["failure_cat"] == cat]
    if subset.empty:
        print(f"\n[{cat}] — no cases found")
        continue
    # pick up to 2: prefer diversity of model
    chosen = []
    models_seen = set()
    for _, r in subset.sample(frac=1, random_state=42).iterrows():
        if r["model"] not in models_seen:
            chosen.append(r)
            models_seen.add(r["model"])
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        chosen = [subset.iloc[0]] if len(subset) > 0 else []

    print(f"\n─── {cat.upper()} ({len(subset)} cases) ───")
    for ex in chosen:
        print(f"  Model: {ex['model']} | Prompt: {ex['prompt']} | Issue type: {ex['issue_type']}")
        print(f"  Human : {str(ex['human_comment'])[:180]}")
        print(f"  Model : {str(ex['model_comment'])[:180]}")
        print(f"  Reason: {ex['reason']}")
        examples_records.append({
            "failure_category": cat,
            "model":            ex["model"],
            "prompt":           ex["prompt"],
            "issue_type":       ex["issue_type"],
            "human_comment":    ex["human_comment"][:300],
            "model_comment":    ex["model_comment"][:300],
            "reason":           ex["reason"],
        })

df_G = pd.DataFrame(examples_records)
df_G.to_csv(OUT / "error_taxonomy_examples.csv", index=False, encoding="utf-8-sig")


print("=" * 72)
print("H. OUTPUT FILES SAVED")
print("=" * 72)
for fn in [
    "error_taxonomy_overall.csv",
    "error_taxonomy_by_model.csv",
    "error_taxonomy_by_model_prompt.csv",
    "error_taxonomy_by_issue_type.csv",
    "error_taxonomy_by_model_issue_type.csv",
    "error_taxonomy_examples.csv",
]:
    p = OUT / fn
    print(f"  {'OK' if p.exists() else 'MISSING':6s}  {fn}")
