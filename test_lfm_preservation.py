#!/usr/bin/env python3
"""POC: LFM2.5-350M via LM Studio — format notes to markdown, check content preservation."""

from __future__ import annotations

import json
import re
import urllib.request
from pathlib import Path

from datasets import load_dataset

API = "http://localhost:1234/v1/chat/completions"
MODEL = "vibethinker-3b"
OUT_DIR = Path(__file__).resolve().parent / "poc_results_vibethinker_nothink"
N_SAMPLES = 10
TARGET_CHARS = (2800, 4500)  # ~700–1100 tokens rough
# VibeThinker has no native reasoning=off; empty think prefill skips reasoning.
THINK_OFF_PREFILL = "<think>\n\n</think>\n"

SYSTEM = """You convert unstructured text into Markdown.
STRICT RULES:
1. Keep ALL original wording. Do not summarize, delete, paraphrase, or reorder content.
2. Only ADD markdown formatting (headings, lists, bold, etc.) where helpful.
3. Every sentence/word from the input must appear in the output.
4. Output ONLY the markdown document, no preamble."""


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_markdown(text: str) -> str:
    text = re.sub(r"```[\s\S]*?```", lambda m: m.group(0).strip("`"), text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*\d+\.\s+", "", text, flags=re.M)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"^>\s?", "", text, flags=re.M)
    text = re.sub(r"^\|.*\|$", lambda m: m.group(0).replace("|", " "), text, flags=re.M)
    text = re.sub(r"^[-:| ]+$", "", text, flags=re.M)
    return normalize_text(text)


def coverage(input_text: str, output_text: str) -> dict:
    src = normalize_text(input_text)
    out = strip_markdown(output_text)
    src_words = src.split()
    out_words = out.split()
    if not src_words:
        return {"coverage": 1.0, "missing_words": 0, "extra_words": 0, "len_ratio": 1.0}

    out_counts: dict[str, int] = {}
    for w in out_words:
        out_counts[w] = out_counts.get(w, 0) + 1

    missing = 0
    for w in src_words:
        if out_counts.get(w, 0) > 0:
            out_counts[w] -= 1
        else:
            missing += 1

    covered = len(src_words) - missing
    return {
        "src_words": len(src_words),
        "out_words": len(out_words),
        "missing_words": missing,
        "coverage": covered / len(src_words),
        "len_ratio": len(out_words) / max(1, len(src_words)),
        "char_ratio": len(output_text) / max(1, len(input_text)),
    }


def chat(text: str) -> tuple[str, dict]:
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": text},
            # Prefill closed think block so the model does not emit reasoning.
            {"role": "assistant", "content": THINK_OFF_PREFILL},
        ],
        "temperature": 0.1,
        "max_tokens": 4096,
    }
    req = urllib.request.Request(
        API,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode())
    msg = data["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    # If prefill leaked into content, strip a leading empty think block.
    content = re.sub(r"^<think>\s*</think>\s*", "", content)
    usage = data.get("usage", {})
    stats = {
        "input_tokens": usage.get("prompt_tokens"),
        "total_output_tokens": usage.get("completion_tokens"),
        "reasoning_output_tokens": (usage.get("completion_tokens_details") or {}).get(
            "reasoning_tokens", 0
        ),
        "finish_reason": data["choices"][0].get("finish_reason"),
    }
    return content, stats


def pick_samples(ds, n: int = N_SAMPLES):
    picked = []
    for i, row in enumerate(ds):
        src = row["source"]
        if not isinstance(src, str):
            continue
        if not (TARGET_CHARS[0] <= len(src) <= TARGET_CHARS[1]):
            continue
        picked.append(
            {
                "idx": i,
                "meeting_id": row.get("meeting_id"),
                "city": row.get("city"),
                "text": src,
                "approx_tokens": approx_tokens(src),
            }
        )
        if len(picked) >= n:
            break
    return picked


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading MeetingBank-transcript (train)...")
    ds = load_dataset("lytang/MeetingBank-transcript", split="train")
    samples = pick_samples(ds)
    print(f"Picked {len(samples)} notes in ~{TARGET_CHARS} chars")

    seed_path = OUT_DIR / "seed_10.jsonl"
    with seed_path.open("w") as f:
        for s in samples:
            f.write(json.dumps({k: v for k, v in s.items() if k != "text"}) + "\n")
            # also store full texts separately
    for j, s in enumerate(samples):
        (OUT_DIR / f"input_{j:02d}.txt").write_text(s["text"])

    results = []
    for j, s in enumerate(samples):
        print(f"\n=== [{j}] meeting={s['meeting_id']} ~tok={s['approx_tokens']} ===")
        try:
            output, stats = chat(s["text"])
        except Exception as e:
            print(f"API error: {e}")
            results.append({"idx": j, "error": str(e)})
            continue

        (OUT_DIR / f"output_{j:02d}.md").write_text(output)
        metrics = coverage(s["text"], output)
        row = {
            "idx": j,
            "meeting_id": s["meeting_id"],
            "city": s["city"],
            "approx_input_tokens": s["approx_tokens"],
            "api_stats": stats,
            **metrics,
            "pass_strict": metrics["coverage"] >= 0.98 and metrics["missing_words"] <= 5,
            "pass_loose": metrics["coverage"] >= 0.90,
        }
        results.append(row)
        print(
            f"coverage={metrics['coverage']:.1%} missing={metrics['missing_words']} "
            f"len_ratio={metrics['len_ratio']:.2f} "
            f"strict={'PASS' if row['pass_strict'] else 'FAIL'} "
            f"loose={'PASS' if row['pass_loose'] else 'FAIL'}"
        )
        print(f"output preview: {output[:180]!r}...")

    summary_path = OUT_DIR / "summary.json"
    summary_path.write_text(json.dumps(results, indent=2))

    ok_strict = sum(1 for r in results if r.get("pass_strict"))
    ok_loose = sum(1 for r in results if r.get("pass_loose"))
    print("\n========== SUMMARY ==========")
    print(f"strict (>=98% coverage): {ok_strict}/{len(results)}")
    print(f"loose  (>=90% coverage): {ok_loose}/{len(results)}")
    print(f"Wrote: {OUT_DIR}")


if __name__ == "__main__":
    main()
