#!/usr/bin/env python3
"""Build content-preserving markdown recovery pairs.

Gold markdown → degrade to unstructured text → train pairs:
  {"input": degraded, "output": gold_markdown}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data_raw"
OUT = ROOT / "data"


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def has_structure(md: str) -> bool:
    checks = [
        bool(re.search(r"^#{1,6}\s+\S", md, re.M)),
        bool(re.search(r"^\s*[-*+]\s+\S", md, re.M)),
        bool(re.search(r"^\s*\d+\.\s+\S", md, re.M)),
        bool(re.search(r"\*\*[^*]+\*\*", md)),
        bool(re.search(r"```", md)),
        bool(re.search(r"^\|.+\|$", md, re.M)),
    ]
    return sum(checks) >= 2


def normalize_words(text: str) -> str:
    text = text.lower()
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def strip_markdown_light(text: str) -> str:
    """Content-ish strip for preservation checks (not the training degrader)."""
    text = re.sub(r"```[\s\S]*?```", lambda m: re.sub(r"^```\w*\n?|```$", "", m.group(0), flags=re.M), text)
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
    return normalize_words(text)


def word_coverage(a: str, b: str) -> float:
    aw = normalize_words(a).split()
    bw = normalize_words(b).split()
    if not aw:
        return 1.0
    counts: dict[str, int] = {}
    for w in bw:
        counts[w] = counts.get(w, 0) + 1
    missing = 0
    for w in aw:
        if counts.get(w, 0) > 0:
            counts[w] -= 1
        else:
            missing += 1
    return (len(aw) - missing) / len(aw)


def degrade_markdown(md: str, rng: random.Random) -> str:
    """Deterministic-enough noisy strip of markdown into messy plain text."""
    text = md

    # Fenced code → keep code, drop fences/lang
    def _code(m: re.Match) -> str:
        body = m.group(1)
        return body.strip("\n")

    text = re.sub(r"```(?:\w+)?\n([\s\S]*?)```", _code, text)

    # Headings → plain lines (sometimes keep title case, sometimes flatten)
    def _heading(m: re.Match) -> str:
        title = m.group(2).strip()
        if rng.random() < 0.3:
            return title.upper()
        return title

    text = re.sub(r"^(#{1,6})\s+(.*)$", _heading, text, flags=re.M)

    # Images / links → text only
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # Bold / italic / strike / inline code
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"__([^_]+)__", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"_([^_]+)_", r"\1", text)
    text = re.sub(r"~~([^~]+)~~", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)

    # Blockquotes
    text = re.sub(r"^>\s?", "", text, flags=re.M)

    # Task lists / bullets / numbered
    text = re.sub(r"^\s*[-*+]\s+\[[ xX]\]\s+", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", lambda m: rng.choice(["", "- ", "* ", "• "]), text, flags=re.M)
    text = re.sub(r"^\s*(\d+)\.\s+", lambda m: rng.choice([f"{m.group(1)}) ", f"{m.group(1)}. ", ""]), text, flags=re.M)

    # Tables → space-separated / csv-ish
    lines = []
    for line in text.splitlines():
        if re.match(r"^\s*\|.*\|\s*$", line):
            if re.match(r"^\s*\|?\s*[-:| ]+\|?\s*$", line):
                continue  # drop separator
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            cells = [c for c in cells if c]
            if rng.random() < 0.5:
                lines.append(" | ".join(cells))
            else:
                lines.append(", ".join(cells))
        elif re.match(r"^\s*---+\s*$", line):
            continue
        else:
            lines.append(line)
    text = "\n".join(lines)

    # Whitespace mess: randomly collapse blank lines / join paragraphs
    paras = re.split(r"\n\s*\n+", text)
    paras = [re.sub(r"[ \t]+", " ", p).strip() for p in paras if p.strip()]
    out_parts = []
    for p in paras:
        if rng.random() < 0.25:
            # squash internal newlines in this block
            p = re.sub(r"\n+", " ", p)
        out_parts.append(p)

    if rng.random() < 0.4:
        text = "\n".join(out_parts)
    else:
        text = "\n\n".join(out_parts)

    # Occasional extra space noise
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


def chunk_markdown(md: str, target_chars: tuple[int, int], rng: random.Random) -> list[str]:
    """Split long markdown on headings / blank lines into ~target sized chunks."""
    lo, hi = target_chars
    if lo <= len(md) <= hi:
        return [md]
    if len(md) < lo:
        return []

    # Split on markdown headings first
    parts = re.split(r"(?=^#{1,3}\s)", md, flags=re.M)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) <= 1:
        # fallback: paragraph chunks
        parts = [p.strip() for p in re.split(r"\n\s*\n+", md) if p.strip()]

    chunks: list[str] = []
    buf = ""
    for p in parts:
        if not buf:
            buf = p
        elif len(buf) + 2 + len(p) <= hi:
            buf = buf + "\n\n" + p
        else:
            if len(buf) >= lo:
                chunks.append(buf)
            elif lo <= len(p) <= hi:
                chunks.append(p)
                buf = ""
                continue
            else:
                # buf too short alone; still keep if somewhat useful
                if len(buf) >= lo // 2:
                    chunks.append(buf)
            buf = p
            # if single part too long, hard-slice
            while len(buf) > hi:
                # try cut at newline near boundary
                cut = buf.rfind("\n", lo, hi)
                if cut < lo:
                    cut = hi
                chunks.append(buf[:cut].strip())
                buf = buf[cut:].strip()
    if lo <= len(buf) <= hi * 1.15:
        chunks.append(buf)
    # shuffle lightly so we don't always take article heads
    if len(chunks) > 1 and rng.random() < 0.5:
        rng.shuffle(chunks)
    return chunks


def extract_mdfiles(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for i, line in enumerate(f):
            obj = json.loads(line)
            msgs = obj.get("messages") or []
            assistant = next((m["content"] for m in msgs if m.get("role") == "assistant"), None)
            if not assistant or not has_structure(assistant):
                continue
            rows.append(
                {
                    "source": "mdfiles",
                    "source_id": f"mdfiles-{i}",
                    "title": None,
                    "text": assistant,
                }
            )
    return rows


def iter_wikipedia(max_articles: int, rng: random.Random):
    ds = load_dataset("marin-community/wikipedia-markdown", split="train", streaming=True)
    # skip ahead a bit with random offsets in stream is hard; take first N after filter
    n = 0
    for row in ds:
        text = row.get("text") or ""
        if not has_structure(text):
            continue
        # skip tiny stubs
        if len(text) < 800:
            continue
        yield {
            "source": "wikipedia-markdown",
            "source_id": str(row.get("id")),
            "title": row.get("title"),
            "text": text,
        }
        n += 1
        if n >= max_articles:
            break


def make_pair(gold: str, source: str, source_id: str, title: str | None, rng: random.Random) -> dict | None:
    degraded = degrade_markdown(gold, rng)
    if not degraded or degraded == gold:
        return None
    # content must survive degradation
    if word_coverage(strip_markdown_light(gold), degraded) < 0.95:
        return None
    if word_coverage(degraded, strip_markdown_light(gold)) < 0.90:
        # degraded shouldn't invent much; allow some markdown artifacts removed
        pass
    uid = hashlib.sha1(f"{source}:{source_id}:{gold[:80]}".encode()).hexdigest()[:12]
    return {
        "id": uid,
        "source": source,
        "source_id": source_id,
        "title": title,
        "input": degraded,
        "output": gold,
        "meta": {
            "input_chars": len(degraded),
            "output_chars": len(gold),
            "approx_input_tokens": approx_tokens(degraded),
            "approx_output_tokens": approx_tokens(gold),
            "structures": {
                "heading": bool(re.search(r"^#{1,6}\s", gold, re.M)),
                "list": bool(re.search(r"^\s*([-*+]|\d+\.)\s", gold, re.M)),
                "bold": bool(re.search(r"\*\*[^*]+\*\*", gold)),
                "code": bool(re.search(r"```", gold)),
                "table": bool(re.search(r"^\|.+\|$", gold, re.M)),
            },
        },
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    tok = [r["meta"]["approx_output_tokens"] for r in rows]
    structs = {k: 0 for k in ["heading", "list", "bold", "code", "table"]}
    by_src: dict[str, int] = {}
    for r in rows:
        by_src[r["source"]] = by_src.get(r["source"], 0) + 1
        for k, v in r["meta"]["structures"].items():
            if v:
                structs[k] += 1
    return {
        "n": len(rows),
        "by_source": by_src,
        "token_avg": round(sum(tok) / len(tok), 1),
        "token_min": min(tok),
        "token_max": max(tok),
        "structure_counts": structs,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--target-chars-min", type=int, default=2800)
    ap.add_argument("--target-chars-max", type=int, default=4500)
    ap.add_argument("--wiki-articles", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    target = (args.target_chars_min, args.target_chars_max)
    need = args.n_train + args.n_val

    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    gold_docs: list[dict] = []

    mdfiles_path = RAW / "mdfiles.jsonl"
    if mdfiles_path.exists():
        print(f"Loading MDFiles from {mdfiles_path}...")
        gold_docs.extend(extract_mdfiles(mdfiles_path))
        print(f"  mdfiles structured docs: {sum(1 for d in gold_docs if d['source']=='mdfiles')}")

    print(f"Streaming wikipedia-markdown (up to {args.wiki_articles} articles)...")
    for doc in iter_wikipedia(args.wiki_articles, rng):
        gold_docs.append(doc)
    print(f"  total gold docs: {len(gold_docs)}")

    pairs: list[dict] = []
    seen = set()
    rng.shuffle(gold_docs)

    for doc in gold_docs:
        if len(pairs) >= need:
            break
        chunks = chunk_markdown(doc["text"], target, rng)
        # also accept shorter MDFiles wholes if in range-ish
        if not chunks and target[0] // 2 <= len(doc["text"]) <= target[1]:
            chunks = [doc["text"]]
        for chunk in chunks:
            if not has_structure(chunk):
                continue
            pair = make_pair(chunk, doc["source"], doc["source_id"], doc.get("title"), rng)
            if not pair:
                continue
            if pair["id"] in seen:
                continue
            seen.add(pair["id"])
            pairs.append(pair)
            if len(pairs) >= need:
                break

    rng.shuffle(pairs)
    # doc-levelish split: by source_id hash
    train, val = [], []
    for p in pairs:
        bucket = int(hashlib.md5(str(p["source_id"]).encode()).hexdigest(), 16) % 100
        if bucket < 10 and len(val) < args.n_val:
            val.append(p)
        else:
            train.append(p)
    # top up val if needed
    while len(val) < min(args.n_val, len(pairs) // 10) and train:
        val.append(train.pop())
    train = train[: args.n_train]
    val = val[: args.n_val]

    write_jsonl(OUT / "train.jsonl", train)
    write_jsonl(OUT / "val.jsonl", val)

    # sample preview
    preview = train[:3] + val[:2]
    write_jsonl(OUT / "preview.jsonl", preview)

    stats = {"train": summarize(train), "val": summarize(val), "total_pairs_built": len(pairs)}
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    print(f"Wrote {OUT/'train.jsonl'} and {OUT/'val.jsonl'}")


if __name__ == "__main__":
    main()
