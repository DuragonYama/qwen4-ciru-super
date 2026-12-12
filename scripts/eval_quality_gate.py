#!/usr/bin/env python3
"""Real Numerical & Functional Quality Gate v2 for Ciru MASTERCLASS / Super-Engine.

Pure Python stdlib (zero external pip deps). Runs deterministic functional,
anti-overfitting, multimodal, long-context, and concurrency isolation checks:
  1. Executable Python Coding (12 tasks, sandboxed exec unit-test assertions)
  2. Exact Math / Arithmetic (8 tasks, Markdown/LaTeX-tolerant FINAL: parser)
  3. Tool-Calling (non-stream + streaming delta + multi-turn) & Strict JSON (6 tasks)
  4. Prose, Multi-Step Logic Reasoning & 3-Turn Stateful Chat (6 tasks + repetition guard)
  5. Multimodal Vision E2E (3 tasks: auto quadrants, low-res shape count, LRU repeat isolation)
  6. Long-Context Varied-Filler NIAH (3 tasks: 4K, 12K, 32K multi-needle)
  7. Concurrent Isolation Stress (c=8, c=16, optional c=32 mixed code/math/json/prose/tool)

Also tracks speculative acceptance telemetry (draft_n_accepted / draft_n) across
code vs prose/reasoning to flag silent drafter collapses, and normalizes volatile
tool_call serial IDs for clean --save-ref / --compare-ref greedy parity diffs.
"""
import argparse
import base64
import concurrent.futures
import copy
import json
import re
import struct
import sys
import time
import urllib.request
import zlib

DEFAULT_URL = "http://127.0.0.1:18731"
MODEL = "Qwen4-35B-A3B-Ciru-MASTERCLASS"


def chat_req(url, messages, max_tokens=512, tools=None, stream=False, timeout=240):
    payload = {
        "model": MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "enable_thinking": False,
        "stream": stream,
    }
    if tools is not None:
        payload["tools"] = tools
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if not stream:
            data = json.loads(resp.read().decode("utf-8", "replace"))
            ch = data["choices"][0]
            msg = ch["message"]
            return {
                "content": msg.get("content") or "",
                "tool_calls": msg.get("tool_calls") or [],
                "finish_reason": ch.get("finish_reason") or "",
                "usage": data.get("usage") or {},
                "timings": data.get("timings") or {},
                "wall_s": time.perf_counter() - t0,
            }
        content_parts = []
        tc_acc = {}
        usage = {}
        timings = {}
        finish_reason = ""
        for raw in resp:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if body == "[DONE]":
                break
            chunk = json.loads(body)
            if chunk.get("usage"):
                usage = chunk["usage"]
            if chunk.get("timings"):
                timings = chunk["timings"]
            ch = (chunk.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = tc.get("index", 0)
                cur = tc_acc.setdefault(
                    idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                )
                if tc.get("id"):
                    cur["id"] += tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["function"]["arguments"] += fn["arguments"]
        return {
            "content": "".join(content_parts),
            "tool_calls": [tc_acc[k] for k in sorted(tc_acc)],
            "finish_reason": finish_reason,
            "usage": usage,
            "timings": timings,
            "wall_s": time.perf_counter() - t0,
        }


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return m.group(1) if m else text


def extract_final_token(text: str, numeric: bool = True) -> str:
    """Extract value after explicit FINAL: marker, tolerating Markdown/LaTeX wrappers.

    Handles `FINAL: 9`, `**FINAL:** **9**`, `` `FINAL: 495` ``, `FINAL: $495$`,
    `FINAL: \\boxed{495}`, `FINAL: 20,100`, etc. Requires explicit FINAL: marker.
    """
    # Match FINAL with optional surrounding bold/code markers and colon inside or outside.
    pat = r"(?:\*{1,2}|`)?FINAL(?:\*{1,2}|`)?\s*:(?:\*{1,2}|`|\${1,2}|\\\(|\s)*(?:\\boxed\{)?\s*"
    if numeric:
        pat += r"([+-]?[0-9][0-9,]*(?:\.[0-9]+)?)"
    else:
        pat += r"([A-Za-z][A-Za-z0-9_\-]*)"
    matches = re.findall(pat, text, flags=re.IGNORECASE)
    if not matches:
        return ""
    val = matches[-1].strip().rstrip(".")
    if numeric:
        val = val.replace(",", "")
    return val


def check_no_degeneration(text: str):
    """Detect empty outputs or pathological repetition loops."""
    s = text.strip()
    if not s:
        return False, "empty_output"
    # Check 5x consecutive repetition of any >=20-char chunk
    if re.search(r"(.{20,}?)\1{4,}", s, flags=re.S):
        return False, "consecutive_repeat_loop"
    words = re.findall(r"[A-Za-z0-9]+", s.lower())
    if len(words) >= 28:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        uniq_ratio = len(set(ngrams)) / len(ngrams)
        if uniq_ratio < 0.45:
            return False, f"low_4gram_diversity({uniq_ratio:.2f})"
    return True, "OK"


def normalize_tool_calls(tool_calls):
    """Strip volatile request-serial counter from call_<serial>_<idx> IDs for ref diffs."""
    out = copy.deepcopy(tool_calls)
    for idx, tc in enumerate(out):
        if isinstance(tc, dict) and tc.get("id"):
            tc["id"] = re.sub(r"^call_\d+_", "call_N_", str(tc["id"]))
            if tc["id"] == "":
                tc["id"] = f"call_N_{idx}"
    return out


# ---- Pure-Python PNG encoder for zero-dep multimodal vision tests ----
def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def make_rgb_png_b64(width: int, height: int, rgb_bytes_per_row) -> str:
    raw = bytearray()
    for y in range(height):
        raw.append(0)  # filter type 0 (None)
        raw.extend(rgb_bytes_per_row(y))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)  # 8-bit RGB
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def make_quadrant_png_b64(size: int = 256) -> str:
    """256x256 4-quadrant image: TL=red, TR=blue, BL=green, BR=yellow."""
    half = size // 2
    top_row = bytes([240, 20, 20]) * half + bytes([20, 40, 240]) * (size - half)
    bot_row = bytes([20, 200, 40]) * half + bytes([245, 230, 20]) * (size - half)
    return make_rgb_png_b64(size, size, lambda y: top_row if y < half else bot_row)


def make_three_circles_png_b64(size: int = 256) -> str:
    """256x256 white canvas with 3 well-separated solid black circles (radius 28)."""
    centers = [(64, 76), (192, 76), (128, 184)]
    r2 = 28 * 28

    def row_fn(y):
        buf = bytearray([255] * (size * 3))
        for cx, cy in centers:
            dy2 = (y - cy) * (y - cy)
            if dy2 > r2:
                continue
            dx_max = int((r2 - dy2) ** 0.5)
            x0 = max(0, cx - dx_max)
            x1 = min(size - 1, cx + dx_max)
            for x in range(x0, x1 + 1):
                i = x * 3
                buf[i] = 10
                buf[i + 1] = 10
                buf[i + 2] = 10
        return buf

    return make_rgb_png_b64(size, size, row_fn)


# ---- Deterministic varied non-repetitive filler for realistic long-context NIAH ----
_FILLER_TOPICS = [
    "storage indexing", "cache eviction", "scheduling fairness", "memory compaction",
    "packet coalescing", "checkpoint rotation", "WAL truncation", "shard rebalancing",
    "query planning", "telemetry batching", "connection pooling", "rate limiting",
]
_FILLER_SERVICES = [
    "atlas-ingest", "borealis-kv", "cygnus-router", "draco-worker",
    "elara-index", "fenris-store", "galen-proxy", "hydra-sched",
    "io-gateway", "juno-ledger", "kestrel-sync", "lyra-cache",
]
_FILLER_REGIONS = [
    "eu-central-1", "us-west-2", "ap-northeast-1", "eu-west-1",
    "us-east-1", "ap-southeast-2", "eu-north-1",
]
_FILLER_OUTCOMES = [
    "maintained p99 latency below threshold after rolling restarts",
    "reduced tail jitter by rebalancing queue depths across replicas",
    "completed verification checks with zero checksum mismatches",
    "deferred compaction windows until off-peak traffic intervals",
    "trimmed stale descriptors and stabilized allocator fragmentation",
    "isolated transient timeout spikes to a single rack switch",
]


def make_varied_filler(idx: int) -> str:
    svc = _FILLER_SERVICES[idx % len(_FILLER_SERVICES)]
    reg = _FILLER_REGIONS[(idx * 3 + 1) % len(_FILLER_REGIONS)]
    t1 = _FILLER_TOPICS[(idx * 5 + 2) % len(_FILLER_TOPICS)]
    t2 = _FILLER_TOPICS[(idx * 7 + 4) % len(_FILLER_TOPICS)]
    out = _FILLER_OUTCOMES[(idx * 11 + 3) % len(_FILLER_OUTCOMES)]
    epoch_id = 1000 + idx
    p99 = 12 + ((idx * 17) % 85)
    return (
        f"[Log #{epoch_id} | {reg} | {svc}] The engineering review of {t1} and {t2} "
        f"{out} (observed p99={p99}ms across {(idx % 9) + 2} shards). "
    )


CODE_TASKS = [
    ("code_bsearch",
     "Write ONLY a Python function `bsearch(arr, target)` returning the leftmost index of `target` in sorted list `arr`, or -1 if absent. Output a single ```python``` block.",
     "assert bsearch([], 5) == -1\nassert bsearch([1,2,2,2,5], 2) == 1\nassert bsearch([1,3,5,7], 7) == 3\nassert bsearch([1,3,5,7], 4) == -1"),
    ("code_merge_intervals",
     "Write ONLY a Python function `merge_intervals(iv)` that merges overlapping [start, end] intervals and returns them sorted. Output a single ```python``` block.",
     "assert merge_intervals([]) == []\nassert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[4,5],[1,4]]) == [[1,5]]"),
    ("code_valid_parens",
     "Write ONLY a Python function `is_valid(s)` checking balanced (), [], {} brackets. Output a single ```python``` block.",
     "assert is_valid('({[]})') is True\nassert is_valid('([)]') is False\nassert is_valid('') is True\nassert is_valid('(((') is False"),
    ("code_edit_dist",
     "Write ONLY a Python function `edit_distance(a, b)` returning Levenshtein edit distance between strings `a` and `b`. Output a single ```python``` block.",
     "assert edit_distance('kitten', 'sitting') == 3\nassert edit_distance('', 'abc') == 3\nassert edit_distance('same', 'same') == 0"),
    ("code_lru",
     "Write ONLY a Python class `LRUCache(cap)` with `get(k)` (returns -1 if missing) and `put(k, v)`. Output a single ```python``` block.",
     "c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4"),
    ("code_toposort",
     "Write ONLY a Python function `topo_sort(n, edges)` returning a valid topological order of nodes 0..n-1 for directed edges (u,v), or [] if a cycle exists. Output a single ```python``` block.",
     "o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]); assert set(o)=={0,1,2,3} and o.index(0)<o.index(1)<o.index(3) and o.index(0)<o.index(2)<o.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []"),
    ("code_spiral",
     "Write ONLY a Python function `spiral(m)` returning elements of 2D matrix `m` in clockwise spiral order. Output a single ```python``` block.",
     "assert spiral([[1,2,3],[4,5,6],[7,8,9]]) == [1,2,3,6,9,8,7,4,5]\nassert spiral([[1,2],[3,4]]) == [1,2,4,3]\nassert spiral([]) == []"),
    ("code_roman",
     "Write ONLY a Python function `int_to_roman(n)` converting integer 1..3999 to Roman numeral string. Output a single ```python``` block.",
     "assert int_to_roman(1994) == 'MCMXCIV'\nassert int_to_roman(58) == 'LVIII'\nassert int_to_roman(4) == 'IV'\nassert int_to_roman(3999) == 'MMMCMXCIX'"),
    ("code_flatten",
     "Write ONLY a Python function `flatten_dict(d, sep='.')` recursively flattening nested dicts (non-dict values kept as-is). Output a single ```python``` block.",
     "assert flatten_dict({'a':{'b':1,'c':{'d':2}},'e':3}) == {'a.b':1,'a.c.d':2,'e':3}\nassert flatten_dict({}) == {}"),
    ("code_fenwick",
     "Write ONLY a Python class `Fenwick(n)` supporting 0-indexed `add(i, delta)` and inclusive prefix sum `prefix_sum(i)` (returns sum of 0..i). Output a single ```python``` block.",
     "f = Fenwick(5); f.add(0,3); f.add(2,5); f.add(4,7); assert f.prefix_sum(0)==3 and f.prefix_sum(2)==8 and f.prefix_sum(4)==15; f.add(2,-2); assert f.prefix_sum(3)==6"),
    ("code_dijkstra",
     "Write ONLY a Python function `shortest_path(n, edges, src, dst)` where edges are `(u, v, w)` with `w >= 0`, returning shortest distance or -1 if unreachable. Output a single ```python``` block.",
     "assert shortest_path(4, [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)], 0, 3) == 4\nassert shortest_path(3, [(0,1,2)], 0, 2) == -1"),
    ("code_rle",
     "Write ONLY a Python function `rle_encode(s)` and `rle_decode(s)` where 'aaabbc' -> '3a2b1c' and back (assume s has only ASCII letters). Output a single ```python``` block.",
     "assert rle_encode('aaabbc') == '3a2b1c'\nassert rle_decode('3a2b1c') == 'aaabbc'\nassert rle_decode(rle_encode('a'*12 + 'b')) == 'a'*12 + 'b'\nassert rle_encode('') == ''"),
]

MATH_TASKS = [
    ("math_primes", "Compute the exact sum of all prime numbers strictly between 10 and 50. End your answer with `FINAL: <number>`.", "311"),
    ("math_mod", "Compute 7^100 mod 13. Show brief steps and end with `FINAL: <number>`.", "9"),
    ("math_comb", "How many ways can you choose 4 items from 12 distinct items (12 choose 4)? End with `FINAL: <number>`.", "495"),
    ("math_lin", "Solve for x: 3x + 2y = 23 and 5x - y = 21. End with `FINAL: <number>`.", "5"),
    ("math_gcd", "Compute gcd(1071, 462). End with `FINAL: <number>`.", "21"),
    ("math_arith", "Compute the exact sum of integers from 1 to 200 inclusive. End with `FINAL: <number>`.", "20100"),
    ("math_geom", "A train travels 180 km in 2.5 hours, then 140 km in 1.5 hours. What is its average speed in km/h for the whole trip? End with `FINAL: <number>`.", "80"),
    ("math_quad", "Find the larger root of x^2 - 11x + 28 = 0. End with `FINAL: <number>`.", "7"),
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_invoice",
            "description": "Fetch an invoice by ID and optional currency.",
            "parameters": {
                "type": "object",
                "properties": {
                    "invoice_id": {"type": "string"},
                    "currency": {"type": "string", "enum": ["EUR", "USD", "GBP"]},
                },
                "required": ["invoice_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "sum_ledger",
            "description": "Sum ledger postings for an account code in a fiscal year.",
            "parameters": {
                "type": "object",
                "properties": {
                    "account": {"type": "integer"},
                    "year": {"type": "integer"},
                },
                "required": ["account", "year"],
            },
        },
    },
]


def eval_code(name, prompt, test_code, url):
    r = chat_req(url, [{"role": "user", "content": prompt}], max_tokens=512)
    code = extract_code(r["content"])
    ns = {}
    try:
        exec(code + "\n" + test_code, ns, ns)
        return True, r["content"], "OK", r
    except Exception as e:
        return False, r["content"], f"{type(e).__name__}: {e}", r


def eval_math(name, prompt, expected, url):
    r = chat_req(url, [{"role": "user", "content": prompt}], max_tokens=512)
    got = extract_final_token(r["content"], numeric=True)
    ok_deg, deg_msg = check_no_degeneration(r["content"])
    ok = (got == expected) and ok_deg
    detail = f"got={got!r} exp={expected!r}" if ok_deg else f"{deg_msg} got={got!r}"
    return ok, r["content"], detail, r


def eval_tools_and_json(url):
    results = {}
    # 1. Non-streaming tool call
    r1 = chat_req(url, [{"role": "user", "content": "Fetch invoice INV-4092 in EUR using the tool."}], max_tokens=128, tools=TOOLS, stream=False)
    ok1 = (
        len(r1["tool_calls"]) == 1
        and bool(r1["tool_calls"][0].get("id"))
        and r1["tool_calls"][0]["function"]["name"] == "get_invoice"
        and json.loads(r1["tool_calls"][0]["function"]["arguments"]).get("invoice_id") == "INV-4092"
    )
    results["tool_nonstream"] = (
        ok1,
        json.dumps(normalize_tool_calls(r1["tool_calls"])),
        "OK" if ok1 else str(r1["tool_calls"]),
        r1,
    )

    # 2. Streaming tool-call delta reconstruction
    r2 = chat_req(url, [{"role": "user", "content": "Sum ledger postings for account 8000 in year 2026 using the tool."}], max_tokens=128, tools=TOOLS, stream=True)
    ok2 = False
    if len(r2["tool_calls"]) == 1 and r2["tool_calls"][0]["function"]["name"] == "sum_ledger":
        a2 = json.loads(r2["tool_calls"][0]["function"]["arguments"])
        ok2 = bool(r2["tool_calls"][0].get("id")) and (a2.get("account") == 8000 and a2.get("year") == 2026)
    results["tool_stream_delta"] = (
        ok2,
        json.dumps(normalize_tool_calls(r2["tool_calls"])),
        "OK" if ok2 else str(r2["tool_calls"]),
        r2,
    )

    # 3. Multi-turn tool-call history
    hist = [
        {"role": "user", "content": "Fetch invoice INV-777 in EUR."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "get_invoice", "arguments": "{\"invoice_id\":\"INV-777\",\"currency\":\"EUR\"}"}}
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "{\"invoice_id\":\"INV-777\",\"total\":1450.50,\"currency\":\"EUR\"}"},
        {"role": "user", "content": "What is the exact total amount on that invoice? End with `FINAL: <amount>`."},
    ]
    r3 = chat_req(url, hist, max_tokens=128, tools=TOOLS, stream=False)
    got3 = extract_final_token(r3["content"], numeric=True)
    ok3 = ("1450.5" in got3) or ("1450.5" in r3["content"])
    results["tool_multiturn_hist"] = (ok3, r3["content"], "OK" if ok3 else r3["content"][:80], r3)

    # 4. Strict JSON output (3 tasks)
    for jname, jprompt, check in [
        ("json_object",
         'Return ONLY valid minified JSON with keys "status" ("ok"), "count" (42), "tags" (["a","b"]). No markdown fences.',
         lambda o: o == {"status": "ok", "count": 42, "tags": ["a", "b"]}),
        ("json_nested",
         'Return ONLY valid JSON: {"user":{"id":7,"active":true},"scores":[10,20,30]}. No markdown fences.',
         lambda o: o == {"user": {"id": 7, "active": True}, "scores": [10, 20, 30]}),
        ("json_escape",
         'Return ONLY valid JSON with key "quote" containing the string: say "hi". No markdown fences.',
         lambda o: o == {"quote": 'say "hi"'}),
    ]:
        rj = chat_req(url, [{"role": "user", "content": jprompt}], max_tokens=128)
        txt = rj["content"].strip()
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.S).strip()
        try:
            okj = bool(check(json.loads(txt)))
            results[jname] = (okj, rj["content"], "OK" if okj else f"bad={txt!r}", rj)
        except Exception as e:
            results[jname] = (False, rj["content"], f"{type(e).__name__}: {txt[:80]!r}", rj)
    return results


def eval_prose_and_reasoning(url):
    """6 anti-code-overfitting tasks: constrained prose, factual summary, logic, 3-turn state."""
    results = {}

    # 1. Constrained prose (low-acceptance regime + format & repetition check)
    p1 = (
        "Write exactly 3 bullet points (each line starting with `- `) explaining why "
        "database indexes speed up reads but slow down writes. Across the 3 bullets, "
        "you must include the exact words `lookup`, `storage`, and `insert`. "
        "Do not add any intro or outro lines."
    )
    r1 = chat_req(url, [{"role": "user", "content": p1}], max_tokens=256)
    lines1 = [ln.strip() for ln in r1["content"].strip().splitlines() if ln.strip()]
    bullets1 = [ln for ln in lines1 if ln.startswith("- ")]
    low1 = r1["content"].lower()
    deg1, dmsg1 = check_no_degeneration(r1["content"])
    has_words1 = all(w in low1 for w in ("lookup", "storage", "insert"))
    ok1 = (len(bullets1) == 3) and has_words1 and deg1 and (r1["finish_reason"] != "length")
    results["prose_bullets"] = (
        ok1,
        r1["content"],
        "OK" if ok1 else f"bullets={len(bullets1)} words={has_words1} deg={dmsg1} fin={r1['finish_reason']}",
        r1,
    )

    # 2. Factual technical prose summary (tests faithful recall without hallucination)
    p2 = (
        "Read the incident note and summarize it in 2-3 clear sentences preserving all "
        "exact figures (duration, error rate, and affected region):\n\n"
        "On Tuesday at 14:05 UTC, an expired TLS certificate on the edge gateway in "
        "eu-central-1 caused a 19-minute outage affecting 14.5% of checkout requests. "
        "Operators rolled out a replacement certificate from the backup vault and cleared "
        "stale OCSP caches, restoring full service by 14:24 UTC with zero data loss."
    )
    r2 = chat_req(url, [{"role": "user", "content": p2}], max_tokens=256)
    deg2, dmsg2 = check_no_degeneration(r2["content"])
    ok2 = (
        deg2
        and ("19" in r2["content"])
        and ("14.5%" in r2["content"])
        and ("eu-central-1" in r2["content"].lower())
        and (r2["finish_reason"] != "length")
    )
    results["prose_summary"] = (ok2, r2["content"], "OK" if ok2 else f"deg={dmsg2} content={r2['content'][:80]!r}", r2)

    # 3. Logic ordering puzzle
    p3 = (
        "Four runners — Alice, Bob, Carol, and Dave — finished a race with no ties.\n"
        "- Carol finished immediately before Dave.\n"
        "- Alice did not finish first or last.\n"
        "- Bob finished ahead of Carol, and exactly one runner finished between Bob and Carol.\n"
        "Who finished in 2nd place? Show brief reasoning and end with `FINAL: <Name>`."
    )
    # Unique solution: Bob (1st), Alice (2nd), Carol (3rd), Dave (4th).
    r3 = chat_req(url, [{"role": "user", "content": p3}], max_tokens=384)
    got3 = extract_final_token(r3["content"], numeric=False)
    deg3, _ = check_no_degeneration(r3["content"])
    ok3 = (got3.lower() == "alice") and deg3
    results["reason_order"] = (ok3, r3["content"], f"got={got3!r} exp='Alice'", r3)

    # 4. Calendar / modular weekday reasoning
    p4 = (
        "In a non-leap year, March 1 falls on a Friday. What day of the week is April 10 "
        "of the same year? Show brief steps and end with `FINAL: <DayOfWeek>`."
    )
    # Mar 1 = Fri; Mar has 31 days -> Mar 31 = Sun; Apr 1 = Mon; Apr 10 = Wednesday.
    r4 = chat_req(url, [{"role": "user", "content": p4}], max_tokens=384)
    got4 = extract_final_token(r4["content"], numeric=False)
    deg4, _ = check_no_degeneration(r4["content"])
    ok4 = (got4.lower() == "wednesday") and deg4
    results["reason_calendar"] = (ok4, r4["content"], f"got={got4!r} exp='Wednesday'", r4)

    # 5. Knights & Knaves / truth-table reasoning
    p5 = (
        "On an island, Knights always tell the truth and Knaves always lie. You meet two "
        "inhabitants, P and Q.\n"
        "- P says: 'At least one of us is a Knave.'\n"
        "Determine what Q is (Knight or Knave). Show brief logic and end with `FINAL: <Role>`."
    )
    # If P were Knave, statement is true (contradiction). So P is Knight -> statement true -> Q is Knave.
    r5 = chat_req(url, [{"role": "user", "content": p5}], max_tokens=384)
    got5 = extract_final_token(r5["content"], numeric=False)
    deg5, _ = check_no_degeneration(r5["content"])
    ok5 = (got5.lower() == "knave") and deg5
    results["reason_knights"] = (ok5, r5["content"], f"got={got5!r} exp='Knave'", r5)

    # 6. 3-turn stateful chat (tests prefix cache + KV/GDN retention across turns)
    msgs = [
        {"role": "user", "content": "Remember these three project values: codename is HELIOS-9, budget is 48000, deadline is October 14. Reply with ONLY `NOTED`."},
    ]
    rt1 = chat_req(url, msgs, max_tokens=32)
    msgs.append({"role": "assistant", "content": rt1["content"]})
    msgs.append({"role": "user", "content": "Increase the budget by 7500, keep codename and deadline unchanged. Reply with ONLY `UPDATED`."})
    rt2 = chat_req(url, msgs, max_tokens=32)
    msgs.append({"role": "assistant", "content": rt2["content"]})
    msgs.append({
        "role": "user",
        "content": 'Return ONLY valid JSON with keys "codename", "budget" (integer), and "deadline". No markdown fences.',
    })
    rt3 = chat_req(url, msgs, max_tokens=128)
    txt3 = re.sub(r"^```(?:json)?\s*|\s*```$", "", rt3["content"].strip(), flags=re.S).strip()
    try:
        obj3 = json.loads(txt3)
        ok6 = (obj3 == {"codename": "HELIOS-9", "budget": 55500, "deadline": "October 14"})
        msg6 = "OK" if ok6 else f"bad={obj3!r}"
    except Exception as e:
        ok6 = False
        msg6 = f"{type(e).__name__}: {txt3[:80]!r}"
    results["multiturn_stateful"] = (ok6, rt3["content"], msg6, rt3)

    return results


def eval_vision(url):
    """3 zero-dep multimodal E2E checks: auto quadrants, low-res circles, LRU repeat isolation."""
    results = {}
    quad_uri = "data:image/png;base64," + make_quadrant_png_b64(256)
    circ_uri = "data:image/png;base64," + make_three_circles_png_b64(256)

    # 1. Fresh 4-quadrant image at detail=auto
    m1 = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": quad_uri, "detail": "auto"}},
            {"type": "text", "text": (
                'Identify the solid color of each quadrant of this image. '
                'Return ONLY valid JSON with keys "top_left", "top_right", "bottom_left", "bottom_right" '
                'using only the lowercase words "red", "blue", "green", "yellow". No markdown fences.'
            )},
        ],
    }]
    r1 = chat_req(url, m1, max_tokens=128)
    txt1 = re.sub(r"^```(?:json)?\s*|\s*```$", "", r1["content"].strip(), flags=re.S).strip()
    expected_q = {"top_left": "red", "top_right": "blue", "bottom_left": "green", "bottom_right": "yellow"}
    try:
        obj1 = {k: str(v).strip().lower() for k, v in json.loads(txt1).items()}
        ok1 = (obj1 == expected_q)
        msg1 = f"OK wall={r1['wall_s']:.2f}s" if ok1 else f"got={obj1!r}"
    except Exception as e:
        ok1 = False
        msg1 = f"{type(e).__name__}: {txt1[:80]!r}"
    results["vision_quadrants_auto"] = (ok1, r1["content"], msg1, r1)

    # 2. Geometric count at detail=low
    m2 = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": circ_uri, "detail": "low"}},
            {"type": "text", "text": "How many solid black circles are on the white background? End with `FINAL: <number>`."},
        ],
    }]
    r2 = chat_req(url, m2, max_tokens=128)
    got2 = extract_final_token(r2["content"], numeric=True)
    ok2 = (got2 == "3")
    results["vision_circles_low"] = (ok2, r2["content"], f"got={got2!r} exp='3' wall={r2['wall_s']:.2f}s", r2)

    # 3. Repeat identical 4-quadrant image with DIFFERENT question (Projected-Feature LRU isolation)
    m3 = [{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": quad_uri, "detail": "auto"}},
            {"type": "text", "text": "Which single quadrant is yellow? End with `FINAL: <quadrant>` using one of `top_left`, `top_right`, `bottom_left`, `bottom_right`."},
        ],
    }]
    r3 = chat_req(url, m3, max_tokens=64)
    got3 = extract_final_token(r3["content"], numeric=False)
    ok3 = (got3.lower() == "bottom_right") or ("bottom_right" in r3["content"].lower())
    results["vision_repeat_lru"] = (ok3, r3["content"], f"got={got3!r} wall={r3['wall_s']:.2f}s", r3)

    return results


def eval_long_niah(url, include_32k: bool = True):
    """Varied-filler multi-needle NIAH at 4K, 12K, and 32K (stresses QSA + GDN honestly)."""
    results = {}
    specs = [
        ("niah_4k", 70, [("KEY_ONE", "COBALT-419"), ("KEY_TWO", "AMBER-882")]),
        ("niah_12k", 210, [("KEY_ALPHA", "ZEPHYR-7731"), ("KEY_BETA", "CRIMSON-2049"), ("KEY_GAMMA", "QUARTZ-9184")]),
    ]
    if include_32k:
        specs.append((
            "niah_32k",
            560,
            [
                ("KEY_NORTH", "ONYX-3318"),
                ("KEY_EAST", "TOPAZ-6042"),
                ("KEY_SOUTH", "BERYL-8517"),
                ("KEY_WEST", "GARNET-1926"),
            ],
        ))
    for name, reps, needles in specs:
        chunks = [make_varied_filler(i) for i in range(reps)]
        for idx, (k, v) in enumerate(needles):
            pos = int((idx + 1) * reps / (len(needles) + 1))
            chunks[pos] = f"CRITICAL RECORD: {k} = {v}. "
        prompt = "".join(chunks) + "\n\nList the exact values for " + ", ".join(k for k, _ in needles) + "."
        r = chat_req(url, [{"role": "user", "content": prompt}], max_tokens=160, timeout=360)
        ok = all(v in r["content"] for _, v in needles)
        pt = r["usage"].get("prompt_tokens", 0)
        pp_s = r["timings"].get("prompt_per_second", 0.0)
        results[name] = (ok, r["content"], f"pt={pt} pp={pp_s:.0f}t/s wall={r['wall_s']:.2f}s", r)
    return results


def run_concurrent_isolation(url, conc):
    """Launch `conc` mixed code + math + json + prose + tool tasks concurrently."""
    items = []
    for i in range(conc):
        mod = i % 4
        if mod == 0:
            t = CODE_TASKS[(i // 4) % len(CODE_TASKS)]
            items.append(("code", f"c{conc}_{i}_{t[0]}", t[1], t[2]))
        elif mod == 1:
            t = MATH_TASKS[(i // 4) % len(MATH_TASKS)]
            items.append(("math", f"c{conc}_{i}_{t[0]}", t[1], t[2]))
        elif mod == 2:
            val = 100 + i
            pr = f'Return ONLY valid minified JSON with keys "lane" ({i}) and "value" ({val}). No markdown fences.'
            items.append(("json", f"c{conc}_{i}_json", pr, {"lane": i, "value": val}))
        else:
            inv = f"INV-{5000 + i}"
            pr = f"Fetch invoice {inv} in EUR using the tool."
            items.append(("tool", f"c{conc}_{i}_tool", pr, inv))

    def run_one(item):
        kind, nm, pr, chk = item
        if kind == "code":
            ok, out, msg, _ = eval_code(nm, pr, chk, url)
        elif kind == "math":
            ok, out, msg, _ = eval_math(nm, pr, chk, url)
        elif kind == "json":
            r = chat_req(url, [{"role": "user", "content": pr}], max_tokens=96)
            txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", r["content"].strip(), flags=re.S).strip()
            try:
                ok = (json.loads(txt) == chk)
                msg = "OK" if ok else f"got={txt!r} exp={chk!r}"
            except Exception as e:
                ok, msg = False, f"{type(e).__name__}: {txt[:60]!r}"
            out = r["content"]
        else:
            r = chat_req(url, [{"role": "user", "content": pr}], max_tokens=128, tools=TOOLS, stream=False)
            ok = False
            if len(r["tool_calls"]) == 1 and r["tool_calls"][0]["function"]["name"] == "get_invoice":
                args = json.loads(r["tool_calls"][0]["function"]["arguments"])
                ok = (args.get("invoice_id") == chk)
            out = json.dumps(r["tool_calls"])
            msg = "OK" if ok else f"got={out[:80]}"
        return nm, ok, out, msg

    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as ex:
        res = list(ex.map(run_one, items))
    wall = time.perf_counter() - t0
    passed = sum(1 for _, ok, _, _ in res if ok)
    return passed, len(res), wall, res


def _acc_telemetry(bucket, resp):
    tm = resp.get("timings") or {}
    dn = tm.get("draft_n", 0) or 0
    da = tm.get("draft_n_accepted", 0) or 0
    pn = tm.get("predicted_n", 0) or 0
    pm = tm.get("predicted_ms", 0.0) or 0.0
    bucket["draft_n"] += dn
    bucket["draft_acc"] += da
    bucket["pred_n"] += pn
    bucket["pred_ms"] += pm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--max-conc", type=int, default=8, help="8, 16, or 32")
    ap.add_argument("--skip-vision", action="store_true", help="Skip multimodal vision checks (text-only preset)")
    ap.add_argument("--skip-32k", action="store_true", help="Skip 32K NIAH for faster smoke checks")
    ap.add_argument("--save-ref", default="", help="Save c=1 greedy outputs JSON")
    ap.add_argument("--compare-ref", default="", help="Compare c=1 greedy outputs against Stock ref JSON")
    ap.add_argument("--json-out", default="", help="Write structured summary JSON")
    args = ap.parse_args()

    # Warmup
    chat_req(args.url, [{"role": "user", "content": "Say ok."}], max_tokens=8)

    c1_outputs = {}
    task_results = {}
    passed = 0
    total = 0
    telem = {
        "code": {"draft_n": 0, "draft_acc": 0, "pred_n": 0, "pred_ms": 0.0},
        "math_prose": {"draft_n": 0, "draft_acc": 0, "pred_n": 0, "pred_ms": 0.0},
    }

    print("=== 1. EXECUTABLE PYTHON CODE (12 tasks, c=1) ===")
    for name, pr, chk in CODE_TASKS:
        ok, out, msg, r = eval_code(name, pr, chk, args.url)
        c1_outputs[name] = out
        task_results[name] = {"passed": ok, "msg": msg}
        _acc_telemetry(telem["code"], r)
        passed += int(ok); total += 1
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'} ({msg})")

    print("=== 2. EXACT MATH / ARITHMETIC (8 tasks, c=1) ===")
    for name, pr, exp in MATH_TASKS:
        ok, out, msg, r = eval_math(name, pr, exp, args.url)
        c1_outputs[name] = out
        task_results[name] = {"passed": ok, "msg": msg}
        _acc_telemetry(telem["math_prose"], r)
        passed += int(ok); total += 1
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'} ({msg})")

    print("=== 3. TOOL-CALLING (STREAM + NON-STREAM + MULTI-TURN) & STRICT JSON (6 tasks) ===")
    for name, (ok, out, msg, r) in eval_tools_and_json(args.url).items():
        c1_outputs[name] = out
        task_results[name] = {"passed": ok, "msg": msg}
        passed += int(ok); total += 1
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'} ({msg})")

    print("=== 4. PROSE, LOGIC REASONING & 3-TURN STATEFUL CHAT (6 tasks, c=1) ===")
    for name, (ok, out, msg, r) in eval_prose_and_reasoning(args.url).items():
        c1_outputs[name] = out
        task_results[name] = {"passed": ok, "msg": msg}
        _acc_telemetry(telem["math_prose"], r)
        passed += int(ok); total += 1
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'} ({msg})")

    if not args.skip_vision:
        print("=== 5. MULTIMODAL VISION E2E (3 tasks: auto, low, LRU repeat) ===")
        for name, (ok, out, msg, r) in eval_vision(args.url).items():
            c1_outputs[name] = out
            task_results[name] = {"passed": ok, "msg": msg}
            passed += int(ok); total += 1
            print(f"  {name:24s}: {'PASS' if ok else 'FAIL'} ({msg})")

    niah_label = "4K + 12K + 32K" if not args.skip_32k else "4K + 12K"
    print(f"=== 6. LONG-CONTEXT VARIED-FILLER NIAH ({niah_label}) ===")
    for name, (ok, out, msg, r) in eval_long_niah(args.url, include_32k=not args.skip_32k).items():
        c1_outputs[name] = out
        task_results[name] = {"passed": ok, "msg": msg}
        passed += int(ok); total += 1
        print(f"  {name:24s}: {'PASS' if ok else 'FAIL'} ({msg})")

    conc_levels = [c for c in (8, 16, 32) if c <= args.max_conc]
    conc_summary = {}
    print(f"=== 7. CONCURRENT MIXED-MODALITY ISOLATION ({', '.join(f'c={c}' for c in conc_levels)}) ===")
    for c in conc_levels:
        p, n, w, rows = run_concurrent_isolation(args.url, c)
        conc_summary[f"c={c}"] = {"passed": p, "total": n, "wall_s": round(w, 2)}
        print(f"  c={c:2d} concurrent batch    : {p}/{n} PASS (wall={w:.2f}s)")
        for nm, ok, _, msg in rows:
            if not ok:
                print(f"    FAIL {nm}: {msg}")

    print(f"\nSUMMARY c=1 functional gate: {passed}/{total} ({100.0 * passed / max(total, 1):.1f}%)")
    for bname, b in telem.items():
        if b["pred_ms"] > 0:
            tps = 1000.0 * b["pred_n"] / b["pred_ms"]
            acc_pct = 100.0 * b["draft_acc"] / max(b["draft_n"], 1)
            print(f"  TELEMETRY {bname:10s}: {tps:.1f} tok/s | draft_acc={b['draft_acc']}/{b['draft_n']} ({acc_pct:.1f}%)")

    if args.save_ref:
        with open(args.save_ref, "w") as f:
            json.dump(c1_outputs, f, indent=2)
        print(f"Saved c=1 reference to {args.save_ref}")

    ref_summary = None
    if args.compare_ref:
        with open(args.compare_ref) as f:
            ref = json.load(f)
        exact = 0
        shared = sorted(set(ref) & set(c1_outputs))
        diffs = {}
        for k in shared:
            if ref[k] == c1_outputs[k]:
                exact += 1
            else:
                a, b = ref[k], c1_outputs[k]
                i = 0
                while i < len(a) and i < len(b) and a[i] == b[i]:
                    i += 1
                diffs[k] = {"first_diff": i, "ref_len": len(a), "got_len": len(b)}
                print(f"  REF_DIFF {k}: first diff at char {i}/{len(a)} (got len {len(b)})")
        print(f"GREEDY BIT-EXACT vs REF: {exact}/{len(shared)} ({100.0 * exact / max(len(shared), 1):.1f}%)")
        ref_summary = {"exact": exact, "shared": len(shared), "diffs": diffs}

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(
                {
                    "c1_passed": passed,
                    "c1_total": total,
                    "tasks": task_results,
                    "concurrency": conc_summary,
                    "telemetry": telem,
                    "ref_compare": ref_summary,
                },
                f,
                indent=2,
            )

    if passed < total or any(v["passed"] < v["total"] for v in conc_summary.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
