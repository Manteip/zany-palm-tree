#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import json
import time
import textwrap
from typing import List, Dict, Optional, Tuple

import requests
from requests import HTTPError

# Optional retry robustness (installed via requirements.txt)
from tenacity import retry, wait_exponential, stop_after_attempt, retry_if_exception_type

# Azure OpenAI SDK
from openai import AzureOpenAI

# --------------------------- Configuration ---------------------------

GITHUB_API = "https://api.github.com"

REPO       = os.getenv("REPO")                   # e.g. "owner/repo"
PR_NUMBER  = os.getenv("PR_NUMBER")              # e.g. "17"
TOKEN      = os.getenv("GITHUB_TOKEN")

# Behavior
RUN_MODE   = os.getenv("RUN_MODE", "both").lower()   # "summary" | "inline" | "both"
PROMPT_PATH= os.getenv("PROMPT_PATH", "prompts/azure_cost_review.md")

# Bot Identity
BOT_NAME   = os.getenv("BOT_NAME", "AzureCostBot")
BOT_TAG    = os.getenv("BOT_TAG", "pr-cost-review-bot")

# Azure OpenAI
AZURE_OPENAI_API_KEY          = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_ENDPOINT         = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_VERSION      = os.getenv("AZURE_OPENAI_API_VERSION", "2025-01-01-preview")
AZURE_OPENAI_CHAT_DEPLOYMENT  = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME", "gpt-4o-mini")

# HTTP headers
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/vnd.github+json",
}

# Diff safety
MAX_PATCH_CHARS = 30000  # truncate oversized patches

# --------------------------- Utilities ---------------------------

def dbg(msg: str):
    print(f"[{BOT_NAME}] {msg}", flush=True)

class ApiError(Exception):
    pass

@retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((HTTPError, ApiError)))
def gh_get(path: str, params: Optional[dict] = None) -> dict:
    r = requests.get(f"{GITHUB_API}{path}", headers=HEADERS, params=params, timeout=30)
    if r.status_code >= 400:
        raise ApiError(f"GET {path} -> {r.status_code}: {r.text[:300]}")
    return r.json()

@retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((HTTPError, ApiError)))
def gh_post(path: str, payload: dict) -> dict:
    r = requests.post(f"{GITHUB_API}{path}", headers=HEADERS, json=payload, timeout=30)
    if r.status_code >= 400:
        raise ApiError(f"POST {path} -> {r.status_code}: {r.text[:300]}")
    return r.json()

@retry(wait=wait_exponential(min=1, max=8), stop=stop_after_attempt(5),
       retry=retry_if_exception_type((HTTPError, ApiError)))
def gh_patch(full_url: str, payload: dict) -> dict:
    r = requests.patch(full_url, headers=HEADERS, json=payload, timeout=30)
    if r.status_code >= 400:
        raise ApiError(f"PATCH {full_url} -> {r.status_code}: {r.text[:300]}")
    return r.json()

# --------------------------- PR & Files ---------------------------

def get_pr_metadata() -> dict:
    return gh_get(f"/repos/{REPO}/pulls/{PR_NUMBER}")

def list_changed_files() -> List[Dict]:
    """Return GitHub's changed files for the PR (pagination handled)."""
    files: List[Dict] = []
    page = 1
    while True:
        batch = gh_get(
            f"/repos/{REPO}/pulls/{PR_NUMBER}/files",
            params={"per_page": 100, "page": page},
        )
        files.extend(batch)
        if len(batch) < 100:
            break
        page += 1
    return files

def _enforce_single_cs(files: List[Dict]) -> None:
    """
    Enforce: exactly ONE changed .cs file in the PR, and NO other non-CS changes
    (infra files like .github/, prompts/, requirements.txt are ignored).
    Raises RuntimeError on violation.
    """
    ignore_prefixes = (".github/", "prompts/")
    ignore_exact    = ("requirements.txt",)

    def ignored(path: str) -> bool:
        return path.startswith(ignore_prefixes[0]) or path.startswith(ignore_prefixes[1]) or path in ignore_exact

    considered = [f for f in files if not ignored(f.get("filename",""))]
    cs_files   = [f for f in considered if f.get("filename","").lower().endswith(".cs")]
    non_cs     = [f for f in considered if not f.get("filename","").lower().endswith(".cs")]

    if len(cs_files) != 1 or len(non_cs) != 0:
        raise RuntimeError(
            f"Single-file policy violated: expected exactly 1 .cs file and 0 non-.cs changes; "
            f"got {len(cs_files)} .cs and {len(non_cs)} other (considered: {', '.join([f.get('filename','') for f in considered])})."
        )

def get_single_changed_cs_file() -> Dict:
    """
    Returns the single changed C# file object. Raises if policy not satisfied.
    """
    files = list_changed_files()
    if not files:
        raise RuntimeError("No changed files detected in this PR.")

    _enforce_single_cs(files)

    # Return the only .cs file
    for f in files:
        if f.get("filename","").lower().endswith(".cs"):
            return f

    # Should never reach here due to enforcement, but safe-guard:
    raise RuntimeError("Single-file enforcement passed but no .cs file found — unexpected state.")

# --------------------------- Prompting ---------------------------

def load_prompt() -> str:
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        return f.read()

def build_model_input(single_file: Dict) -> str:
    """
    Build the LLM input with the prompt + specific file diff.
    We only analyze the single allowed .cs file per policy.
    """
    base = load_prompt().strip()
    filename = single_file.get("filename", "UNKNOWN.cs")
    patch = single_file.get("patch") or ""
    if patch and len(patch) > MAX_PATCH_CHARS:
        patch = patch[:MAX_PATCH_CHARS] + "\n... [patch truncated]"

    parts = [
        base,
        "\n\n=== CODE DIFF (unified patch) ===\n",
        f"# File: {filename}\n",
        patch if patch else "(no patch provided by GitHub for this file — possibly a rename or binary change)"
    ]
    return "\n".join(parts)

def initialize_llm() -> AzureOpenAI:
    if not (AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT):
        raise RuntimeError("Azure OpenAI env vars missing (AZURE_OPENAI_API_KEY / AZURE_OPENAI_ENDPOINT).")
    return AzureOpenAI(
        api_key=AZURE_OPENAI_API_KEY,
        azure_endpoint=AZURE_OPENAI_ENDPOINT,
        api_version=AZURE_OPENAI_API_VERSION,
    )

def call_model(prompt: str) -> str:
    """
    Ask the model to produce:
      - A concise PR summary section, and
      - A per-file section (for the single .cs file).
    """
    client = initialize_llm()

    summary_contract = textwrap.dedent(f"""
      Produce a single concise markdown **PR summary** titled:
      "{BOT_NAME}: AI Code Review — PR Summary"
      Use exactly one file section with header:
      "### File: <relative path of the .cs file>"
      Under it, include four bullets:
      - Problem
      - Cost impact
      - Recommended fix
      - Reference
      Be precise, specific, and Azure cost/efficiency focused.
    """).strip()

    inline_contract = textwrap.dedent("""
      After the summary, repeat **the same file section** (same header) as a clean, self-contained body
      suitable for a per-file review comment. Keep it under ~200 lines; no unrelated prose.
    """).strip()

    mode_hint = {
        "summary": "Only produce the PR summary.",
        "inline":  "Only produce the per-file section body.",
        "both":    "Produce the PR summary, THEN the per-file section body."
    }.get(RUN_MODE, "Produce the PR summary, THEN the per-file section body.")

    content = f"{mode_hint}\n\n{summary_contract}\n\n{inline_contract}\n\n---\n{prompt}"

    resp = client.chat.completions.create(
        model=AZURE_OPENAI_CHAT_DEPLOYMENT,
        messages=[
            {"role": "system", "content": "You are a senior AI code reviewer focused on Azure cost and efficiency. Be precise, actionable, and concise."},
            {"role": "user", "content": content},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

# --------------------------- Comment Upsert ---------------------------

def summary_marker(pr_number: str) -> str:
    return f"<!-- {BOT_TAG}:summary pr={pr_number} -->"

def file_marker(path: str) -> str:
    return f"<!-- {BOT_TAG}:file path={path} -->"

def find_existing_summary_id() -> Optional[int]:
    page = 1
    marker = summary_marker(PR_NUMBER)
    while True:
        comments = gh_get(
            f"/repos/{REPO}/issues/{PR_NUMBER}/comments",
            params={"per_page": 100, "page": page},
        )
        if not comments: break
        for c in comments:
            if marker in (c.get("body") or ""):
                return c["id"]
        if len(comments) < 100: break
        page += 1
    return None

def upsert_summary_comment(body_md: str):
    """Create or update the single sticky PR summary comment."""
    body_with_marker = (
        f"{summary_marker(PR_NUMBER)}\n"
        f"{body_md}\n\n"
        f"_Last analyzed: {time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())}_"
    )
    existing_id = find_existing_summary_id()
    if existing_id:
        gh_patch(f"{GITHUB_API}/repos/{REPO}/issues/comments/{existing_id}", {"body": body_with_marker})
        dbg("Updated summary comment.")
    else:
        gh_post(f"/repos/{REPO}/issues/{PR_NUMBER}/comments", {"body": body_with_marker})
        dbg("Created summary comment.")

def load_review_comments() -> List[dict]:
    comments, page = [], 1
    while True:
        data = gh_get(f"/repos/{REPO}/pulls/{PR_NUMBER}/comments",
                      params={"per_page": 100, "page": page})
        if not data: break
        comments.extend(data)
        if len(data) < 100: break
        page += 1
    return comments

def find_file_comment(path: str) -> Optional[dict]:
    marker = file_marker(path)
    for c in load_review_comments():
        body = c.get("body") or ""
        user = (c.get("user") or {}).get("type")
        if user == "Bot" and marker in body:
            return c
    return None

def get_head_sha() -> str:
    pr = gh_get(f"/repos/{REPO}/pulls/{PR_NUMBER}")
    return pr["head"]["sha"]

def create_or_update_file_comment(path: str, body_md: str):
    """
    Upsert per-file resolvable review comment.
    Try to anchor at line 1 of RIGHT side; if anchoring fails (no diff hunk),
    append to summary as a collapsible note (fallback).
    """
    body_with_marker = f"{file_marker(path)}\n**{BOT_NAME}: Review — {path}**\n\n{body_md}"

    existing = find_file_comment(path)
    if existing:
        gh_patch(f"{GITHUB_API}/repos/{REPO}/pulls/comments/{existing['id']}",
                 {"body": body_with_marker})
        dbg(f"Updated per-file comment for {path}.")
        return

    # Create new
    try:
        commit_id = get_head_sha()
        gh_post(
            f"/repos/{REPO}/pulls/{PR_NUMBER}/comments",
            {
                "body": body_with_marker,
                "commit_id": commit_id,
                "path": path,
                "side": "RIGHT",
                "line": 1
            }
        )
        dbg(f"Created per-file comment for {path}.")
    except Exception as e:
        dbg(f"Anchor failed for {path}: {e}. Falling back to summary.")
        # Fallback: append note to summary
        existing_id = find_existing_summary_id()
        note = f"\n<details><summary>Note for `{path}`</summary>\n\n{body_with_marker}\n\n</details>\n"
        if existing_id:
            cur = gh_get(f"/repos/{REPO}/issues/comments/{existing_id}")["body"]
            gh_patch(f"{GITHUB_API}/repos/{REPO}/issues/comments/{existing_id}",
                     {"body": cur + note})
        else:
            upsert_summary_comment(note)

# --------------------------- Output Parsing ---------------------------

FILE_HEADER_RE = re.compile(r"^###\s*File:\s*(.+?)\s*$", re.MULTILINE)

def split_per_file_body(model_output: str) -> Tuple[str, str, str]:
    """
    For single-file policy we expect exactly one '### File: <path>' section.
    Returns (summary_md, file_path, per_file_md).
    If not found, we still return the whole output as summary and empty per-file body.
    """
    matches = list(FILE_HEADER_RE.finditer(model_output))
    if not matches:
        return model_output, "", ""

    # Use the first match for both summary and per-file body boundaries
    m = matches[0]
    file_path = m.group(1).strip()
    start = m.end()
    end = matches[1].start() if len(matches) > 1 else len(model_output)
    per_file_md = model_output[start:end].strip()

    return model_output, file_path, per_file_md

# --------------------------- Main ---------------------------

def main():
    if not REPO or not PR_NUMBER:
        raise RuntimeError("REPO / PR_NUMBER env not set.")

    # Enforce single-file C# policy (belt-and-suspenders)
    single_file = get_single_changed_cs_file()
    target_path = single_file.get("filename","UNKNOWN.cs")
    dbg(f"Policy OK. Reviewing single file: {target_path}")

    prompt = build_model_input(single_file)
    try:
        out = call_model(prompt)
    except Exception as e:
        # Post minimal info so maintainers see failure context in PR
        upsert_summary_comment(
            f"**{BOT_NAME}** failed to analyze due to model error:\n\n```\n{e}\n```"
        )
        # Do not block merges for transient failures
        return

    summary_md, parsed_path, per_file_md = split_per_file_body(out)

    # Prefer parsed path if provided and plausible
    if parsed_path and parsed_path != target_path:
        dbg(f"Model reported file path '{parsed_path}', but target is '{target_path}'. Using target.")

    # Upsert PR summary
    if RUN_MODE in ("summary", "both"):
        upsert_summary_comment(summary_md)

    # Upsert per-file comment (on the single file)
    if RUN_MODE in ("inline", "both"):
        try:
            create_or_update_file_comment(target_path, per_file_md or "_(No additional details.)_")
        except Exception as e:
            dbg(f"Per-file comment failure for {target_path}: {e}")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        dbg(f"Fatal: {e}")
        # Do not block merges if something explodes
        os._exit(0)
