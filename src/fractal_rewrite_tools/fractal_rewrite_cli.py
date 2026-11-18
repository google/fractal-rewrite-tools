#!/usr/bin/env python3
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Standalone SQLite State Harness CLI for Fractal Rewrite Campaigns in Teamwork.

Provides deterministic state management for topologically-sorted software
rewrites and cross-language migrations:
  - SQLite schema initialization (stages, nodes, edges, isomorphism_map,
    reviews, test_oracles, triage_queue, invariants, benchmarks, metadata).
  - Tarjan's Strongly Connected Components (SCC) cycle detection and bottom-up
    topological DAG tier assignment (`compute-topology`).
  - Teamwork-native polymorphic wave dispatcher (`next`) emitting subagent
    payloads with stage-calibrated archetypes (`explorer@fractal_rewrite`,
    `armed_worker@fractal_rewrite`, `reviewer_critic@fractal_rewrite`,
    `implementer@fractal_rewrite`).
  - Two-pass progressive review state machine (`record-review` enforcing
    `review_streak == 2` and resetting streak to 0 on `FIXED_ISSUES`).
  - Differential test triage queue (`triage-tests`, `resolve-bug`) and
    stage gate evaluation (`advance-stage`, `converge`).
"""

import argparse
import json
import os
import sqlite3
import sys
from typing import Any

DEFAULT_VERIFICATION_CMD = "echo 'Configure verification_cmd for target tier'"
DEFAULT_DOMAIN_PROMPT = (
    "- Preserve 100% behavioral and semantic equivalence with the source"
    " implementation.\n- Do not leave stubs, `todo!()`, `unimplemented!()`, or"
    " omitted edge cases."
)

DEFAULT_TYPENAMES = {
    "explorer": "explorer@fractal_rewrite",
    "oracle_architect": "armed_worker@fractal_rewrite",
    "builder": "armed_worker@fractal_rewrite",
    "reviewer": "reviewer_critic@fractal_rewrite",
    "debugger": "implementer@fractal_rewrite",
}


def resolve_db_path(explicit_path: str | None = None) -> str:
  """Resolves the SQLite database path from flag, env var, or default."""
  if explicit_path:
    db_file = explicit_path
  elif os.environ.get("FRACTAL_DB_PATH"):
    db_file = os.environ["FRACTAL_DB_PATH"]
  elif os.environ.get("ANTIGRAVITY_EXECUTABLE_DATA_DIR"):
    db_file = os.path.join(
        os.environ["ANTIGRAVITY_EXECUTABLE_DATA_DIR"],
        "fractal_rewrite",
        "state.db",
    )
  else:
    db_file = os.path.join(os.getcwd(), ".fractal_rewrite", "state.db")

  parent_dir = os.path.dirname(os.path.abspath(db_file))
  if parent_dir and not os.path.exists(parent_dir):
    os.makedirs(parent_dir, exist_ok=True)
  return os.path.abspath(db_file)


def get_db(db_path: str | None = None) -> sqlite3.Connection:
  """Returns a SQLite connection to state.db with row factory enabled."""
  resolved = resolve_db_path(db_path)
  conn = sqlite3.connect(resolved)
  conn.row_factory = sqlite3.Row
  return conn


def get_metadata(cur: sqlite3.Cursor, key: str, default: str = "") -> str:
  """Fetches a metadata value from state.db."""
  cur.execute("SELECT value FROM metadata WHERE key = ?", (key,))
  row = cur.fetchone()
  return str(row["value"]) if row else default


def set_metadata(cur: sqlite3.Cursor, key: str, value: str) -> None:
  """Inserts or replaces a metadata key/value pair in state.db."""
  cur.execute(
      "INSERT OR REPLACE INTO metadata (key, value) VALUES (?, ?)",
      (key, value),
  )


def init_db(
    prompt: str,
    source_target: str,
    target_lang: str,
    verification_cmd: str = DEFAULT_VERIFICATION_CMD,
    domain_prompt: str = DEFAULT_DOMAIN_PROMPT,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Initializes state.db schema, stages, exit gates, and metadata."""
  resolved = resolve_db_path(db_path)
  conn = get_db(resolved)
  cur = conn.cursor()

  cur.executescript("""
    CREATE TABLE IF NOT EXISTS metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS stages (
        stage_id INTEGER PRIMARY KEY,
        stage_name TEXT NOT NULL,
        status TEXT DEFAULT 'PENDING',
        exit_gate_query TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS nodes (
        node_id INTEGER PRIMARY KEY AUTOINCREMENT,
        stage INTEGER NOT NULL,
        tier INTEGER DEFAULT 0,
        source_symbol TEXT UNIQUE NOT NULL,
        source_file TEXT NOT NULL,
        source_line_start INTEGER NOT NULL,
        source_line_end INTEGER NOT NULL,
        target_file TEXT NOT NULL,
        status TEXT DEFAULT 'PENDING',
        review_streak INTEGER DEFAULT 0,
        retry_count INTEGER DEFAULT 0,
        verification_cmd TEXT NOT NULL,
        last_error TEXT,
        FOREIGN KEY(stage) REFERENCES stages(stage_id)
    );

    CREATE TABLE IF NOT EXISTS edges (
        parent_id INTEGER NOT NULL,
        child_id INTEGER NOT NULL,
        PRIMARY KEY(parent_id, child_id),
        FOREIGN KEY(parent_id) REFERENCES nodes(node_id),
        FOREIGN KEY(child_id) REFERENCES nodes(node_id)
    );

    CREATE TABLE IF NOT EXISTS isomorphism_map (
        symbol_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source_symbol TEXT UNIQUE NOT NULL,
        source_file TEXT NOT NULL,
        source_line_start INTEGER NOT NULL,
        source_line_end INTEGER NOT NULL,
        target_symbol TEXT,
        target_file TEXT,
        isomorphism_status TEXT DEFAULT 'unmapped',
        verification_notes TEXT
    );

    CREATE TABLE IF NOT EXISTS reviews (
        review_id INTEGER PRIMARY KEY AUTOINCREMENT,
        node_id INTEGER NOT NULL,
        pass_number INTEGER NOT NULL,
        review_status TEXT NOT NULL,
        notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(node_id) REFERENCES nodes(node_id)
    );

    CREATE TABLE IF NOT EXISTS test_oracles (
        oracle_id INTEGER PRIMARY KEY AUTOINCREMENT,
        oracle_name TEXT UNIQUE NOT NULL,
        oracle_type TEXT NOT NULL,
        test_command TEXT NOT NULL,
        target_tier INTEGER NOT NULL,
        status TEXT DEFAULT 'ACTIVE'
    );

    CREATE TABLE IF NOT EXISTS triage_queue (
        bug_id INTEGER PRIMARY KEY AUTOINCREMENT,
        test_name TEXT NOT NULL,
        error_signature TEXT NOT NULL,
        failing_tier INTEGER NOT NULL,
        status TEXT DEFAULT 'PENDING',
        retry_count INTEGER DEFAULT 0,
        assigned_node_id INTEGER,
        resolution_notes TEXT
    );

    CREATE TABLE IF NOT EXISTS invariants (
        invariant_id INTEGER PRIMARY KEY AUTOINCREMENT,
        module_path TEXT NOT NULL,
        rule_summary TEXT NOT NULL,
        source_reference TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS benchmarks (
        benchmark_id INTEGER PRIMARY KEY AUTOINCREMENT,
        benchmark_name TEXT NOT NULL,
        hotspot_symbol TEXT NOT NULL,
        baseline_metric REAL NOT NULL,
        current_metric REAL NOT NULL,
        unit TEXT NOT NULL,
        notes TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    );
  """)

  set_metadata(cur, "prompt", prompt)
  set_metadata(cur, "source_target", source_target)
  set_metadata(cur, "target_lang", target_lang)
  set_metadata(cur, "verification_cmd", verification_cmd)
  set_metadata(cur, "domain_prompt", domain_prompt)
  set_metadata(cur, "stage4_test_suite_passed", "0")

  stages_data = [
      (
          1,
          "Static Analysis & Isomorphic Blueprinting",
          "IN_PROGRESS",
          (
              "SELECT CASE WHEN COUNT(*) > 0 AND SUM(CASE WHEN"
              " isomorphism_status = 'unmapped' THEN 1 ELSE 0 END) = 0 THEN 1"
              " ELSE 0 END FROM isomorphism_map;"
          ),
      ),
      (
          2,
          "Differential Test Harness & Oracle Design",
          "PENDING",
          "SELECT CASE WHEN COUNT(*) > 0 THEN 1 ELSE 0 END FROM test_oracles;",
      ),
      (
          3,
          "Topologically-Sorted Implementation & Progressive Review",
          "PENDING",
          (
              "SELECT CASE WHEN COUNT(*) > 0 AND SUM(CASE WHEN status !="
              " 'COMPLETED' OR review_streak < 2 THEN 1 ELSE 0 END) = 0 THEN 1"
              " ELSE 0 END FROM nodes WHERE stage = 3;"
          ),
      ),
      (
          4,
          "Test Suite Hill-Climbing & Parity Convergence",
          "PENDING",
          (
              "SELECT CASE WHEN ((SELECT COUNT(*) FROM triage_queue) > 0 AND"
              " SUM(CASE WHEN status != 'RESOLVED' THEN 1 ELSE 0 END) = 0) OR"
              " (SELECT value FROM metadata WHERE key ="
              " 'stage4_test_suite_passed') = '1' THEN 1 ELSE 0 END FROM"
              " triage_queue;"
          ),
      ),
  ]
  for stage_id, name, status, gate in stages_data:
    cur.execute(
        "INSERT OR IGNORE INTO stages (stage_id, stage_name, status,"
        " exit_gate_query) VALUES (?, ?, ?, ?)",
        (stage_id, name, status, gate),
    )

  conn.commit()
  conn.close()
  return {"status": "initialized", "db_path": resolved}


def configure_db(
    verification_cmd: str | None = None,
    domain_prompt: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Updates domain or verification configuration in state.db metadata."""
  conn = get_db(db_path)
  cur = conn.cursor()
  updated = []
  if verification_cmd is not None:
    set_metadata(cur, "verification_cmd", verification_cmd)
    updated.append("verification_cmd")
  if domain_prompt is not None:
    set_metadata(cur, "domain_prompt", domain_prompt)
    updated.append("domain_prompt")
  conn.commit()
  conn.close()
  return {"status": "configured", "updated_keys": updated}


def upsert_symbol_and_node(
    cur: sqlite3.Cursor,
    symbol: str,
    source_file: str,
    line_start: int,
    line_end: int,
    target_file: str,
    tier: int,
    status: str,
    verification_cmd: str,
    target_symbol: str | None = None,
) -> None:
  """Inserts or updates a symbol in isomorphism_map and nodes."""
  cur.execute(
      """INSERT INTO isomorphism_map
         (source_symbol, source_file, source_line_start, source_line_end,
          target_symbol, target_file, isomorphism_status)
         VALUES (?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(source_symbol) DO UPDATE SET
           source_file=excluded.source_file,
           source_line_start=excluded.source_line_start,
           source_line_end=excluded.source_line_end,
           target_symbol=excluded.target_symbol,
           target_file=excluded.target_file,
           isomorphism_status=excluded.isomorphism_status""",
      (
          symbol,
          source_file,
          line_start,
          line_end,
          target_symbol or symbol,
          target_file,
          status,
      ),
  )
  cur.execute(
      """INSERT INTO nodes
         (stage, tier, source_symbol, source_file, source_line_start,
          source_line_end, target_file, verification_cmd)
         VALUES (3, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(source_symbol) DO UPDATE SET
           tier=excluded.tier,
           source_file=excluded.source_file,
           source_line_start=excluded.source_line_start,
           source_line_end=excluded.source_line_end,
           target_file=excluded.target_file,
           verification_cmd=excluded.verification_cmd""",
      (
          tier,
          symbol,
          source_file,
          line_start,
          line_end,
          target_file,
          verification_cmd,
      ),
  )


def batch_import_symbols(
    file_path: str | None, db_path: str | None = None
) -> dict[str, Any]:
  """Batch imports symbols from a JSON file or stdin pipe into state.db."""
  if file_path:
    with open(file_path, "r", encoding="utf-8") as f:
      data = json.load(f)
  else:
    data = json.load(sys.stdin)
  conn = get_db(db_path)
  cur = conn.cursor()
  default_ver_cmd = get_metadata(
      cur, "verification_cmd", DEFAULT_VERIFICATION_CMD
  )
  imported = 0
  for item in data:
    sym = item.get("symbol") or item["source_symbol"]
    l_start = item.get("line_start") or item.get("source_line_start", 1)
    l_end = item.get("line_end") or item.get("source_line_end", 1)
    upsert_symbol_and_node(
        cur=cur,
        symbol=sym,
        source_file=item["source_file"],
        line_start=int(l_start),
        line_end=int(l_end),
        target_file=item.get("target_file", "TBD"),
        tier=int(item.get("tier", 0)),
        status=item.get("status", "mapped"),
        verification_cmd=item.get("verification_cmd", default_ver_cmd),
        target_symbol=item.get("target_symbol"),
    )
    imported += 1
  conn.commit()
  conn.close()
  return {"status": "ok", "imported_symbols": imported}


def batch_import_edges(
    file_path: str | None, db_path: str | None = None
) -> dict[str, Any]:
  """Batch imports symbol dependency edges from a JSON file or stdin pipe."""
  if file_path:
    with open(file_path, "r", encoding="utf-8") as f:
      data = json.load(f)
  else:
    data = json.load(sys.stdin)
  conn = get_db(db_path)
  cur = conn.cursor()
  imported = 0
  for edge in data:
    p_sym = edge.get("parent_symbol") or edge["depends_on"]
    c_sym = edge.get("child_symbol") or edge["symbol"]
    cur.execute("SELECT node_id FROM nodes WHERE source_symbol = ?", (p_sym,))
    p_row = cur.fetchone()
    cur.execute("SELECT node_id FROM nodes WHERE source_symbol = ?", (c_sym,))
    c_row = cur.fetchone()
    if p_row and c_row:
      cur.execute(
          "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
          (p_row["node_id"], c_row["node_id"]),
      )
      imported += 1
  conn.commit()
  conn.close()
  return {"status": "ok", "imported_edges": imported}


def compute_topology(db_path: str | None = None) -> dict[str, Any]:
  """Runs Tarjan's SCC algorithm to detect cycles and assign bottom-up tiers."""
  conn = get_db(db_path)
  cur = conn.cursor()
  cur.execute("SELECT node_id FROM nodes WHERE stage = 3")
  nodes = [int(r["node_id"]) for r in cur.fetchall()]
  cur.execute("SELECT parent_id, child_id FROM edges")
  adj: dict[int, list[int]] = {n: [] for n in nodes}
  parents: dict[int, list[int]] = {n: [] for n in nodes}
  for r in cur.fetchall():
    p, c = int(r["parent_id"]), int(r["child_id"])
    if p in adj and c in adj:
      adj[p].append(c)
      parents[c].append(p)

  # Tarjan's SCC algorithm
  index = 0
  indices: dict[int, int] = {}
  lowlink: dict[int, int] = {}
  stack: list[int] = []
  on_stack: set[int] = set()
  sccs: list[list[int]] = []

  def strongconnect(u: int) -> None:
    nonlocal index
    indices[u] = index
    lowlink[u] = index
    index += 1
    stack.append(u)
    on_stack.add(u)
    for v in adj[u]:
      if v not in indices:
        strongconnect(v)
        lowlink[u] = min(lowlink[u], lowlink[v])
      elif v in on_stack:
        lowlink[u] = min(lowlink[u], indices[v])
    if lowlink[u] == indices[u]:
      scc = []
      while True:
        w = stack.pop()
        on_stack.remove(w)
        scc.append(w)
        if w == u:
          break
      sccs.append(scc)

  for n in nodes:
    if n not in indices:
      strongconnect(n)

  # Map each node to its SCC ID and compute DAG tiers across SCCs
  node_to_scc: dict[int, int] = {}
  for scc_id, scc in enumerate(sccs):
    for n in scc:
      node_to_scc[n] = scc_id

  scc_tiers: dict[int, int] = {}

  def get_scc_tier(scc_id: int) -> int:
    if scc_id in scc_tiers:
      return scc_tiers[scc_id]
    parent_sccs = set()
    for n in sccs[scc_id]:
      for p in parents[n]:
        if node_to_scc[p] != scc_id:
          parent_sccs.add(node_to_scc[p])
    t = (
        0
        if not parent_sccs
        else max(get_scc_tier(ps) for ps in parent_sccs) + 1
    )
    scc_tiers[scc_id] = t
    return t

  tiers: dict[int, int] = {}
  for n in nodes:
    tiers[n] = get_scc_tier(node_to_scc[n])
    cur.execute("UPDATE nodes SET tier = ? WHERE node_id = ?", (tiers[n], n))

  cyclic_scc_groups: list[list[str]] = []
  for scc in sccs:
    if len(scc) > 1:
      placeholders = ",".join("?" for _ in scc)
      cur.execute(
          f"SELECT source_symbol FROM nodes WHERE node_id IN ({placeholders})"
          " ORDER BY source_symbol ASC",
          tuple(scc),
      )
      cyclic_scc_groups.append(
          [str(r["source_symbol"]) for r in cur.fetchall()]
      )

  conn.commit()
  conn.close()
  return {
      "status": "topology_computed",
      "total_nodes": len(nodes),
      "total_sccs": len(sccs),
      "cyclic_sccs": len(cyclic_scc_groups),
      "cyclic_scc_groups": cyclic_scc_groups,
      "max_tier": max(tiers.values()) if tiers else 0,
  }


def dispatch_next(
    limit: int,
    typenames: dict[str, str] | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Polymorphic dispatcher generating Teamwork worker payloads."""
  resolved_db = resolve_db_path(db_path)
  script_path = os.path.abspath(__file__)
  cli_prefix = f"python3 {script_path} --db-path={resolved_db}"

  tn = dict(DEFAULT_TYPENAMES)
  if typenames:
    tn.update(typenames)

  conn = get_db(resolved_db)
  cur = conn.cursor()
  cur.execute(
      "SELECT stage_id, stage_name FROM stages WHERE status = 'IN_PROGRESS'"
      " ORDER BY stage_id ASC LIMIT 1"
  )
  stage_row = cur.fetchone()
  if not stage_row:
    conn.close()
    return {"status": "all_stages_complete"}

  stage_id = int(stage_row["stage_id"])
  stage_name = str(stage_row["stage_name"])
  domain_prompt = get_metadata(cur, "domain_prompt", DEFAULT_DOMAIN_PROMPT)

  cur.execute(
      "SELECT module_path, rule_summary, source_reference FROM invariants"
      " ORDER BY invariant_id ASC"
  )
  invariants_rows = cur.fetchall()
  invariants_block = ""
  if invariants_rows:
    lines = [
        f"   - [{r['module_path']}] ({r['source_reference']}):"
        f" {r['rule_summary']}"
        for r in invariants_rows
    ]
    invariants_block = (
        "\n- **Recorded Domain Invariants (Must Enforce)**:\n"
        + "\n".join(lines)
        + "\n"
    )

  subagents: list[dict[str, str]] = []

  if stage_id == 1:
    cur.execute(
        "SELECT * FROM isomorphism_map WHERE isomorphism_status = 'unmapped'"
        " LIMIT ?",
        (limit,),
    )
    for row in cur.fetchall():
      subagents.append({
          "TypeName": tn["explorer"],
          "Role": "Static Analysis & Isomorphism Mapper",
          "Prompt": (
              "### MANDATE: Map Symbol Isomorphism for"
              f" `{row['source_symbol']}`\n1. Inspect legacy source"
              f" `{row['source_file']}:{row['source_line_start']}-{row['source_line_end']}`.\n2."
              " Identify the target file and target symbol name in the new"
              " architecture.\n3. Register the mapped symbol via CLI:\n  "
              f" `{cli_prefix} register-symbol"
              f" --symbol=\"{row['source_symbol']}\""
              f" --source-file=\"{row['source_file']}\""
              f" --line-start={row['source_line_start']}"
              f" --line-end={row['source_line_end']}"
              ' --target-file="<target_file>"'
              ' --target-symbol="<target_symbol>"'
              ' --status="mapped"`\n'
              '   (Valid `--status` values: `"mapped"`, `"consolidated"`,'
              ' `"verified"`, `"not_applicable"`, `"synthetic"`)\n'
              "4. Register dependency edges discovered in this symbol"
              " (`--parent-symbol` is the callee/dependency that must be"
              " rewritten FIRST and receives the lower tier; `--child-symbol`"
              " is the caller/dependent):\n"
              f'   `{cli_prefix} add-edge --parent-symbol="<callee/dependency>"'
              ' --child-symbol="<caller/dependent>"`\n'
              "5. **Zero Prose Bloat Handshake**: Terminate your response with"
              ' a concise one-line confirmation: `"Symbol mapped in SQLite."`'
          ),
      })
  elif stage_id == 2:
    subagents.append({
        "TypeName": tn["oracle_architect"],
        "Role": "Differential Oracle Architect",
        "Prompt": (
            "### MANDATE: Design & Register Differential Parity Oracles\n"
            "1. Follow the Differential Testing & Leaf Micro-Oracle guidelines"
            ' in your "Fractal Rewrite Methodology" section.\n'
            "2. Build FFI/JNI/cgo/PyO3 leaf shims or golden input/output vector"
            " harnesses comparing source vs target behavior.\n"
            "3. Register each oracle in the state harness:\n"
            f'   `{cli_prefix} register-oracle --name="<oracle_name>"'
            ' --type="ffi_micro_oracle" --cmd="<verification_command>"'
            " --tier=0`\n"
            '   (Valid `--type` choices: `"black_box_cli"`, `"rpc_replay"`,'
            ' `"ffi_micro_oracle"`, `"white_box_probe"`, `"fuzz"`)\n'
            "4. **Zero Prose Bloat Handshake**: Terminate your response with a"
            ' concise one-line confirmation: `"Oracles registered in SQLite."`'
        ),
    })
  elif stage_id == 3:
    # Priority 1: Dispatch Progressive Rewrite Reviewers for PROGRESSIVE_REVIEW
    cur.execute(
        """SELECT * FROM nodes
           WHERE stage = 3 AND status = 'PROGRESSIVE_REVIEW' AND review_streak < 2
           ORDER BY tier ASC, node_id ASC LIMIT ?""",
        (limit,),
    )
    review_nodes = cur.fetchall()
    for n in review_nodes:
      pass_num = int(n["review_streak"]) + 1
      prompt = (
          f"### MANDATE: Progressive Rewrite Review for `{n['source_symbol']}`"
          f" (Pass {pass_num} of 2)\n1. **Side-by-Side Completeness Audit**:"
          " Compare legacy source"
          f" `{n['source_file']}:{n['source_line_start']}-{n['source_line_end']}`"
          f" against rewritten target `{n['target_file']}`.\n2. **Audit"
          " Checklist**:\n   - Eradicate any incomplete implementations,"
          " `todo!()`, `unimplemented!()`, or placeholder stubs.\n   - Verify"
          " all error branches, boundary checks, and state transitions are"
          f" faithfully preserved.\n{domain_prompt}{invariants_block}3."
          " **Verification & Handshake**:\n   - Run verification command:"
          f" `{n['verification_cmd']}`\n   - If you fixed ANY defect or missing"
          f" logic, run:\n     `{cli_prefix} record-review"
          f" --node-id={n['node_id']} --status=FIXED_ISSUES --notes=\"<summary"
          ' of fixes>"`\n   - If the implementation is 100% complete and'
          f" requires zero changes, run:\n     `{cli_prefix} record-review"
          f" --node-id={n['node_id']} --status=CLEAN --notes=\"Verified"
          ' complete"`\n4. **Zero Prose Bloat Handshake**: Terminate your'
          ' response with a concise one-line confirmation: `"Node'
          f" {n['node_id']} updated in SQLite.\"`"
      )
      subagents.append({
          "TypeName": tn["reviewer"],
          "Role": f"Progressive Rewrite Reviewer (Pass {pass_num}/2)",
          "Prompt": prompt,
      })

    # Priority 2: Dispatch Topological Builders for unblocked PENDING nodes
    remaining = limit - len(subagents)
    if remaining > 0:
      cur.execute(
          """SELECT n.* FROM nodes n
             WHERE n.stage = 3 AND n.status = 'PENDING'
               AND NOT EXISTS (
                   SELECT 1 FROM edges e
                   JOIN nodes p ON e.parent_id = p.node_id
                   WHERE e.child_id = n.node_id AND p.status != 'COMPLETED'
               )
             ORDER BY n.tier ASC, n.node_id ASC LIMIT ?""",
          (remaining,),
      )
      for n in cur.fetchall():
        cur.execute(
            "UPDATE nodes SET status = 'IN_PROGRESS' WHERE node_id = ?",
            (n["node_id"],),
        )
        cur.execute(
            """SELECT p.source_symbol, p.target_file, p.tier
               FROM edges e
               JOIN nodes p ON e.parent_id = p.node_id
               WHERE e.child_id = ?
               ORDER BY p.tier ASC, p.source_symbol ASC""",
            (n["node_id"],),
        )
        parent_rows = cur.fetchall()
        parents_block = ""
        if parent_rows:
          parent_lines = [
              f"   - `{p['source_symbol']}` (Tier {p['tier']} in"
              f" `{p['target_file']}`)"
              for p in parent_rows
          ]
          parents_block = (
              "\n- **Resolved Parent Dependencies (Already Compiled & Verified"
              " in Tiers 0..K-1)**:\n"
              + "\n".join(parent_lines)
              + "\n"
          )

        prompt = (
            f"### MANDATE: Translate `{n['source_symbol']}` (Tier"
            f" {n['tier']})\n"
            f"1. **Grounding Source**: Inspect `{n['source_file']}` lines"
            f" {n['source_line_start']}-{n['source_line_end']}.\n"
            f"2. **Target File**: Implement in `{n['target_file']}`.\n"
            f"{domain_prompt}{parents_block}{invariants_block}"
            f"3. **Verification Gate**: Run `{n['verification_cmd']}` until"
            " exit code 0.\n"
            "4. **Completion / Failure Handshake**:\n"
            "   - On compilation success, run:\n"
            f"     `{cli_prefix} pass-node --node-id={n['node_id']}`\n"
            "     to advance the node to Progressive Review.\n"
            "   - If unresolvable after 3 compilation attempts, record failure"
            " via CLI:\n"
            f"     `{cli_prefix} fail-node --node-id={n['node_id']}"
            ' --error="<diagnostic notes>"`\n'
            "5. **Zero Prose Bloat Handshake**: Terminate your response with a"
            f" concise one-line confirmation: `\"Node {n['node_id']} updated in"
            ' SQLite."`'
        )
        subagents.append({
            "TypeName": tn["builder"],
            "Role": f"Topological Builder (Tier {n['tier']})",
            "Prompt": prompt,
        })
  elif stage_id == 4:
    cur.execute(
        "SELECT * FROM triage_queue WHERE status = 'PENDING' ORDER BY"
        " failing_tier ASC, bug_id ASC LIMIT ?",
        (limit,),
    )
    for bug in cur.fetchall():
      cur.execute(
          "UPDATE triage_queue SET status = 'IN_PROGRESS' WHERE bug_id = ?",
          (bug["bug_id"],),
      )
      subagents.append({
          "TypeName": tn["debugger"],
          "Role": "Differential Debugger",
          "Prompt": (
              "### MANDATE: Resolve Differential Failure in"
              f" `{bug['test_name']}`\n"
              f"1. **Error Signature**: `{bug['error_signature']}`\n"
              f"{invariants_block}"
              "2. **Two-Stage Verification & Resolution**:\n"
              "   - Isolate the root cause and apply the minimal fix in the"
              " rewritten target code.\n"
              "   - Stage 1 Gate: Run the isolated failing test filter until it"
              " passes.\n"
              "   - Stage 2 Gate: Run the full module/package test suite to"
              " confirm zero regressions.\n"
              "   - Record resolution and invariant via CLI:\n"
              f"     `{cli_prefix} resolve-bug --bug-id={bug['bug_id']}"
              ' --module-path="<target_file>" --rule-summary="<summary>"'
              ' --source-ref="<file:lines>"`\n'
              "   - If unresolvable after 3 in-session attempts, record"
              " failure via CLI:\n"
              f"     `{cli_prefix} fail-bug --bug-id={bug['bug_id']}"
              ' --error="<diagnostic notes>"`\n'
              "3. **Zero Prose Bloat Handshake**: Terminate your response with"
              f" a concise one-line confirmation: `\"Bug {bug['bug_id']}"
              ' updated in SQLite."`'
          ),
      })
    if not subagents:
      cur.execute("SELECT COUNT(*) FROM triage_queue")
      total_triage = int(cur.fetchone()[0])
      passed_flag = get_metadata(cur, "stage4_test_suite_passed", "0")
      if total_triage == 0 and passed_flag != "1":
        cur.execute(
            "SELECT oracle_name, test_command FROM test_oracles WHERE status ="
            " 'ACTIVE'"
        )
        oracle_rows = cur.fetchall()
        oracle_lines = [
            f"   - `{o['oracle_name']}`: `{o['test_command']}`"
            for o in oracle_rows
        ]
        oracles_text = (
            "\n".join(oracle_lines)
            if oracle_lines
            else "   - (Run target package build and test suite)"
        )
        subagents.append({
            "TypeName": tn["oracle_architect"],
            "Role": "Differential Test Suite Runner & Triage",
            "Prompt": (
                "### MANDATE: Execute Stage 4 Differential Test Suite &"
                " Triage Failures\n"
                "1. Execute all active test oracles and full target test"
                " suites:\n"
                f"{oracles_text}\n"
                "2. If any test fails, pipe each failure log into the triage"
                " queue:\n"
                f"   `<test_cmd> 2>&1 | {cli_prefix} triage-tests"
                ' --test-target="<target_name>"`\n'
                "3. If ALL test oracles and integration tests pass with zero"
                " failures, mark Stage 4 verified:\n"
                f"   `{cli_prefix} triage-tests --all-passed`\n"
                "4. **Zero Prose Bloat Handshake**: Terminate your response"
                ' with a concise one-line confirmation: `"Stage 4 test suite'
                ' triaged in SQLite."`'
            ),
        })

  failed_blockers: list[dict[str, Any]] = []
  if not subagents:
    cur.execute(
        "SELECT node_id, source_symbol, last_error FROM nodes WHERE status ="
        " 'FAILED'"
    )
    for r in cur.fetchall():
      failed_blockers.append({"type": "node", **dict(r)})
    cur.execute(
        "SELECT bug_id, test_name, error_signature, resolution_notes FROM"
        " triage_queue WHERE status = 'FAILED'"
    )
    for r in cur.fetchall():
      failed_blockers.append({"type": "bug", **dict(r)})

  conn.commit()
  conn.close()
  out_payload: dict[str, Any] = {
      "active_stage": stage_id,
      "stage_name": stage_name,
      "dispatched_count": len(subagents),
      "dispatch_payload": {"Subagents": subagents},
  }
  if failed_blockers:
    out_payload["failed_blockers"] = failed_blockers
  return out_payload


def record_review(
    node_id: int, status: str, notes: str, db_path: str | None = None
) -> dict[str, Any]:
  """Records a progressive rewrite review pass and updates review_streak."""
  conn = get_db(db_path)
  cur = conn.cursor()
  cur.execute("SELECT review_streak FROM nodes WHERE node_id = ?", (node_id,))
  row = cur.fetchone()
  if not row:
    conn.close()
    return {"error": f"Node {node_id} not found"}

  streak = int(row["review_streak"])
  if status == "CLEAN":
    new_streak = streak + 1
    new_status = "COMPLETED" if new_streak >= 2 else "PROGRESSIVE_REVIEW"
  else:
    # FIXED_ISSUES resets streak to 0 so two fresh sequential passes are needed
    new_streak = 0
    new_status = "PROGRESSIVE_REVIEW"

  cur.execute(
      "INSERT INTO reviews (node_id, pass_number, review_status, notes) VALUES"
      " (?, ?, ?, ?)",
      (node_id, streak + 1, status, notes),
  )
  cur.execute(
      "UPDATE nodes SET review_streak = ?, status = ? WHERE node_id = ?",
      (new_streak, new_status, node_id),
  )
  conn.commit()
  conn.close()
  return {
      "node_id": node_id,
      "review_status": status,
      "new_review_streak": new_streak,
      "node_status": new_status,
  }


def report_status(
    show_failed: bool, db_path: str | None = None
) -> dict[str, Any]:
  """Outputs JSON status report of active stage, node counts, and coverage."""
  conn = get_db(db_path)
  cur = conn.cursor()
  cur.execute(
      "SELECT stage_id, stage_name, status, exit_gate_query FROM stages WHERE"
      " status = 'IN_PROGRESS' ORDER BY stage_id ASC LIMIT 1"
  )
  stage_row = cur.fetchone()
  if not stage_row:
    conn.close()
    return {"stage_status": "all_stages_complete"}

  stage_id = int(stage_row["stage_id"])
  cur.execute(stage_row["exit_gate_query"])
  gate_passed = cur.fetchone()[0] == 1

  cur.execute("SELECT status, COUNT(*) as cnt FROM nodes GROUP BY status")
  counts = {str(r["status"]): int(r["cnt"]) for r in cur.fetchall()}

  cur.execute(
      "SELECT review_streak, COUNT(*) as cnt FROM nodes WHERE stage = 3 GROUP"
      " BY review_streak"
  )
  streaks = {str(r["review_streak"]): int(r["cnt"]) for r in cur.fetchall()}

  cur.execute("SELECT COUNT(*) FROM isomorphism_map")
  total_sym = int(cur.fetchone()[0])
  cur.execute(
      "SELECT COUNT(*) FROM isomorphism_map WHERE isomorphism_status !="
      " 'unmapped'"
  )
  mapped_sym = int(cur.fetchone()[0])
  coverage = (mapped_sym / total_sym) if total_sym > 0 else 1.0

  cur.execute(
      "SELECT status, COUNT(*) as cnt FROM triage_queue GROUP BY status"
  )
  triage_counts = {str(r["status"]): int(r["cnt"]) for r in cur.fetchall()}

  out: dict[str, Any] = {
      "active_stage": stage_id,
      "stage_name": str(stage_row["stage_name"]),
      "stage_status": "stage_complete" if gate_passed else "in_progress",
      "node_counts": counts,
      "review_streaks": streaks,
      "triage_counts": triage_counts,
      "isomorphism_coverage_ratio": round(coverage, 4),
  }
  if show_failed:
    cur.execute(
        "SELECT node_id, source_symbol, last_error FROM nodes WHERE status ="
        " 'FAILED'"
    )
    out["failed_nodes"] = [dict(r) for r in cur.fetchall()]
    cur.execute(
        "SELECT bug_id, test_name, error_signature, resolution_notes FROM"
        " triage_queue WHERE status = 'FAILED'"
    )
    out["failed_bugs"] = [dict(r) for r in cur.fetchall()]
  conn.close()
  return out


def advance_stage(db_path: str | None = None) -> dict[str, Any]:
  """Evaluates exit gate of active stage and advances to the next stage."""
  conn = get_db(db_path)
  cur = conn.cursor()
  cur.execute(
      "SELECT stage_id, exit_gate_query FROM stages WHERE status ="
      " 'IN_PROGRESS' ORDER BY stage_id ASC LIMIT 1"
  )
  row = cur.fetchone()
  if not row:
    conn.close()
    return {"status": "all_stages_complete"}
  stage_id = int(row["stage_id"])
  cur.execute(row["exit_gate_query"])
  if cur.fetchone()[0] != 1:
    conn.close()
    return {
        "error": f"Stage {stage_id} exit gate not satisfied; cannot advance."
    }

  cur.execute(
      "UPDATE stages SET status = 'COMPLETED' WHERE stage_id = ?", (stage_id,)
  )
  if stage_id < 4:
    cur.execute(
        "UPDATE stages SET status = 'IN_PROGRESS' WHERE stage_id = ?",
        (stage_id + 1,),
    )
    conn.commit()
    conn.close()
    return {"advanced_from": stage_id, "active_stage": stage_id + 1}
  else:
    conn.commit()
    conn.close()
    return {"advanced_from": 4, "status": "all_stages_complete"}


def converge_check(db_path: str | None = None) -> dict[str, Any]:
  """Checks whether all nodes, symbols, and triage bugs have converged."""
  conn = get_db(db_path)
  cur = conn.cursor()
  cur.execute("SELECT COUNT(*) FROM triage_queue WHERE status != 'RESOLVED'")
  open_bugs = int(cur.fetchone()[0])
  cur.execute(
      "SELECT COUNT(*) FROM nodes WHERE stage = 3 AND (status != 'COMPLETED'"
      " OR review_streak < 2)"
  )
  unverified_nodes = int(cur.fetchone()[0])
  cur.execute(
      "SELECT COUNT(*) FROM isomorphism_map WHERE isomorphism_status ="
      " 'unmapped'"
  )
  unmapped_symbols = int(cur.fetchone()[0])
  cur.execute("SELECT COUNT(*) FROM nodes WHERE stage = 3")
  total_nodes = int(cur.fetchone()[0])
  cur.execute("SELECT COUNT(*) FROM isomorphism_map")
  total_symbols = int(cur.fetchone()[0])
  cur.execute(
      "SELECT oracle_name, test_command FROM test_oracles WHERE status ="
      " 'ACTIVE'"
  )
  oracles = [dict(r) for r in cur.fetchall()]
  conn.close()

  converged = (
      (total_nodes > 0 or total_symbols > 0)
      and open_bugs == 0
      and unverified_nodes == 0
      and unmapped_symbols == 0
  )
  return {
      "converged": converged,
      "open_triage_bugs": open_bugs,
      "unverified_nodes": unverified_nodes,
      "unmapped_symbols": unmapped_symbols,
      "registered_oracles": oracles,
  }


def main(argv: list[str] | None = None) -> None:
  """Main entry point for the Fractal Rewrite CLI Harness."""
  parser = argparse.ArgumentParser(description="Fractal Rewrite CLI Harness")
  parser.add_argument(
      "--db-path",
      default=None,
      help=(
          "Explicit path to state.db (default: FRACTAL_DB_PATH or"
          " .fractal_rewrite/state.db)"
      ),
  )
  subparsers = parser.add_subparsers(dest="cmd", required=True)

  p_init = subparsers.add_parser("init")
  p_init.add_argument("--prompt", required=True)
  p_init.add_argument("--source-target", required=True)
  p_init.add_argument("--target-lang", required=True)
  p_init.add_argument("--verification-cmd", default=DEFAULT_VERIFICATION_CMD)
  p_init.add_argument("--domain-prompt", default=DEFAULT_DOMAIN_PROMPT)

  p_conf = subparsers.add_parser("configure")
  p_conf.add_argument("--verification-cmd", default=None)
  p_conf.add_argument("--domain-prompt", default=None)

  p_batch_sym = subparsers.add_parser("batch-import-symbols")
  p_batch_sym.add_argument("--file", default=None)

  p_batch_edges = subparsers.add_parser("batch-import-edges")
  p_batch_edges.add_argument("--file", default=None)

  p_reg_sym = subparsers.add_parser("register-symbol")
  p_reg_sym.add_argument("--symbol", required=True)
  p_reg_sym.add_argument("--source-file", required=True)
  p_reg_sym.add_argument("--line-start", type=int, required=True)
  p_reg_sym.add_argument("--line-end", type=int, required=True)
  p_reg_sym.add_argument("--tier", type=int, default=0)
  p_reg_sym.add_argument("--target-file", default="TBD")
  p_reg_sym.add_argument("--target-symbol", default=None)
  p_reg_sym.add_argument("--status", default="mapped")
  p_reg_sym.add_argument("--verification-cmd", default=None)

  p_add_edge = subparsers.add_parser("add-edge")
  p_add_edge.add_argument(
      "--parent-symbol", "--depends-on", dest="parent_symbol", required=True
  )
  p_add_edge.add_argument(
      "--child-symbol", "--symbol", dest="child_symbol", required=True
  )

  p_reg_oracle = subparsers.add_parser("register-oracle")
  p_reg_oracle.add_argument("--name", required=True)
  p_reg_oracle.add_argument(
      "--type",
      choices=[
          "black_box_cli",
          "rpc_replay",
          "ffi_micro_oracle",
          "white_box_probe",
          "fuzz",
      ],
      required=True,
  )
  p_reg_oracle.add_argument("--cmd", dest="oracle_cmd", required=True)
  p_reg_oracle.add_argument("--tier", type=int, default=0)

  subparsers.add_parser("compute-topology")

  p_next = subparsers.add_parser("next")
  p_next.add_argument("--limit", type=int, default=8)
  p_next.add_argument(
      "--typename-map",
      default=None,
      help="JSON map overriding stage archetype TypeNames",
  )

  p_pass = subparsers.add_parser("pass-node")
  p_pass.add_argument("--node-id", type=int, required=True)

  p_rev = subparsers.add_parser("record-review")
  p_rev.add_argument("--node-id", type=int, required=True)
  p_rev.add_argument(
      "--status", choices=["CLEAN", "FIXED_ISSUES"], required=True
  )
  p_rev.add_argument("--notes", default="")

  p_fail = subparsers.add_parser("fail-node")
  p_fail.add_argument("--node-id", type=int, required=True)
  p_fail.add_argument("--error", required=True)

  p_status = subparsers.add_parser("status")
  p_status.add_argument("--show-failed", action="store_true")

  subparsers.add_parser("advance-stage")

  p_triage = subparsers.add_parser("triage-tests")
  p_triage.add_argument("--test-target", default=None)
  p_triage.add_argument("--error-signature", default=None)
  p_triage.add_argument(
      "--all-passed",
      action="store_true",
      help="Mark Stage 4 test suite as verified with zero failures",
  )

  p_resolve = subparsers.add_parser("resolve-bug")
  p_resolve.add_argument("--bug-id", type=int, required=True)
  p_resolve.add_argument("--module-path", required=True)
  p_resolve.add_argument("--rule-summary", required=True)
  p_resolve.add_argument("--source-ref", required=True)

  p_fail_bug = subparsers.add_parser("fail-bug")
  p_fail_bug.add_argument("--bug-id", type=int, required=True)
  p_fail_bug.add_argument("--error", required=True)

  p_bench = subparsers.add_parser("record-benchmark")
  p_bench.add_argument("--name", required=True)
  p_bench.add_argument("--hotspot", required=True)
  p_bench.add_argument("--baseline", type=float, required=True)
  p_bench.add_argument("--current", type=float, required=True)
  p_bench.add_argument("--unit", required=True)
  p_bench.add_argument("--notes", default="")

  subparsers.add_parser("converge")

  args = parser.parse_args(argv)
  db_path = args.db_path

  if args.cmd == "init":
    res = init_db(
        prompt=args.prompt,
        source_target=args.source_target,
        target_lang=args.target_lang,
        verification_cmd=args.verification_cmd,
        domain_prompt=args.domain_prompt,
        db_path=db_path,
    )
    print(json.dumps(res))
  elif args.cmd == "configure":
    res = configure_db(
        verification_cmd=args.verification_cmd,
        domain_prompt=args.domain_prompt,
        db_path=db_path,
    )
    print(json.dumps(res))
  elif args.cmd == "batch-import-symbols":
    res = batch_import_symbols(args.file, db_path=db_path)
    print(json.dumps(res))
  elif args.cmd == "batch-import-edges":
    res = batch_import_edges(args.file, db_path=db_path)
    print(json.dumps(res))
  elif args.cmd == "register-symbol":
    conn = get_db(db_path)
    cur = conn.cursor()
    ver_cmd = args.verification_cmd or get_metadata(
        cur, "verification_cmd", DEFAULT_VERIFICATION_CMD
    )
    upsert_symbol_and_node(
        cur=cur,
        symbol=args.symbol,
        source_file=args.source_file,
        line_start=args.line_start,
        line_end=args.line_end,
        target_file=args.target_file,
        target_symbol=args.target_symbol,
        tier=args.tier,
        status=args.status,
        verification_cmd=ver_cmd,
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "ok", "symbol": args.symbol}))
  elif args.cmd == "add-edge":
    conn = get_db(db_path)
    cur = conn.cursor()
    cur.execute(
        "SELECT node_id FROM nodes WHERE source_symbol = ?",
        (args.parent_symbol,),
    )
    p_row = cur.fetchone()
    cur.execute(
        "SELECT node_id FROM nodes WHERE source_symbol = ?",
        (args.child_symbol,),
    )
    c_row = cur.fetchone()
    if p_row and c_row:
      cur.execute(
          "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
          (p_row["node_id"], c_row["node_id"]),
      )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "ok"}))
  elif args.cmd == "register-oracle":
    conn = get_db(db_path)
    conn.execute(
        """INSERT OR REPLACE INTO test_oracles
           (oracle_name, oracle_type, test_command, target_tier)
           VALUES (?, ?, ?, ?)""",
        (args.name, args.type, args.oracle_cmd, args.tier),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "ok", "oracle_name": args.name}))
  elif args.cmd == "compute-topology":
    res = compute_topology(db_path=db_path)
    print(json.dumps(res))
  elif args.cmd == "next":
    tn_map = json.loads(args.typename_map) if args.typename_map else None
    res = dispatch_next(args.limit, typenames=tn_map, db_path=db_path)
    print(json.dumps(res, indent=2))
  elif args.cmd == "pass-node":
    conn = get_db(db_path)
    conn.execute(
        "UPDATE nodes SET status = 'PROGRESSIVE_REVIEW', review_streak = 0"
        " WHERE node_id = ?",
        (args.node_id,),
    )
    conn.commit()
    conn.close()
    print(
        json.dumps({
            "node_id": args.node_id,
            "status": "PROGRESSIVE_REVIEW",
            "message": (
                "Initial build complete; queued for Progressive Rewrite review."
            ),
        })
    )
  elif args.cmd == "record-review":
    res = record_review(args.node_id, args.status, args.notes, db_path=db_path)
    print(json.dumps(res))
  elif args.cmd == "fail-node":
    conn = get_db(db_path)
    cur = conn.cursor()
    cur.execute(
        "UPDATE nodes SET retry_count = retry_count + 1, last_error = ?,"
        " status = CASE WHEN retry_count + 1 >= 3 THEN 'FAILED' ELSE 'PENDING'"
        " END WHERE node_id = ?",
        (args.error, args.node_id),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "recorded_failure", "node_id": args.node_id}))
  elif args.cmd == "status":
    res = report_status(args.show_failed, db_path=db_path)
    print(json.dumps(res, indent=2))
  elif args.cmd == "advance-stage":
    res = advance_stage(db_path=db_path)
    print(json.dumps(res))
  elif args.cmd == "triage-tests":
    if args.all_passed:
      conn = get_db(db_path)
      set_metadata(conn.cursor(), "stage4_test_suite_passed", "1")
      conn.commit()
      conn.close()
      print(json.dumps({"status": "all_tests_passed"}))
    else:
      if not args.test_target:
        parser.error(
            "triage-tests requires either --test-target or --all-passed"
        )
      err_sig = args.error_signature
      if not err_sig and not sys.stdin.isatty():
        piped_log = sys.stdin.read().strip()
        if piped_log:
          err_sig = piped_log[:300]
      err_sig = err_sig or "Test failure recorded"

      conn = get_db(db_path)
      conn.execute(
          "INSERT INTO triage_queue (test_name, error_signature, failing_tier)"
          " VALUES (?, ?, 0)",
          (args.test_target, err_sig),
      )
      conn.commit()
      conn.close()
      print(
          json.dumps({
              "status": "triaged",
              "test_target": args.test_target,
              "error_signature": err_sig,
          })
      )
  elif args.cmd == "resolve-bug":
    conn = get_db(db_path)
    conn.execute(
        "UPDATE triage_queue SET status = 'RESOLVED', resolution_notes = ?"
        " WHERE bug_id = ?",
        (args.rule_summary, args.bug_id),
    )
    conn.execute(
        "INSERT INTO invariants (module_path, rule_summary, source_reference)"
        " VALUES (?, ?, ?)",
        (args.module_path, args.rule_summary, args.source_ref),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "resolved", "bug_id": args.bug_id}))
  elif args.cmd == "fail-bug":
    conn = get_db(db_path)
    cur = conn.cursor()
    cur.execute(
        "UPDATE triage_queue SET retry_count = retry_count + 1,"
        " resolution_notes = ?, status = CASE WHEN retry_count + 1 >= 3 THEN"
        " 'FAILED' ELSE 'PENDING' END WHERE bug_id = ?",
        (args.error, args.bug_id),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "recorded_bug_failure", "bug_id": args.bug_id}))
  elif args.cmd == "record-benchmark":
    conn = get_db(db_path)
    conn.execute(
        """INSERT INTO benchmarks
           (benchmark_name, hotspot_symbol, baseline_metric, current_metric, unit, notes)
           VALUES (?, ?, ?, ?, ?, ?)""",
        (
            args.name,
            args.hotspot,
            args.baseline,
            args.current,
            args.unit,
            args.notes,
        ),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "recorded_benchmark", "name": args.name}))
  elif args.cmd == "converge":
    res = converge_check(db_path=db_path)
    print(json.dumps(res))


if __name__ == "__main__":
  main()
