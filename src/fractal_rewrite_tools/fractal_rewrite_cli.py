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
import collections
import json
import os
import re
import shlex
import sqlite3
import sys
from typing import Any

DEFAULT_VERIFICATION_CMD = "echo 'Configure verification_cmd for target tier'"

# Seconds a contended write waits for the SQLite lock before giving up. Wave
# dispatch fans out to many subagents that all commit to the same state.db.
DB_LOCK_TIMEOUT_SECONDS = 30.0

# Characters kept of each part of a triage error signature: the line that
# names the failure, and the tail of the piped log.
ERROR_SIGNATURE_MAX_CHARS = 300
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

# The keys an edges.json entry may name its two ends by, in precedence order.
# The first of each is the documented name, and the only one messages and help
# show. `parent_symbol` / `child_symbol` and `depends_on` / `symbol` are what
# older files use, still read; they read like a call tree, whose parent is the
# caller, the opposite of what they mean here.
DEPENDENCY_KEYS = ("dependency_symbol", "parent_symbol", "depends_on")
DEPENDENT_KEYS = ("dependent_symbol", "child_symbol", "symbol")

# Inverted edges a refusal names before it only counts the rest.
MAX_REPORTED_EDGES = 5

# Symbols a refusal names on the path it marks, the last one included, before
# it only counts the rest. The path is a shortest one, so it is rarely long.
MAX_PATH_SYMBOLS = 64

# Refused edges a refusal searches paths for; it only counts the rest. Each
# search may walk the whole graph, so a batch written caller first, with
# thousands of refused edges, would otherwise take minutes.
MAX_CHECKED_EDGES = 50

# Symbols bound to one query; SQLite allows 32,766 variables, or 999 before
# version 3.32.
SQL_CHUNK_SIZE = 400

# Unknown symbols `batch-import-edges` names before it only counts the rest.
MAX_REPORTED_SYMBOLS = 20

# Blocked PENDING nodes, each with what it waits on, that a Stage 3 `next`
# names before it only counts the rest.
MAX_REPORTED_BLOCKED = 20

# Cycle peers a Stage 3 prompt names before it only counts the rest. A prompt
# names only the peers its symbol calls, so a large cycle does not put every
# member into every prompt.
MAX_LISTED_PEERS = 32

# Members `cycle-peers` lists before it only counts the rest.
MAX_CYCLE_PEERS_SHOWN = 100

# Cycles being written, and their target files, that a Stage 3 prompt names
# before it only counts the rest.
MAX_LISTED_OPEN_CYCLES = 5
MAX_LISTED_OPEN_FILES = 10

# Times reviewers may hand a node back (`hand-back`) before it is FAILED and
# left to the orchestrator.
MAX_HAND_BACKS = 3

# The range of an SQLite INTEGER; a larger value raises OverflowError when
# stored.
SQLITE_INT_MIN = -(2**63)
SQLITE_INT_MAX = 2**63 - 1

# Statuses `reset-node` / `reset-bug` take without `--force`: failed, or
# claimed by a subagent that may have died. Resetting a finished item reopens
# work the later stages no longer dispatch.
RESETTABLE_NODE_STATUSES = ("FAILED", "IN_PROGRESS", "IN_REVIEW")
RESETTABLE_BUG_STATUSES = ("FAILED", "IN_PROGRESS")

# Node statuses whose rewrite is written, so a cycle peer can import it.
WRITTEN_NODE_STATUSES = ("PROGRESSIVE_REVIEW", "IN_REVIEW", "COMPLETED")

# Lines of a piped test log that carry the failure itself: a panic, compiler
# error, gtest failure or assertion. A Python traceback is read first, by
# `_traceback_end`, whatever its exception is called; these come next, before
# `GENERIC_FAILURE_MARKERS`, which also match the runner's status line for a
# test (libtest's `test x ... FAILED`, gtest's `[  FAILED  ] Suite.Case`),
# printed before or after the failure itself.
SPECIFIC_FAILURE_MARKERS = (
    "panicked at",
    "error[E",
    ": Failure",
    "AssertionError",
    "Error:",
)
GENERIC_FAILURE_MARKERS = ("FAIL",)

# Metadata key that is "0" while the stored tiers and SCC groups match the
# recorded symbols and edges. Anything that changes those sets it to "1", and
# Stage 3's `next` recomputes the topology before dispatching.
TOPOLOGY_STALE_KEY = "topology_stale"

# What to do when `init` or `next` refuses the state.db path.
DB_PATH_REMEDY = (
    "Pass `--db-path` (or set FRACTAL_DB_PATH) to a state.db file path whose"
    " directories contain none of these characters."
)

# What to do when `init` or `next` refuses the path of this script.
SCRIPT_PATH_REMEDY = (
    "Copy fractal_rewrite_cli.py to a directory whose path contains none of"
    " these characters, and run it from there."
)

# How the dispatch prompts tell an agent to fill a `'<...>'` placeholder.
QUOTING_NOTE = (
    "   Fill each `'<...>'` placeholder inside its single quotes, so the shell"
    " passes `$`, backticks and spaces through unchanged; write a single quote"
    " inside one as `'\\''`.\n"
)

# The placeholder arguments of the Stage 2 and Stage 4 commands.
ORACLE_ARGS = (
    " register-oracle --name='<oracle_name>' --type=ffi_micro_oracle"
    " --cmd='<verification_command>' --tier=0"
)
RESOLVE_ARGS = (
    " --module-path='<target_file>' --rule-summary='<summary>'"
    " --source-ref='<file:lines>'"
)
FAIL_ARGS = " --error='<diagnostic notes>'"
TRIAGE_ARGS = " --test-target='<target_name>'"

# Why a dispatched agent sends its handshake rather than ending on it.
NOT_RELAYED = "Your final response is not relayed."


def resolve_db_path(
    explicit_path: str | None = None, *, create_dirs: bool = True
) -> str:
  """Resolves the SQLite database path from flag, env var, or default.

  Args:
    explicit_path: Path given on the command line, if any.
    create_dirs: Whether to create the path's missing directories.

  Returns:
    The absolute path.
  """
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

  path = os.path.abspath(db_file)
  parent_dir = os.path.dirname(path)
  if create_dirs and parent_dir and not os.path.exists(parent_dir):
    os.makedirs(parent_dir, exist_ok=True)
  return path


def get_db(db_path: str | None = None) -> sqlite3.Connection:
  """Returns a SQLite connection to state.db configured for concurrent use.

  The harness is written to by many subagents in parallel, so the connection
  enables WAL journaling (concurrent readers alongside one writer) and a busy
  timeout so a contended write waits instead of raising "database is locked".

  Opening a connection also migrates an older state.db: it may add `nodes`
  columns and update `scc_id` (see `_add_missing_node_columns`), so it can
  itself raise "database is locked" if another writer holds the lock past the
  busy timeout.

  Args:
    db_path: Explicit database path, or None to resolve from env/cwd.

  Returns:
    An open connection with `sqlite3.Row` as the row factory.
  """
  resolved = resolve_db_path(db_path)
  conn = sqlite3.connect(resolved, timeout=DB_LOCK_TIMEOUT_SECONDS)
  try:
    conn.row_factory = sqlite3.Row
    conn.execute(f"PRAGMA busy_timeout={int(DB_LOCK_TIMEOUT_SECONDS * 1000)}")
    conn.execute("PRAGMA journal_mode=WAL")
    _add_missing_node_columns(conn)
  except BaseException:
    conn.close()
    raise
  return conn


# Columns `nodes` gained after state.db files were already in use. The prompts
# run the latest CLI, so a campaign in flight meets a new column without
# running `init` again.
_ADDED_NODE_COLUMNS = (
    ("scc_id", "INTEGER DEFAULT 0"),
    ("declared_tier", "INTEGER"),
    ("hand_backs", "INTEGER DEFAULT 0"),
)


def _add_missing_node_columns(conn: sqlite3.Connection) -> None:
  """Adds to `nodes` each of `_ADDED_NODE_COLUMNS` an older state.db lacks.

  It also moves each node still in SCC group 0 into a group of its own, and
  creates the indexes Stage 3's gate reads (`_create_indexes`). A database
  without a `nodes` table is left alone: `init` creates it whole.

  Args:
    conn: Connection outside any transaction.
  """
  present = {row["name"] for row in conn.execute("PRAGMA table_info(nodes)")}
  if not present:
    return
  for name, declaration in _ADDED_NODE_COLUMNS:
    if name not in present:
      try:
        conn.execute(f"ALTER TABLE nodes ADD COLUMN {name} {declaration}")
      except sqlite3.OperationalError:
        # A concurrent invocation may have added it first; anything else, such
        # as a lock held past the busy timeout, is re-raised here rather than
        # surfacing later as "no such column".
        now = {row["name"] for row in conn.execute("PRAGMA table_info(nodes)")}
        if name not in now:
          raise
  # Each node is its own group until `compute-topology` runs, as
  # `upsert_symbol_and_node` gives an ungrouped node. Group 0 is what the column
  # default, and the `init` of an older CLI, left nodes in; all of them in one
  # group, the Stage 3 gate would block nothing.
  if conn.execute(
      "SELECT 1 FROM nodes WHERE scc_id = 0 OR scc_id IS NULL LIMIT 1"
  ).fetchone():
    conn.execute(
        "UPDATE nodes SET scc_id = node_id WHERE scc_id = 0 OR scc_id IS NULL"
    )
    conn.commit()
  _create_indexes(conn)


def _create_indexes(conn: sqlite3.Connection) -> None:
  """Creates the indexes Stage 3's dependency gate reads, if missing.

  Without them the gate scans every edge for every PENDING node: about 40 s at
  10,000 nodes, long enough for a concurrent writer to time out.

  Args:
    conn: Connection outside any transaction, or in the caller's.
  """
  conn.execute("CREATE INDEX IF NOT EXISTS edges_child ON edges (child_id)")
  conn.execute("CREATE INDEX IF NOT EXISTS nodes_scc ON nodes (scc_id)")
  if not conn.in_transaction:
    conn.commit()


def begin_immediate(conn: sqlite3.Connection) -> None:
  """Starts an IMMEDIATE write transaction if not already in a transaction."""
  if not conn.in_transaction:
    conn.execute("BEGIN IMMEDIATE")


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
  resolved = resolve_db_path(db_path, create_dirs=False)
  # Refuse, before creating any directory, a path that `next` would refuse on
  # every call.
  _cli_prefix(resolved)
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
        scc_id INTEGER DEFAULT 0,
        declared_tier INTEGER,
        source_symbol TEXT UNIQUE NOT NULL,
        source_file TEXT NOT NULL,
        source_line_start INTEGER NOT NULL,
        source_line_end INTEGER NOT NULL,
        target_file TEXT NOT NULL,
        status TEXT DEFAULT 'PENDING',
        review_streak INTEGER DEFAULT 0,
        retry_count INTEGER DEFAULT 0,
        hand_backs INTEGER DEFAULT 0,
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
  _create_indexes(conn)

  begin_immediate(conn)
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
    all_nodes: bool = False,
) -> dict[str, Any]:
  """Updates domain or verification configuration in state.db metadata.

  Args:
    verification_cmd: New campaign default verification command, or None.
    domain_prompt: New domain prompt, or None.
    db_path: Optional override path to the SQLite state database.
    all_nodes: Whether `verification_cmd` also replaces the command of every
      node, its own included. By default only nodes on the old default, or on
      the placeholder `DEFAULT_VERIFICATION_CMD`, move to it.

  Returns:
    A status dictionary naming the updated keys and how many nodes now run
    the new default.
  """
  if all_nodes and verification_cmd is None:
    raise ValueError(
        "`--all-nodes` gives every node the new `--verification-cmd`; pass"
        " one: nothing was changed."
    )
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  updated = []
  nodes_updated = 0
  if verification_cmd is not None:
    # A node registered without a command of its own got a copy of the
    # campaign default; it follows the default, as `next` would otherwise run
    # the old one. The placeholder counts as no command: an older CLI copied
    # it onto nodes imported before the default was configured.
    old_default = get_metadata(
        cur, "verification_cmd", DEFAULT_VERIFICATION_CMD
    )
    set_metadata(cur, "verification_cmd", verification_cmd)
    if all_nodes:
      cur.execute("UPDATE nodes SET verification_cmd = ?", (verification_cmd,))
    else:
      cur.execute(
          "UPDATE nodes SET verification_cmd = ? WHERE verification_cmd IN"
          " (?, ?)",
          (verification_cmd, old_default, DEFAULT_VERIFICATION_CMD),
      )
    nodes_updated = cur.rowcount
    updated.append("verification_cmd")
  if domain_prompt is not None:
    set_metadata(cur, "domain_prompt", domain_prompt)
    updated.append("domain_prompt")
  conn.commit()
  conn.close()
  return {
      "status": "configured",
      "updated_keys": updated,
      "nodes_on_new_default": nodes_updated,
  }


def _line_breaking_refusal(*values: tuple[str, str]) -> str | None:
  """Refuses values a prompt prints on one line, if one breaks a line.

  Args:
    *values: (what the value is, the value) pairs.

  Returns:
    The refusal, or None if no value holds a line break or another control
    character.
  """
  for what, text in values:
    if _breaks_lines(text):
      return (
          f"Refusing {what} {text!r}: it contains a line break or another"
          " control character, which would start a line of its own in the"
          " prompts that print it. Nothing was recorded."
      )
  return None


def check_symbol_entry(
    symbol: str,
    source_file: str,
    target_file: str | None = None,
    target_symbol: str | None = None,
) -> None:
  """Refuses a symbol or file that `next` could not put in a command or line.

  Args:
    symbol: Source symbol being registered.
    source_file: File it is defined in.
    target_file: Target file it is written to, if given.
    target_symbol: Target symbol, if given.

  Raises:
    ValueError: One holds a line break or another control character
      (`_breaks_lines`). A multi-line signature must be registered on one
      line, with its whitespace collapsed.
  """
  for what, text in (
      ("symbol", symbol),
      ("source file", source_file),
      ("target file", target_file),
      ("target symbol", target_symbol),
  ):
    if text is not None and _breaks_lines(text):
      raise ValueError(
          f"Refusing {what} {text!r}: it contains a line break or another"
          " control character (TAB included), which no command or prompt"
          " line can carry. Register it on one line, with runs of whitespace"
          " collapsed to one space."
      )


def upsert_symbol_and_node(
    cur: sqlite3.Cursor,
    symbol: str,
    source_file: str,
    line_start: int,
    line_end: int,
    target_file: str,
    tier: int | None,
    status: str,
    verification_cmd: str,
    target_symbol: str | None = None,
    verification_cmd_given: bool = True,
    start_tier: int | None = None,
) -> None:
  """Inserts or updates a symbol in isomorphism_map and nodes.

  Args:
    cur: Cursor inside the caller's write transaction.
    symbol: Source symbol, the node's key.
    source_file: File the symbol is defined in.
    line_start: First line of its definition.
    line_end: Last line of its definition.
    target_file: File its rewrite goes to.
    tier: The tier the caller declares for it (`--declared-tier`, a
      `declared_tier` key), or None to declare none. A declared tier becomes the
      stored tier, which `compute-topology` overwrites; it is also kept as
      `declared_tier`, which nothing overwrites but a later declaration or
      `declare-tier`, and which is all the edge orientation checks compare.
    status: Isomorphism status.
    verification_cmd: Command that verifies the node's rewrite.
    target_symbol: Name of its rewrite, or None for `symbol`.
    verification_cmd_given: Whether the caller named `verification_cmd`. If not,
      it is the campaign default: a new node gets it, and a registered node
      keeps the command it has (a copy of the default follows `configure`),
      unless that is the placeholder `DEFAULT_VERIFICATION_CMD`, which counts as
      no command.
    start_tier: A starting tier that declares nothing (`--tier`, a `tier` key,
      as older files and examples set it), used when `tier` is None. With
      neither, a stored tier is left as it is and a new node starts at 0.
  """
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
         (stage, tier, declared_tier, source_symbol, source_file,
          source_line_start, source_line_end, target_file, verification_cmd)
         VALUES (3, ?, ?, ?, ?, ?, ?, ?, ?)
         ON CONFLICT(source_symbol) DO UPDATE SET
           tier=COALESCE(excluded.declared_tier, ?, tier),
           declared_tier=COALESCE(excluded.declared_tier, declared_tier),
           source_file=excluded.source_file,
           source_line_start=excluded.source_line_start,
           source_line_end=excluded.source_line_end,
           target_file=excluded.target_file,
           verification_cmd=CASE WHEN ? OR verification_cmd = ?
                                 THEN excluded.verification_cmd
                                 ELSE verification_cmd END""",
      (
          tier if tier is not None else (start_tier or 0),
          tier,
          symbol,
          source_file,
          line_start,
          line_end,
          target_file,
          verification_cmd,
          start_tier,
          1 if verification_cmd_given else 0,
          DEFAULT_VERIFICATION_CMD,
      ),
  )
  cur.execute(
      "UPDATE nodes SET scc_id = node_id WHERE source_symbol = ? AND"
      " scc_id = 0",
      (symbol,),
  )
  set_metadata(cur, TOPOLOGY_STALE_KEY, "1")


def batch_import_symbols(
    file_path: str | None, db_path: str | None = None
) -> dict[str, Any]:
  """Batch imports symbols from a JSON file or stdin pipe into state.db.

  Args:
    file_path: Path to the JSON symbols file, or None to read from stdin.
    db_path: Optional override path to the SQLite state database.

  An entry's `declared_tier` declares its tier; a `tier`, as older files and
  examples set on every entry, is only a starting tier that `compute-topology`
  overwrites, and declares nothing.

  Returns:
    A status dictionary with the count of imported symbols, and a `warning`
    when a declared tier contradicts a recorded edge.

  Raises:
    ValueError: An entry's symbol or source file holds a line break or another
      control character, or a tier or line number is not an integer in
      SQLite's range; nothing is imported.
  """
  if file_path:
    with open(file_path, "r", encoding="utf-8") as f:
      data = json.load(f)
  else:
    data = json.load(sys.stdin)
  for item in data:
    sym = str(item.get("symbol") or item["source_symbol"])
    target_symbol = item.get("target_symbol")
    check_symbol_entry(
        sym,
        str(item["source_file"]),
        str(item.get("target_file", "TBD")),
        None if target_symbol is None else str(target_symbol),
    )
    for key in (
        "declared_tier",
        "tier",
        "line_start",
        "source_line_start",
        "line_end",
        "source_line_end",
    ):
      value = item.get(key)
      if value is None:
        continue
      # JSON integers only: `int()` would take 1.7, true or "3", and raise
      # OverflowError on 1e400.
      if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(
            f"Entry {sym!r}: `{key}` is {value!r}, not an integer; nothing was"
            " imported."
        )
      if not SQLITE_INT_MIN <= value <= SQLITE_INT_MAX:
        raise ValueError(
            f"Entry {sym!r}: `{key}` is {value}, outside SQLite's 64-bit"
            " integer range; nothing was imported."
        )
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  default_ver_cmd = get_metadata(
      cur, "verification_cmd", DEFAULT_VERIFICATION_CMD
  )
  imported = 0
  declared = []
  for item in data:
    sym = item.get("symbol") or item["source_symbol"]
    l_start = item.get("line_start") or item.get("source_line_start", 1)
    l_end = item.get("line_end") or item.get("source_line_end", 1)
    tier = item.get("declared_tier")
    upsert_symbol_and_node(
        cur=cur,
        symbol=sym,
        source_file=item["source_file"],
        line_start=int(l_start),
        line_end=int(l_end),
        target_file=item.get("target_file", "TBD"),
        tier=tier,
        status=item.get("status", "mapped"),
        verification_cmd=item.get("verification_cmd", default_ver_cmd),
        target_symbol=item.get("target_symbol"),
        verification_cmd_given="verification_cmd" in item,
        start_tier=item.get("tier"),
    )
    imported += 1
    if tier is not None:
      declared.append(str(sym))
  warning = _contradicted_edges_warning(cur, declared)
  conn.commit()
  conn.close()
  result: dict[str, Any] = {"status": "ok", "imported_symbols": imported}
  if warning:
    result["warning"] = warning
  return result


def edge_end(edge: dict[str, Any], keys: tuple[str, ...]) -> str:
  """Returns the symbol an edges.json entry names under the first of `keys`.

  Args:
    edge: One edges.json entry.
    keys: `DEPENDENCY_KEYS` or `DEPENDENT_KEYS`.

  Returns:
    The symbol.

  Raises:
    ValueError: The entry names it under none of `keys`.
  """
  for key in keys:
    if edge.get(key):
      return str(edge[key])
  raise ValueError(f"Edge {edge!r} names no `{keys[0]}`.")


def _node(cur: sqlite3.Cursor, symbol: str) -> sqlite3.Row | None:
  """Returns the node registered for `symbol`, or None."""
  cur.execute(
      "SELECT node_id, declared_tier FROM nodes WHERE source_symbol = ?",
      (symbol,),
  )
  return cur.fetchone()


def _inverted(
    edges: list[tuple[str, sqlite3.Row, str, sqlite3.Row]],
) -> list[tuple[str, sqlite3.Row, str, sqlite3.Row]]:
  """Returns each edge that runs from a higher declared tier to a lower one.

  Only declared tiers are compared. A symbol registered without one has a
  stored tier of 0 until `compute-topology` overwrites it, and a stored tier
  is overwritten by it either way, so comparing stored tiers would refuse
  correct edges. Equal declared tiers are allowed: symbols on a cycle share
  one.

  Args:
    edges: (dependency, its node, dependent, its node) for each edge.

  Returns:
    The inverted ones, in input order.
  """
  return [
      edge
      for edge in edges
      if edge[1]["declared_tier"] is not None
      and edge[3]["declared_tier"] is not None
      and edge[1]["declared_tier"] > edge[3]["declared_tier"]
  ]


def _dependents(
    cur: sqlite3.Cursor, extra: list[tuple[int, int]]
) -> tuple[dict[int, list[int]], set[tuple[int, int]]]:
  """Maps each node ID to its dependents: in recorded edges and in `extra`.

  Args:
    cur: Cursor on state.db.
    extra: (dependency node ID, dependent node ID) of edges not yet recorded.

  Returns:
    The dependents of each node that has any, and the recorded edges as
    (dependency node ID, dependent node ID) pairs.
  """
  cur.execute("SELECT parent_id, child_id FROM edges")
  recorded = {(int(r["parent_id"]), int(r["child_id"])) for r in cur.fetchall()}
  dependents: dict[int, list[int]] = {}
  for dependency, dependent in [*recorded, *extra]:
    dependents.setdefault(dependency, []).append(dependent)
  return dependents, recorded


def _path(
    dependents: dict[int, list[int]], start: int, goal: int
) -> list[int] | None:
  """Returns a shortest path from `start` to `goal` through `dependents`.

  The search stops as soon as it reaches `goal`.

  Args:
    dependents: What `_dependents` returned.
    start: Node ID the path starts at.
    goal: Node ID the path ends at.

  Returns:
    The node IDs on the path, `start` first and `goal` last, or None if `goal`
    does not depend on `start`.
  """
  before: dict[int, int | None] = {start: None}
  queue = collections.deque([start])
  while queue:
    node = queue.popleft()
    for dependent in dependents.get(node, ()):
      if dependent in before:
        continue
      before[dependent] = node
      if dependent == goal:
        path = [goal]
        while (previous := before[path[-1]]) is not None:
          path.append(previous)
        return path[::-1]
      queue.append(dependent)
  return None


def _path_text(
    cur: sqlite3.Cursor, path: list[int], recorded: set[tuple[int, int]]
) -> str:
  """Names the symbols on `path` as `'A' -> 'B' -(batch)-> 'C'`, up to a cap.

  Args:
    cur: Cursor on state.db.
    path: Node IDs, as `_path` returns them.
    recorded: The recorded edges; any other step is an edge of the batch.

  Returns:
    The symbols, joined by arrows.
  """
  shown = list(range(len(path)))
  if len(path) > MAX_PATH_SYMBOLS:
    shown = shown[: MAX_PATH_SYMBOLS - 1] + shown[-1:]
  text = ""
  for position, index in enumerate(shown):
    cur.execute(
        "SELECT source_symbol FROM nodes WHERE node_id = ?", (path[index],)
    )
    row = cur.fetchone()
    # Another command may have retired the node since the batch named it.
    name = repr(str(row["source_symbol"])) if row else "(a retired symbol)"
    if position == 0:
      text = name
    elif index != shown[position - 1] + 1:
      text += f" -> ({index - shown[position - 1] - 1} more) -> {name}"
    elif (path[index - 1], path[index]) in recorded:
      text += f" -> {name}"
    else:
      text += f" -(batch)-> {name}"
  return text


def _inverted_error(
    cur: sqlite3.Cursor,
    inverted: list[tuple[str, sqlite3.Row, str, sqlite3.Row]],
    batch: list[tuple[str, sqlite3.Row, str, sqlite3.Row]],
) -> ValueError:
  """Returns the refusal of the edges `_inverted` found.

  Call it after the write transaction is rolled back: it only reads, and a
  large batch takes a while.

  Each refused edge is checked against the recorded edges plus the edges of
  `batch` that are not refused; refused edges never count, since any of them
  may be written backwards. An edge already recorded is marked so. An edge
  whose dependent already leads to its dependency through those edges is
  marked `closes a path`: as written, it closes a cycle, and swapped, it runs
  with the path. An edge whose dependency already leads to its dependent is
  marked `follows a path`: as written, it runs with the path, and swapped, it
  closes a cycle. Either mark names the path. Marked edges are listed first.
  Only the first `MAX_CHECKED_EDGES` refused edges are checked for paths. The
  refusal asks the agent to settle each edge from the code: which of its two
  symbols calls the other, if either does.

  Args:
    cur: Cursor on state.db.
    inverted: The edges `_inverted` returned.
    batch: Every edge being added, `inverted` included.
  """
  refused = {
      (first["node_id"], after["node_id"]) for _, first, _, after in inverted
  }
  accepted = [
      (first["node_id"], after["node_id"])
      for _, first, _, after in batch
      if (first["node_id"], after["node_id"]) not in refused
  ]
  dependents, recorded = _dependents(cur, accepted)
  closing, following, already, unmarked, unchecked = [], [], [], [], []
  seen: set[tuple[int, int]] = set()
  for dependency, first, dependent, after in inverted:
    pair = (first["node_id"], after["node_id"])
    if pair in seen:
      continue
    seen.add(pair)
    description = (
        f"{dependency!r} (tier {first['declared_tier']}) -> {dependent!r}"
        f" (tier {after['declared_tier']})"
    )
    if len(seen) > MAX_CHECKED_EDGES:
      unchecked.append(description)
    elif pair in recorded:
      already.append(f"{description} (already recorded)")
    elif back := _path(dependents, after["node_id"], first["node_id"]):
      closing.append(
          f"{description} (closes a path: {_path_text(cur, back, recorded)})"
      )
    elif ahead := _path(dependents, first["node_id"], after["node_id"]):
      following.append(
          f"{description} (follows a path: {_path_text(cur, ahead, recorded)})"
      )
    else:
      unmarked.append(description)
  marked = closing + following + already
  described = marked + unmarked + unchecked
  shown = "; ".join(described[:MAX_REPORTED_EDGES])
  if len(described) > MAX_REPORTED_EDGES:
    shown += f"; and {len(described) - MAX_REPORTED_EDGES} more"
    hidden_marked = len(marked) - MAX_REPORTED_EDGES
    if hidden_marked > 0:
      shown += f", {hidden_marked} of them marked"
  message = (
      f"{len(described)} edge(s) run from a higher declared tier to a lower"
      f" one: {shown}."
  )
  if unchecked:
    message += (
        f" The last {len(unchecked)} were not checked for paths: settle the"
        " ones shown, then import the batch again."
    )
  message += (
      " Settle each from the code first: which of its two symbols calls the"
      " other? The dependent (`dependent_symbol`, `--dependent-symbol`) is the"
      " caller, rewritten AFTER; the dependency (`dependency_symbol`,"
      " `--dependency-symbol`) is the callee, rewritten FIRST. If neither calls"
      " the other, the edge is spurious: leave it out."
  )
  if unmarked or unchecked:
    message += (
        " An edge without a mark: if the dependency calls the dependent, swap"
        " its two ends; if the dependent calls the dependency, a declared tier"
        " is wrong."
    )
  if closing:
    message += (
        " An edge marked `closes a path` (the path shown already leads from"
        " its dependent to its dependency): if the dependency calls the"
        " dependent, swap its two ends, and it runs with the path; if the"
        " dependent calls the dependency, it closes a cycle with the path."
    )
  if following:
    message += (
        " An edge marked `follows a path` (the path shown already leads from"
        " its dependency to its dependent): if the dependent calls the"
        " dependency, a declared tier is wrong; if the dependency calls the"
        " dependent, its swap closes a cycle with the path, so check that"
        " cycle before swapping it."
    )
  if already:
    message += (
        " An edge marked `already recorded` contradicts a tier declared after"
        " it was recorded: if the dependent calls the dependency, a declared"
        " tier is wrong; if not, remove it with `remove-edge` and, if the"
        " call runs the other way, add it swapped."
    )
  if closing or following:
    message += (
        " For a cycle, check each edge of its path against the code: remove a"
        " backwards recorded edge (`->`) with `remove-edge`, fix a backwards"
        " edge of this batch (`-(batch)->`) in its file, and fix the declared"
        " tiers; if every edge on the path is right, the symbols on it call"
        " each other: give each the same declared tier, or none. Then add the"
        " edge, in the direction the code calls."
    )
  message += (
      " Fix a declared tier with `declare-tier --symbol='<symbol>'"
      " --tier=<tier>`, or withdraw it with `declare-tier --symbol='<symbol>'"
      " --clear`; that changes nothing else about the symbol. No edge was"
      " recorded."
  )
  return ValueError(message)


def batch_import_edges(
    file_path: str | None, db_path: str | None = None
) -> dict[str, Any]:
  """Batch imports symbol dependency edges from a JSON file or stdin pipe.

  Each entry names the callee/dependency, rewritten first, under one of
  `DEPENDENCY_KEYS`, and the caller/dependent under one of `DEPENDENT_KEYS`.
  An edge with an end that is not a registered symbol, such as a call into a
  library, is skipped and counted. The batch is all or nothing: if any edge
  runs from a higher declared tier to a lower one, none is imported.

  Args:
    file_path: Path to the JSON edge file, or None to read from stdin.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary with `imported_edges` and `skipped_edges` (counts),
    `unknown_symbols` (the first `MAX_REPORTED_SYMBOLS` names the batch named
    that are not registered, sorted) and `unknown_symbol_count` (all of them).

  Raises:
    ValueError: An entry names no dependency or no dependent, or an edge runs
      from a higher declared tier to a lower one.
  """
  if file_path:
    with open(file_path, "r", encoding="utf-8") as f:
      data = json.load(f)
  else:
    data = json.load(sys.stdin)
  named = [
      (edge_end(edge, DEPENDENCY_KEYS), edge_end(edge, DEPENDENT_KEYS))
      for edge in data
  ]
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  resolved: list[tuple[str, sqlite3.Row, str, sqlite3.Row]] = []
  unknown: set[str] = set()
  for dependency, dependent in named:
    dependency_node = _node(cur, dependency)
    dependent_node = _node(cur, dependent)
    if dependency_node is not None and dependent_node is not None:
      resolved.append((dependency, dependency_node, dependent, dependent_node))
    for symbol, node in (
        (dependency, dependency_node),
        (dependent, dependent_node),
    ):
      if node is None:
        unknown.add(symbol)
  inverted = _inverted(resolved)
  if inverted:
    # Release the write lock first: the message reads the whole graph, in one
    # read transaction, which under WAL does not block writers.
    conn.rollback()
    try:
      conn.execute("BEGIN")
      error = _inverted_error(cur, inverted, resolved)
    finally:
      conn.close()
    raise error
  for _, dependency_node, _, dependent_node in resolved:
    cur.execute(
        "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
        (dependency_node["node_id"], dependent_node["node_id"]),
    )
  set_metadata(cur, TOPOLOGY_STALE_KEY, "1")
  conn.commit()
  conn.close()
  return {
      "status": "ok",
      "imported_edges": len(resolved),
      "skipped_edges": len(named) - len(resolved),
      "unknown_symbols": sorted(unknown)[:MAX_REPORTED_SYMBOLS],
      "unknown_symbol_count": len(unknown),
  }


def _edge_nodes(
    cur: sqlite3.Cursor, dependency: str, dependent: str
) -> tuple[sqlite3.Row, sqlite3.Row]:
  """Returns the nodes of an edge's two ends.

  Args:
    cur: Cursor on state.db.
    dependency: The callee/dependency.
    dependent: The caller/dependent.

  Raises:
    ValueError: An end is not a registered symbol.
  """
  dependency_node = _node(cur, dependency)
  dependent_node = _node(cur, dependent)
  if dependency_node is not None and dependent_node is not None:
    return dependency_node, dependent_node
  unknown = [
      repr(symbol)
      for symbol, node in (
          (dependency, dependency_node),
          (dependent, dependent_node),
      )
      if node is None
  ]
  raise ValueError(
      f"Unknown symbol(s) {', '.join(unknown)}; no edge was recorded. Edges"
      " are only needed between symbols this campaign rewrites. If a symbol"
      " is library or external code (a standard library call, a"
      " third-party API), skip the edge. If it is a symbol of the code"
      " being rewritten that nobody has registered yet, register it with"
      " `register-symbol --status=unmapped` so an explorer maps it, then add"
      " the edge again."
  )


def add_edge(
    *, dependency: str, dependent: str, db_path: str | None = None
) -> dict[str, Any]:
  """Records that `dependent` depends on `dependency`.

  Args:
    dependency: The callee/dependency, rewritten first.
    dependent: The caller/dependent, rewritten after `dependency`.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary naming the edge.

  Raises:
    ValueError: An end is not a registered symbol, or the edge runs from a
      higher declared tier to a lower one.
  """
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  try:
    dependency_node, dependent_node = _edge_nodes(cur, dependency, dependent)
  except ValueError:
    conn.rollback()
    conn.close()
    raise
  edge = [(dependency, dependency_node, dependent, dependent_node)]
  inverted = _inverted(edge)
  if inverted:
    # Release the write lock first: the message reads the whole graph, in one
    # read transaction, which under WAL does not block writers.
    conn.rollback()
    try:
      conn.execute("BEGIN")
      error = _inverted_error(cur, inverted, edge)
    finally:
      conn.close()
    raise error
  cur.execute(
      "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
      (dependency_node["node_id"], dependent_node["node_id"]),
  )
  set_metadata(cur, TOPOLOGY_STALE_KEY, "1")
  conn.commit()
  conn.close()
  return {
      "status": "ok",
      "dependency_symbol": dependency,
      "dependent_symbol": dependent,
  }


def remove_edge(
    *, dependency: str, dependent: str, db_path: str | None = None
) -> dict[str, Any]:
  """Deletes the recorded edge from `dependency` to `dependent`.

  It is for an edge recorded the wrong way round; add the right one after.

  Args:
    dependency: The edge's recorded callee/dependency.
    dependent: The edge's recorded caller/dependent.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary naming the removed edge.

  Raises:
    ValueError: An end is not a registered symbol, or no such edge is recorded.
  """
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  try:
    dependency_node = _node(cur, dependency)
    dependent_node = _node(cur, dependent)
    if dependency_node is None or dependent_node is None:
      unknown = ", ".join(
          repr(symbol)
          for symbol, node in (
              (dependency, dependency_node),
              (dependent, dependent_node),
          )
          if node is None
      )
      raise ValueError(
          f"Unknown symbol(s) {unknown}: nothing was removed. Name both ends"
          " exactly as the refusal or warning shows them, each in single"
          " quotes."
      )
    cur.execute(
        "DELETE FROM edges WHERE parent_id = ? AND child_id = ?",
        (dependency_node["node_id"], dependent_node["node_id"]),
    )
    if not cur.rowcount:
      raise ValueError(
          f"No edge {dependency!r} -> {dependent!r} is recorded: nothing was"
          " removed. Name the recorded dependency first, as the refusal or"
          " warning shows it."
      )
  except ValueError:
    conn.rollback()
    conn.close()
    raise
  set_metadata(cur, TOPOLOGY_STALE_KEY, "1")
  conn.commit()
  conn.close()
  return {
      "status": "removed",
      "dependency_symbol": dependency,
      "dependent_symbol": dependent,
  }


def _contradicted_edges_warning(
    cur: sqlite3.Cursor, symbols: list[str]
) -> str | None:
  """Describes recorded edges at `symbols` that now run against declared tiers.

  Args:
    cur: Cursor on state.db, after the declarations changed.
    symbols: Symbols whose declared tier may have changed.

  Returns:
    A warning naming up to `MAX_REPORTED_EDGES` such edges and both possible
    causes, or None if there are none.
  """
  found: dict[tuple[str, str], tuple[int, int]] = {}
  unique = sorted(set(symbols))
  # In chunks: two variables per symbol, and SQLite caps the variables of one
  # query.
  for i in range(0, len(unique), SQL_CHUNK_SIZE):
    chunk = unique[i : i + SQL_CHUNK_SIZE]
    marks = ",".join("?" for _ in chunk)
    cur.execute(
        f"""SELECT d.source_symbol AS dependency, d.declared_tier AS first,
                   n.source_symbol AS dependent, n.declared_tier AS after
            FROM edges e
            JOIN nodes d ON e.parent_id = d.node_id
            JOIN nodes n ON e.child_id = n.node_id
            WHERE (d.source_symbol IN ({marks})
                   OR n.source_symbol IN ({marks}))
              AND d.declared_tier > n.declared_tier""",
        (*chunk, *chunk),
    )
    for r in cur.fetchall():
      found[(str(r["dependency"]), str(r["dependent"]))] = (
          int(r["first"]),
          int(r["after"]),
      )
  if not found:
    return None
  contradicted = [
      f"{dependency!r} (tier {first}) -> {dependent!r} (tier {after})"
      for (dependency, dependent), (first, after) in sorted(found.items())
  ]
  shown = "; ".join(contradicted[:MAX_REPORTED_EDGES])
  if len(contradicted) > MAX_REPORTED_EDGES:
    shown += f"; and {len(contradicted) - MAX_REPORTED_EDGES} more"
  return (
      f"{len(contradicted)} recorded edge(s) now run from a higher declared"
      f" tier to a lower one: {shown}. Either a declared tier is wrong (fix"
      " it with `declare-tier`), or the recorded edge is backwards: check the"
      " code, then remove it with `remove-edge` and add it the right way"
      " round."
  )


def declare_tier(
    *, symbol: str, tier: int | None, db_path: str | None = None
) -> dict[str, Any]:
  """Sets or withdraws the declared tier of a registered symbol.

  Unlike `register-symbol`, it changes nothing else: not the status, target,
  verification command or stored tier.

  Args:
    symbol: A registered symbol.
    tier: Its declared tier, or None to withdraw the one it has.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary naming the symbol and its declared tier.

  Raises:
    ValueError: `symbol` is not registered.
  """
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  cur.execute(
      "UPDATE nodes SET declared_tier = ? WHERE source_symbol = ?",
      (tier, symbol),
  )
  if cur.rowcount == 0:
    conn.rollback()
    conn.close()
    raise ValueError(f"Unknown symbol {symbol!r}: nothing was changed.")
  warning = _contradicted_edges_warning(cur, [symbol])
  conn.commit()
  conn.close()
  result: dict[str, Any] = {
      "status": "ok",
      "symbol": symbol,
      "declared_tier": tier,
  }
  if warning:
    result["warning"] = warning
  return result


def _symbol_row(cur: sqlite3.Cursor, symbol_id: int) -> sqlite3.Row:
  """Returns the `isomorphism_map` row `symbol_id` names.

  Args:
    cur: Cursor on state.db.
    symbol_id: The row's `symbol_id`.

  Raises:
    ValueError: No row has that ID.
  """
  cur.execute("SELECT * FROM isomorphism_map WHERE symbol_id = ?", (symbol_id,))
  row = cur.fetchone()
  if row is None:
    raise ValueError(f"Unknown symbol ID {symbol_id}: nothing was changed.")
  return row


def rename_symbol(
    *,
    symbol_id: int,
    symbol: str | None = None,
    source_file: str | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Renames a registered symbol, or moves it to another source file, by ID.

  It is for a row registered before registration refused a symbol or source
  file that breaks a line, which no command can name. The node keeps its ID,
  edges and status, and the row its mapping status.

  Args:
    symbol_id: The row's `symbol_id`, as `next` lists it.
    symbol: Its new name, or None to keep the name.
    source_file: Its new source file, or None to keep the file.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary naming the row and its symbol and source file.

  Raises:
    ValueError: No row has `symbol_id`, a new value breaks a line, or another
      row already has the new name.
  """
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  try:
    row = _symbol_row(cur, symbol_id)
    old_symbol = str(row["source_symbol"])
    new_symbol = old_symbol if symbol is None else symbol
    new_file = str(row["source_file"]) if source_file is None else source_file
    if (new_symbol, new_file) == (old_symbol, str(row["source_file"])):
      raise ValueError(
          f"Symbol ID {symbol_id} already has that symbol and source file:"
          " nothing was changed. Pass `--symbol` or `--source-file` with the"
          " new value."
      )
    check_symbol_entry(new_symbol, new_file)
    if new_symbol != old_symbol:
      cur.execute(
          "SELECT symbol_id FROM isomorphism_map WHERE source_symbol = ?",
          (new_symbol,),
      )
      taken = cur.fetchone()
      retired = taken is not None and _node(cur, new_symbol) is None
      if taken is not None and " ".join(new_symbol.split()) != " ".join(
          old_symbol.split()
      ):
        # `retire-symbol` would refuse to move this row's edges to a row of
        # another symbol, so there is nothing to merge into.
        raise ValueError(
            f"Symbol {new_symbol!r} is already registered (symbol ID"
            f" {taken['symbol_id']}{', since retired' if retired else ''}),"
            f" and it is not {old_symbol!r} with its whitespace collapsed:"
            " nothing was changed. Choose another name."
        )
      if taken is not None:
        taken_id = int(taken["symbol_id"])
        prefix = _cli_prefix(resolve_db_path(db_path, create_dirs=False))
        retire = _code_span(
            f"{prefix} retire-symbol --symbol-id={symbol_id}"
            f" --into-symbol-id={taken_id}"
        )
        if retired:
          register = _code_span(
              f"{prefix} register-symbol --symbol={shlex.quote(new_symbol)}"
              f" --source-file={shlex.quote(new_file)}"
              f" --line-start={int(row['source_line_start'])}"
              f" --line-end={int(row['source_line_end'])} --status=unmapped"
          )
          raise ValueError(
              f"Symbol {new_symbol!r} is already registered (symbol ID"
              f" {taken_id}) but was retired, so no row builds it:"
              f" nothing was changed. Run {register}, which gives that row a"
              " node again and leaves it for an explorer to map; then retire"
              f" this one into it, moving its edges, with {retire}."
          )
        raise ValueError(
            f"Symbol {new_symbol!r} is already registered (symbol ID"
            f" {taken_id}), so that row maps it: nothing was"
            " changed. Retire this one and move its edges to that row with"
            f" {retire}."
        )
  except ValueError:
    conn.rollback()
    conn.close()
    raise
  cur.execute(
      """UPDATE isomorphism_map
         SET source_symbol = ?, source_file = ?,
             target_symbol = CASE WHEN target_symbol = ? THEN ?
                                  ELSE target_symbol END
         WHERE symbol_id = ?""",
      (new_symbol, new_file, old_symbol, new_symbol, symbol_id),
  )
  cur.execute(
      "UPDATE nodes SET source_symbol = ?, source_file = ? WHERE"
      " source_symbol = ?",
      (new_symbol, new_file, old_symbol),
  )
  conn.commit()
  conn.close()
  return {
      "status": "renamed",
      "symbol_id": symbol_id,
      "source_symbol": new_symbol,
      "source_file": new_file,
  }


def retire_symbol(
    *,
    symbol_id: int,
    into_symbol_id: int | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Marks a symbol `not_applicable` by ID and deletes its node.

  It is for a row that another row already maps, such as a multi-line name an
  older CLI registered beside the same name on one line. Its edges move to the
  node of `into_symbol_id`; without one they are deleted with the node.

  Args:
    symbol_id: The row's `symbol_id`, as `next` lists it.
    into_symbol_id: The `symbol_id` of the row that maps the same symbol, which
      takes over the retired node's edges, or None to delete them.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary naming the row, the edges moved to the surviving node
    and the edges deleted.

  Raises:
    ValueError: No row has `symbol_id` or `into_symbol_id`, the two are the
      same, or the retired node is past `PENDING`.
  """
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  node: sqlite3.Row | None = None
  into: sqlite3.Row | None = None
  into_symbol = ""
  try:
    row = _symbol_row(cur, symbol_id)
    symbol = str(row["source_symbol"])
    node = _node(cur, symbol)
    if into_symbol_id is not None:
      if into_symbol_id == symbol_id:
        raise ValueError(
            "`--into-symbol-id` names the row being retired: nothing was"
            " changed."
        )
      into_row = _symbol_row(cur, into_symbol_id)
      into_symbol = str(into_row["source_symbol"])
      into = _node(cur, into_symbol)
      if into is None:
        raise ValueError(
            f"Symbol ID {into_symbol_id} has no node (it was retired), so it"
            " cannot take the edges: nothing was changed. Name the row that"
            " builds the symbol."
        )
      if " ".join(str(into_row["source_symbol"]).split()) != " ".join(
          symbol.split()
      ):
        raise ValueError(
            f"Symbol ID {into_symbol_id} maps"
            f" {str(into_row['source_symbol'])!r}, not {symbol!r} with its"
            " whitespace collapsed: nothing was changed. `--into-symbol-id`"
            " names the row that maps the same symbol."
        )
    if node is not None:
      cur.execute(
          "SELECT status FROM nodes WHERE node_id = ?", (node["node_id"],)
      )
      status = str(cur.fetchone()["status"])
      if status != "PENDING":
        raise ValueError(
            f"Symbol ID {symbol_id}'s node is {status}, so its rewrite has"
            " started: nothing was changed."
        )
  except ValueError:
    conn.rollback()
    conn.close()
    raise
  moved: list[dict[str, str]] = []
  removed: list[dict[str, str]] = []
  if node is not None:
    old_id = int(node["node_id"])
    cur.execute(
        """SELECT e.parent_id, e.child_id,
                  d.source_symbol AS dependency, n.source_symbol AS dependent
           FROM edges e
           JOIN nodes d ON e.parent_id = d.node_id
           JOIN nodes n ON e.child_id = n.node_id
           WHERE e.parent_id = ? OR e.child_id = ?
           ORDER BY d.source_symbol, n.source_symbol""",
        (old_id, old_id),
    )
    edges = cur.fetchall()
    cur.execute(
        "DELETE FROM edges WHERE parent_id = ? OR child_id = ?",
        (old_id, old_id),
    )
    for edge in edges:
      described = {
          "dependency_symbol": str(edge["dependency"]),
          "dependent_symbol": str(edge["dependent"]),
      }
      if into is None:
        removed.append(described)
        continue
      new_id = int(into["node_id"])
      parent = new_id if int(edge["parent_id"]) == old_id else edge["parent_id"]
      child = new_id if int(edge["child_id"]) == old_id else edge["child_id"]
      if parent == child:
        # The two rows called each other; one symbol does not call itself.
        removed.append(described)
        continue
      cur.execute(
          "INSERT OR IGNORE INTO edges (parent_id, child_id) VALUES (?, ?)",
          (parent, child),
      )
      moved.append(described)
    cur.execute("DELETE FROM nodes WHERE node_id = ?", (old_id,))
    set_metadata(cur, TOPOLOGY_STALE_KEY, "1")
  cur.execute(
      "UPDATE isomorphism_map SET isomorphism_status = 'not_applicable'"
      " WHERE symbol_id = ?",
      (symbol_id,),
  )
  contradicted = (
      _contradicted_edges_warning(cur, [into_symbol])
      if moved and into is not None
      else None
  )
  conn.commit()
  conn.close()
  result: dict[str, Any] = {
      "status": "retired",
      "symbol_id": symbol_id,
      "source_symbol": symbol,
      "moved_edges": moved,
      "removed_edges": removed,
  }
  if into is not None:
    result["into_symbol"] = into_symbol
  if contradicted:
    result["warning"] = contradicted
  if removed and into is None:
    result["warning"] = (
        f"{len(removed)} edge(s) were deleted with the node; pass"
        " `--into-symbol-id` to move them instead, or add each of"
        " `removed_edges` again under the surviving name."
    )
  return result


def compute_topology(db_path: str | None = None) -> dict[str, Any]:
  """Runs Tarjan's SCC algorithm to detect cycles and assign bottom-up tiers."""
  conn = get_db(db_path)
  begin_immediate(conn)
  try:
    result = _compute_topology(conn.cursor())
    conn.commit()
  finally:
    conn.close()
  return result


def _compute_topology(cur: sqlite3.Cursor) -> dict[str, Any]:
  """`compute_topology` inside the caller's write transaction.

  Args:
    cur: Cursor inside a write transaction, which the caller commits.

  Returns:
    The topology summary `compute-topology` prints.
  """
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

  # Tarjan's SCC algorithm, iterative: a single deep dependency chain would
  # otherwise recurse once per node, past both the Python and the C recursion
  # limits. It emits each SCC after every SCC reachable from it, so in reverse
  # emission order every SCC comes after the SCCs it depends on.
  index = 0
  indices: dict[int, int] = {}
  lowlink: dict[int, int] = {}
  stack: list[int] = []
  on_stack: set[int] = set()
  sccs: list[list[int]] = []

  def visit(u: int) -> None:
    nonlocal index
    indices[u] = lowlink[u] = index
    index += 1
    stack.append(u)
    on_stack.add(u)

  for root in nodes:
    if root in indices:
      continue
    visit(root)
    work = [(root, 0)]
    while work:
      u, i = work[-1]
      if i < len(adj[u]):
        work[-1] = (u, i + 1)
        v = adj[u][i]
        if v not in indices:
          visit(v)
          work.append((v, 0))
        elif v in on_stack:
          lowlink[u] = min(lowlink[u], indices[v])
        continue
      work.pop()
      if work:
        caller = work[-1][0]
        lowlink[caller] = min(lowlink[caller], lowlink[u])
      if lowlink[u] == indices[u]:
        scc = []
        while True:
          w = stack.pop()
          on_stack.remove(w)
          scc.append(w)
          if w == u:
            break
        sccs.append(scc)

  node_to_scc: dict[int, int] = {}
  for scc_id, scc in enumerate(sccs):
    for n in scc:
      node_to_scc[n] = scc_id

  # Longest path from a source SCC, one pass in dependency order.
  scc_tiers: dict[int, int] = {}
  for scc_id in reversed(range(len(sccs))):
    tier = 0
    for n in sccs[scc_id]:
      for p in parents[n]:
        if node_to_scc[p] != scc_id:
          tier = max(tier, scc_tiers[node_to_scc[p]] + 1)
    scc_tiers[scc_id] = tier

  tiers: dict[int, int] = {}
  for n in nodes:
    tiers[n] = scc_tiers[node_to_scc[n]]
    cur.execute(
        "UPDATE nodes SET tier = ?, scc_id = ? WHERE node_id = ?",
        (tiers[n], node_to_scc[n] + 1, n),
    )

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

  set_metadata(cur, TOPOLOGY_STALE_KEY, "0")
  return {
      "status": "topology_computed",
      "total_nodes": len(nodes),
      "total_sccs": len(sccs),
      "cyclic_sccs": len(cyclic_scc_groups),
      "cyclic_scc_groups": cyclic_scc_groups,
      "max_tier": max(tiers.values()) if tiers else 0,
  }


def _breaks_lines(text: str) -> bool:
  """Returns whether `text` holds a character that can break or forge a line.

  That is a C0 control (TAB included), DEL, NEL (U+0085), or U+2028/U+2029.
  Quoting alone does not stop a newline from starting a line that reads like
  this tool's own output.

  Args:
    text: The value to check.
  """
  return any(
      ord(ch) < 0x20 or ord(ch) in (0x7F, 0x85, 0x2028, 0x2029) for ch in text
  )


def shell_word(text: str, what: str = "path") -> str:
  """Returns `text` quoted so a POSIX shell reads it as one literal word.

  Args:
    text: A value the dispatch prompts put into commands for agents to run.
    what: What `text` is, for the refusal.

  Raises:
    ValueError: `text` contains a character `_breaks_lines` rejects.
  """
  if _breaks_lines(text):
    raise ValueError(
        f"Refusing {what} {text!r}: it contains a control or line-breaking"
        " character."
    )
  return shlex.quote(text)


def _cli_prefix(db_path: str) -> str:
  """Returns the command the dispatch prompts run this CLI with.

  Uses ``FRACTAL_REWRITE_CLI_CMD`` when set or the bare console script name
  when invoked via the installed ``fractal_rewrite_cli`` entry point, so
  external workers call the PATH-registered wrapper rather than a path inside
  an isolated virtualenv. Falls back to ``python3 <script>`` otherwise.

  Args:
    db_path: Resolved state.db path.

  Raises:
    ValueError: The script, env override, or state.db path holds a character
      `shell_word` refuses; the message says how to pick another.
  """
  try:
    db_word = shell_word(db_path, "state.db path")
  except ValueError as e:
    raise ValueError(f"{e} {DB_PATH_REMEDY}") from e
  override = os.environ.get("FRACTAL_REWRITE_CLI_CMD", "").strip()
  if override:
    override_word = shell_word(override, "FRACTAL_REWRITE_CLI_CMD")
    return f"{override_word} --db-path={db_word}"
  argv0_name = os.path.basename(sys.argv[0]) if sys.argv else ""
  if argv0_name in ("fractal_rewrite_cli", "fractal_rewrite_cli.exe"):
    return f"fractal_rewrite_cli --db-path={db_word}"
  script_path = os.path.abspath(__file__)
  try:
    script_word = shell_word(script_path, "script path")
  except ValueError as e:
    raise ValueError(f"{e} {SCRIPT_PATH_REMEDY}") from e
  return f"python3 {script_word} --db-path={db_word}"


def dispatch_next(
    limit: int,
    typenames: dict[str, str] | None = None,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Polymorphic dispatcher generating Teamwork worker payloads.

  Args:
    limit: Most subagents to dispatch, at least 1; a wave never exceeds it. In
      Stage 3 a cycle's PENDING members go out together when they fit in the
      room left, and wait for a later wave when they do not. Only a cycle whose
      PENDING members outnumber `limit` goes out in parts: it starts in a wave
      in which no other builder was taken. A started cycle (members past
      PENDING, others PENDING) gets room for its PENDING members ahead of
      reviewers, up to `limit`. Other prompts name the target files of the
      cycles being written.
    typenames: TypeNames overriding `DEFAULT_TYPENAMES`, by role.
    db_path: Optional override path to the SQLite state database.

  Returns:
    The active stage, the subagents to dispatch and any blockers, unusable
    rows or recomputed topology.

  Raises:
    ValueError: The script or state.db path holds a character `shell_word`
      refuses; no directory is created for it.
  """
  # Check the path before anything creates its directories.
  resolved_db = resolve_db_path(db_path, create_dirs=False)
  cli_prefix = _cli_prefix(resolved_db)

  tn = dict(DEFAULT_TYPENAMES)
  if typenames:
    tn.update(typenames)

  conn = get_db(resolved_db)
  try:
    return _dispatch_next(conn, limit, tn, cli_prefix)
  except BaseException:
    conn.rollback()
    conn.close()
    raise


def _fenced(text: str) -> str:
  """Returns `text` as a fenced Markdown block, whatever backticks it holds."""
  longest = max((len(run) for run in re.findall(r"`{3,}", text)), default=2)
  fence = "`" * (longest + 1)
  return f"{fence}\n{text}\n{fence}"


def _code_span(text: str) -> str:
  """Returns `text` as a Markdown inline-code span, whatever backticks it holds."""
  longest = max((len(run) for run in re.findall(r"`+", text)), default=0)
  fence = "`" * (longest + 1)
  pad = " " if text.startswith("`") or text.endswith("`") else ""
  return f"{fence}{pad}{text}{pad}{fence}"


def _unusable_row(
    row: sqlite3.Row, error: str, cli_prefix: str
) -> dict[str, Any]:
  """Describes an unmapped row no command can carry, and how to clear it.

  Args:
    row: The `isomorphism_map` row.
    error: Why `shell_word` refused it.
    cli_prefix: The CLI invocation the dispatch prompts use.

  Returns:
    The row's `symbol_id`, symbol, error and the command that clears it.
  """
  symbol_id = int(row["symbol_id"])
  symbol = str(row["source_symbol"])
  rename = f"{cli_prefix} rename-symbol --symbol-id={symbol_id}"
  if _breaks_lines(symbol):
    collapsed = " ".join(symbol.split())
    if collapsed and not _breaks_lines(collapsed):
      rename += f" --symbol={shlex.quote(collapsed)}"
    else:
      rename += " --symbol='<symbol on one line>'"
  if _breaks_lines(str(row["source_file"])):
    rename += " --source-file='<source_file>'"
  retire = (
      f"{cli_prefix} retire-symbol --symbol-id={symbol_id}"
      " --into-symbol-id=<its symbol ID>"
  )
  remedy = (
      f"Run {_code_span(rename)}, filling any `'<...>'` placeholder inside its"
      " single quotes; the row stays unmapped, so the next wave maps it, and"
      " its node keeps its edges. If `rename-symbol` says the name is already"
      " registered and that row maps it, retire this one, moving its edges to"
      f" that row, with {_code_span(retire)}. If it says that row was retired,"
      " run the two commands its message prints, in order. If it says to"
      " choose another name, the name belongs to another symbol: run the"
      " rename again with another `--symbol`."
  )
  return {
      "symbol_id": symbol_id,
      "source_symbol": symbol,
      "error": error,
      "remedy": remedy,
  }


def _peers_block(
    cur: sqlite3.Cursor,
    node: sqlite3.Row,
    dispatched: set[int],
    cli_prefix: str,
    *,
    reviewer: bool,
) -> str:
  """Names the cycle peers a Stage 3 node's symbol calls, for its prompt.

  Only the peers it calls, up to `MAX_LISTED_PEERS`: those are the ones its
  rewrite refers to, and a prompt per member listing every member would grow
  with the square of the cycle. The block gives the `cycle-peers` command,
  which lists the other members of the cycle with their target names and
  states.

  Args:
    cur: Cursor on state.db.
    node: The node being dispatched.
    dispatched: IDs of the nodes this wave dispatches builders for.
    cli_prefix: The CLI invocation the dispatch prompts use.
    reviewer: Whether the prompt is a reviewer's, which this dispatches only
      once every peer is written.

  Returns:
    The block, or "" if the symbol calls no other member of its cycle.
  """
  cur.execute(
      """SELECT m.node_id, m.source_symbol, m.target_file, m.status,
                COALESCE(i.target_symbol, m.source_symbol) AS target_symbol
         FROM edges e
         JOIN nodes m ON e.parent_id = m.node_id
         LEFT JOIN isomorphism_map i ON i.source_symbol = m.source_symbol
         WHERE e.child_id = ? AND m.scc_id = ? AND m.node_id != ?
         ORDER BY m.source_symbol ASC""",
      (node["node_id"], node["scc_id"], node["node_id"]),
  )
  peers = cur.fetchall()
  if not peers:
    return ""
  cur.execute("SELECT COUNT(*) FROM nodes WHERE scc_id = ?", (node["scc_id"],))
  members = int(cur.fetchone()[0])

  def state(peer: sqlite3.Row) -> str:
    if str(peer["status"]) in WRITTEN_NODE_STATUSES:
      return "written"
    if int(peer["node_id"]) in dispatched:
      return "its builder starts in this wave"
    if str(peer["status"]) == "IN_PROGRESS":
      return "its builder is still at work"
    if str(peer["status"]) == "FAILED":
      return "its build failed; the orchestrator decides what next"
    return "not written yet; a later wave builds it"

  lines = [
      f"   - {_code_span(str(p['source_symbol']))} ->"
      f" {_code_span(str(p['target_symbol']))} in"
      f" {_code_span(str(p['target_file']))} ({state(p)})"
      for p in peers[:MAX_LISTED_PEERS]
  ]
  if len(peers) > MAX_LISTED_PEERS:
    lines.append(
        f"   - and {len(peers) - MAX_LISTED_PEERS} more, which `cycle-peers`"
        " lists"
    )
  intro = (
      f"\n- **Cycle peers**: this symbol is one of {members} that call each"
      " other, all in this tier, each rewritten by a builder of its own."
  )
  if reviewer:
    intro += (
        " Every one of them is written. Review only this symbol; the peers it"
        " calls are below, under their target names.\n"
    )
  else:
    intro += (
        " Write only your own symbol, and do not write a peer yourself. Refer"
        " to each peer it calls by the target name below, even one that is not"
        " written yet.\n"
    )
  lookup = f"{cli_prefix} cycle-peers --node-id={node['node_id']}"
  return (
      intro
      + "\n".join(lines)
      + "\n   The other members of the cycle, with their target names and"
      f" whether each is written: {_code_span(lookup)}; only those not written"
      f" yet: {_code_span(lookup + ' --unwritten')}. It lists up to"
      f" {MAX_CYCLE_PEERS_SHOWN} (`--max=<n>` for more); add"
      " `--symbol='<source symbol>'` to look up one member by its source"
      " name.\n"
  )


def cycle_peers(
    node_id: int,
    *,
    unwritten_only: bool = False,
    symbol: str | None = None,
    limit: int = MAX_CYCLE_PEERS_SHOWN,
    db_path: str | None = None,
) -> dict[str, Any]:
  """Lists the other members of a Stage 3 node's cycle, for its prompts.

  Args:
    node_id: The node.
    unwritten_only: Whether to list only the members not written yet.
    symbol: A source symbol to look up, or None for all of them.
    limit: Most members to list; `peer_count` counts them all.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary with the cycle's `member_count`, the `peer_count` of
    other members matching, and up to `limit` of them, each with its symbol,
    target symbol and file, status and whether it is written; no members for
    a node in no cycle.

  Raises:
    ValueError: No node has `node_id`.
  """
  written = ", ".join(f"'{st}'" for st in WRITTEN_NODE_STATUSES)
  conn = get_db(db_path)
  try:
    # One read transaction: a `next` that recomputes the topology meanwhile
    # renumbers the groups.
    conn.execute("BEGIN")
    cur = conn.cursor()
    cur.execute("SELECT scc_id FROM nodes WHERE node_id = ?", (node_id,))
    row = cur.fetchone()
    if row is None:
      raise ValueError(f"Unknown node {node_id}: nothing to list.")
    where = "m.scc_id = ? AND m.node_id != ?"
    params: list[Any] = [row["scc_id"], node_id]
    if unwritten_only:
      where += f" AND m.status NOT IN ({written})"
    if symbol is not None:
      where += " AND m.source_symbol = ?"
      params.append(symbol)
    cur.execute(f"SELECT COUNT(*) FROM nodes m WHERE {where}", params)
    count = int(cur.fetchone()[0])
    cur.execute(
        f"""SELECT m.node_id, m.source_symbol, m.target_file, m.status,
                   COALESCE(i.target_symbol, m.source_symbol) AS target_symbol
            FROM nodes m
            LEFT JOIN isomorphism_map i ON i.source_symbol = m.source_symbol
            WHERE {where}
            ORDER BY m.source_symbol ASC LIMIT ?""",
        [*params, limit],
    )
    peers = [
        {**dict(r), "written": str(r["status"]) in WRITTEN_NODE_STATUSES}
        for r in cur.fetchall()
    ]
    cur.execute("SELECT COUNT(*) FROM nodes WHERE scc_id = ?", (row["scc_id"],))
    members = int(cur.fetchone()[0])
    conn.rollback()
  finally:
    conn.close()
  return {
      "status": "ok",
      "node_id": node_id,
      "member_count": members,
      "peer_count": count,
      "peers": peers,
  }


def _open_cycles(cur: sqlite3.Cursor) -> dict[int, list[str]]:
  """Finds the cycles being written, and their target files.

  Such a cycle has a member past PENDING and a member not written yet, so
  until all its members are written the target may fail to build in their
  code, through no fault of the symbols around it. Called after a wave's
  claims are made, it includes the cycles that wave starts.

  Args:
    cur: Cursor on state.db.

  Returns:
    The target files of each such cycle, by SCC group, in group order.
  """
  unwritten = ", ".join(
      f"'{st}'" for st in ("PENDING", "IN_PROGRESS", "FAILED")
  )
  cur.execute(f"""SELECT scc_id FROM nodes
         WHERE scc_id IN (SELECT scc_id FROM nodes WHERE status != 'PENDING')
           AND scc_id IN (SELECT scc_id FROM nodes WHERE status IN ({unwritten}))
         GROUP BY scc_id HAVING COUNT(*) > 1
         ORDER BY scc_id""")
  groups = [int(r["scc_id"]) for r in cur.fetchall()]
  files: dict[int, list[str]] = {}
  for group in groups:
    cur.execute(
        "SELECT DISTINCT target_file FROM nodes WHERE scc_id = ?"
        " ORDER BY target_file",
        (group,),
    )
    files[group] = [str(r["target_file"]) for r in cur.fetchall()]
  return files


def _open_cycles_note(open_cycles: dict[int, list[str]], own_group: int) -> str:
  """Names, for a Stage 3 prompt, the cycles being written other than its own.

  Args:
    open_cycles: What `_open_cycles` returned.
    own_group: The SCC group of the node the prompt is for.

  Returns:
    The note, or "" if no other cycle is being written.
  """
  others = [g for g in open_cycles if g != own_group]
  if not others:
    return ""
  shown = others[:MAX_LISTED_OPEN_CYCLES]
  files = sorted(set().union(*(open_cycles[g] for g in shown)))
  # A file name that breaks a line could forge a line of the prompt.
  printable = [f for f in files if not _breaks_lines(f)]
  listed = ", ".join(_code_span(f) for f in printable[:MAX_LISTED_OPEN_FILES])
  hidden = len(files) - min(len(printable), MAX_LISTED_OPEN_FILES)
  if hidden:
    listed += f" and {hidden} more"
  if len(others) > len(shown):
    listed += f" (and the files of {len(others) - len(shown)} more cycles)"
  return (
      f"\n- **Cycles being written**: {len(others)} other cycle(s) of symbols"
      " that call each other have members not written yet, so until they are"
      " all written the build may fail in their code, in these target files:"
      f" {listed}. A failure only in their code is not this symbol's; any"
      " other failure in this symbol's own code is.\n"
  )


def _choose_builders(
    groups: dict[int, list[sqlite3.Row]],
    started: set[int],
    limit: int,
    room: int,
) -> list[int]:
  """Picks the SCC groups whose PENDING members get builders this wave.

  Whole cycles at a time: a group goes out when its PENDING members fit in
  the room left, and waits for a later wave when they do not. A started cycle
  (members past PENDING, others still PENDING) comes first, and takes the room
  left whatever its size, since it breaks the build for others until it is
  written. A cycle whose PENDING members outnumber `limit`, which no wave could
  hold, starts only in a wave in which no other group was taken, its first
  members filling the room.

  Args:
    groups: The unblocked PENDING nodes, by SCC group, in dispatch order.
    started: The groups that are started cycles.
    limit: The wave's `--limit`.
    room: Builders this wave can still take.

  Returns:
    The chosen groups, in order; the last may get only some of its members.
  """
  order = [g for g in groups if g in started] + [
      g for g in groups if g not in started
  ]
  chosen: list[int] = []
  taken = 0
  for group in order:
    left = room - taken
    if left <= 0:
      break
    size = len(groups[group])
    if size <= left or group in started or (not chosen and size > limit):
      chosen.append(group)
      taken += min(size, left)
  return chosen


def _dispatch_next(
    conn: sqlite3.Connection,
    limit: int,
    tn: dict[str, str],
    cli_prefix: str,
) -> dict[str, Any]:
  """`dispatch_next` on an open connection, which this commits and closes."""
  begin_immediate(conn)
  cur = conn.cursor()
  cur.execute(
      "SELECT stage_id, stage_name FROM stages WHERE status = 'IN_PROGRESS'"
      " ORDER BY stage_id ASC LIMIT 1"
  )
  stage_row = cur.fetchone()
  if not stage_row:
    conn.commit()
    conn.close()
    return {"status": "all_stages_complete"}

  stage_id = int(stage_row["stage_id"])
  stage_name = str(stage_row["stage_name"])
  domain_prompt = get_metadata(cur, "domain_prompt", DEFAULT_DOMAIN_PROMPT)
  if domain_prompt and not domain_prompt.endswith("\n"):
    domain_prompt += "\n"

  cur.execute(
      "SELECT module_path, rule_summary, source_reference FROM invariants"
      " ORDER BY invariant_id ASC"
  )
  invariants_rows = cur.fetchall()
  invariants_block = ""
  if invariants_rows:
    lines = [
        f"   - [{_code_span(str(r['module_path']))}]"
        f" ({_code_span(str(r['source_reference']))}): {r['rule_summary']}"
        for r in invariants_rows
    ]
    invariants_block = (
        "\n- **Recorded Domain Invariants (Must Enforce)**:\n"
        + "\n".join(lines)
        + "\n"
    )

  subagents: list[dict[str, str]] = []
  unusable_rows: list[dict[str, Any]] = []
  topology: dict[str, Any] | None = None

  if stage_id == 1:
    # TODO: Mark the symbols a wave dispatches, so a `next`
    # called while explorers are still out does not dispatch them again.
    cur.execute(
        "SELECT * FROM isomorphism_map WHERE isomorphism_status = 'unmapped'"
        " ORDER BY symbol_id"
    )
    for row in cur:
      if len(subagents) >= limit:
        break
      try:
        symbol_word = shell_word(str(row["source_symbol"]), "symbol")
        source_file_word = shell_word(str(row["source_file"]), "source file")
      except ValueError as e:
        # Registered before registration refused such text; the rest of the
        # wave still goes out.
        unusable_rows.append(_unusable_row(row, str(e), cli_prefix))
        continue
      register_cmd = (
          f"{cli_prefix} register-symbol --symbol={symbol_word}"
          f" --source-file={source_file_word}"
          f" --line-start={row['source_line_start']}"
          f" --line-end={row['source_line_end']}"
          " --target-file='<target_file>'"
          " --target-symbol='<target_symbol>' --status=mapped"
      )
      edge_cmd = (
          f"{cli_prefix} add-edge --dependency-symbol='<callee/dependency>'"
          f" --dependent-symbol={symbol_word}"
      )
      subagents.append({
          "TypeName": tn["explorer"],
          "Role": "Static Analysis & Isomorphism Mapper",
          "Prompt": (
              "### MANDATE: Map Symbol Isomorphism for"
              f" {_code_span(str(row['source_symbol']))}\n1. Inspect legacy"
              f" source {_code_span(str(row['source_file']))} lines"
              f" {row['source_line_start']}-{row['source_line_end']}.\n2."
              " Identify the target file and target symbol name in the new"
              " architecture.\n3. Register the mapped symbol via CLI:\n  "
              f" {_code_span(register_cmd)}\n   (Valid `--status` values:"
              " `mapped`, `consolidated`, `verified`, `not_applicable`,"
              " `synthetic`.) Fill each `'<...>'` placeholder inside its"
              " single quotes, so the shell passes `$`, backticks and spaces"
              " through unchanged (a Java name like"
              " `com.foo.Outer$Inner.run()` stays whole); write a single quote"
              " inside one as `'\\''`.\n4. Register dependency edges"
              " discovered in this symbol (`--dependency-symbol` is the"
              " callee/dependency, rewritten FIRST at the lower tier;"
              " `--dependent-symbol` is the caller/dependent, rewritten AFTER"
              f" it). For a callee of this symbol:\n   {_code_span(edge_cmd)}\n"
              "   Only add edges between symbols this campaign rewrites; skip"
              " calls into library or external code. If `add-edge` refuses an"
              " edge, do not swap it, change any declared tier or remove any"
              " edge, whatever its message suggests; report it as below.\n5."
              " **Handshake**: send your caller, with `send_message`, the"
              " one-line confirmation `Symbol mapped in SQLite.`, followed"
              " only by one line per refused edge, if any: `Refused edge:"
              f" <dependency> -> <dependent>: <error message>`. {NOT_RELAYED}"
              " Lines left only there are lost."
          ),
      })
  elif stage_id == 2:
    # TODO: Claim the architect at dispatch, as Stage 3 claims
    # its nodes, so a `next` while it runs does not send a second one.
    subagents.append({
        "TypeName": tn["oracle_architect"],
        "Role": "Differential Oracle Architect",
        "Prompt": (
            "### MANDATE: Design & Register Differential Parity Oracles\n1."
            " Follow the Differential Testing & Leaf Micro-Oracle guidelines"
            ' in your "Fractal Rewrite Methodology" section.\n2. Build'
            " FFI/JNI/cgo/PyO3 leaf shims or golden input/output vector"
            " harnesses comparing source vs target behavior.\n   The"
            " campaign's current verification command is"
            f" {_code_span(get_metadata(cur, 'verification_cmd', DEFAULT_VERIFICATION_CMD))};"
            " keep it in any command you configure in its place.\n3. Register"
            " each oracle in the state harness:\n  "
            f" {_code_span(cli_prefix + ORACLE_ARGS)}\n{QUOTING_NOTE}   (Valid"
            ' `--type` choices: `"black_box_cli"`, `"rpc_replay"`,'
            ' `"ffi_micro_oracle"`, `"white_box_probe"`, `"fuzz"`)\n4.'
            " **Zero Prose Bloat Handshake**: send your caller, with"
            " `send_message`, the one-line confirmation `Oracles registered in"
            f" SQLite.`. {NOT_RELAYED}"
        ),
    })
  elif stage_id == 3:
    # Explorers and the orchestrator add symbols and edges after the first
    # `compute-topology`, up to the moment Stage 3 starts and beyond; a node
    # without a computed group would be dispatched against the wrong peers.
    if get_metadata(cur, TOPOLOGY_STALE_KEY, "1") != "0":
      topology = _compute_topology(cur)
    # Nodes an older CLI gave the placeholder, while a later `configure` set
    # the campaign default, run that default.
    campaign_cmd = get_metadata(
        cur, "verification_cmd", DEFAULT_VERIFICATION_CMD
    )

    def verification_cmd(node: sqlite3.Row) -> str:
      cmd = str(node["verification_cmd"])
      return campaign_cmd if cmd == DEFAULT_VERIFICATION_CMD else cmd

    # The unblocked PENDING nodes, by SCC group: no dependency outside the
    # group is unfinished. The blocked groups are found once, not once per
    # node: a scan per node took seconds at thousands of members, under the
    # write lock.
    cur.execute("""SELECT n.* FROM nodes n
           WHERE n.stage = 3 AND n.status = 'PENDING'
             AND n.scc_id NOT IN (
                 SELECT m.scc_id FROM edges e
                 JOIN nodes p ON e.parent_id = p.node_id
                 JOIN nodes m ON e.child_id = m.node_id
                 WHERE p.scc_id != m.scc_id AND p.status != 'COMPLETED'
             )
           ORDER BY n.tier ASC, n.scc_id ASC, n.node_id ASC""")
    groups: dict[int, list[sqlite3.Row]] = {}
    for row in cur.fetchall():
      groups.setdefault(int(row["scc_id"]), []).append(row)
    # A started cycle has members past PENDING and others still PENDING. It
    # breaks the build for others until it is written, so its PENDING members
    # get room ahead of reviewers, up to `limit`.
    cur.execute(
        """SELECT DISTINCT scc_id FROM nodes
           WHERE stage = 3 AND status != 'PENDING'
             AND scc_id IN (SELECT scc_id FROM nodes WHERE status = 'PENDING')"""
    )
    started = {int(r["scc_id"]) for r in cur.fetchall()} & set(groups)
    # Builders are chosen before reviewers are claimed: a started cycle takes
    # the whole wave's room first, then the others share what reviewers leave.
    builder_groups = _choose_builders(groups, started, limit, limit)
    reserved = min(
        limit, sum(len(groups[g]) for g in builder_groups if g in started)
    )

    # Priority 1: Dispatch Progressive Rewrite Reviewers for PROGRESSIVE_REVIEW
    # nodes. A cycle member waits until every peer is written: before that its
    # build fails on them, and a FAILED peer then shows in `failed_blockers`.
    # The held groups are found once, not once per candidate: a scan of the
    # whole cycle per member took seconds at thousands of members, under the
    # write lock. A node itself is never unwritten here, so its own group is
    # held only by another member.
    unwritten = ", ".join(
        f"'{s}'" for s in ("PENDING", "IN_PROGRESS", "FAILED")
    )
    cur.execute(
        f"""SELECT * FROM nodes n
           WHERE n.stage = 3 AND n.status = 'PROGRESSIVE_REVIEW'
             AND n.review_streak < 2
             AND n.scc_id NOT IN (
                 SELECT scc_id FROM nodes
                 WHERE status IN ({unwritten}) AND scc_id IS NOT NULL
             )
           ORDER BY n.tier ASC, n.node_id ASC LIMIT ?""",
        (limit - reserved,),
    )
    review_nodes = cur.fetchall() if limit > reserved else []
    for n in review_nodes:
      cur.execute(
          "UPDATE nodes SET status = 'IN_REVIEW' WHERE node_id = ?",
          (n["node_id"],),
      )
    remaining = limit - len(review_nodes)
    chosen: list[sqlite3.Row] = []
    if remaining > 0:
      for group in _choose_builders(groups, started, limit, remaining):
        chosen.extend(groups[group][: remaining - len(chosen)])
    for n in chosen:
      cur.execute(
          "UPDATE nodes SET status = 'IN_PROGRESS' WHERE node_id = ?",
          (n["node_id"],),
      )
    # Prompts name the other cycles being written, those this wave starts
    # included, where the build may fail meanwhile.
    open_cycles = _open_cycles(cur)
    for n in review_nodes:
      pass_num = int(n["review_streak"]) + 1
      peers_block = _peers_block(cur, n, set(), cli_prefix, reviewer=True)
      open_note = _open_cycles_note(open_cycles, int(n["scc_id"]))
      if open_note:
        peers_block += open_note + (
            "   Judge this symbol on everything else, and do not hand it back"
            " for failures only in their code.\n"
        )
      nid = n["node_id"]
      fixed_cmd = _code_span(
          f"{cli_prefix} record-review --node-id={nid} --status=FIXED_ISSUES"
          " --notes='<summary of fixes>'"
      )
      clean_cmd = _code_span(
          f"{cli_prefix} record-review --node-id={nid} --status=CLEAN"
          " --notes='Verified complete'"
      )
      hand_back_cmd = _code_span(
          f"{cli_prefix} hand-back --node-id={nid} --reason='<why>'"
      )
      source_span = _code_span(
          f"{n['source_file']}:{n['source_line_start']}-{n['source_line_end']}"
      )
      prompt = (
          "### MANDATE: Progressive Rewrite Review for"
          f" {_code_span(str(n['source_symbol']))} (Pass {pass_num} of 2)\n1."
          " **Side-by-Side Completeness Audit**: Compare legacy source"
          f" {source_span} against rewritten target"
          f" {_code_span(str(n['target_file']))}.\n{peers_block}2."
          " **Audit Checklist**:\n   - Eradicate any incomplete"
          " implementations, `todo!()`, `unimplemented!()`, or placeholder"
          " stubs.\n   - Verify all error branches, boundary checks, and state"
          " transitions are faithfully"
          f" preserved.\n{domain_prompt}{invariants_block}3. **Verification &"
          " Handshake**:\n   - Run verification command:"
          f" {_code_span(verification_cmd(n))}\n   - If you fixed ANY defect"
          f" or missing logic, run:\n     {fixed_cmd}\n   - If the"
          " implementation is 100% complete and requires zero changes, run:\n"
          f"     {clean_cmd}\n   - If you cannot reach a verdict (the target"
          " does not build for reasons outside this symbol, or the source"
          f" cannot be read), run:\n     {hand_back_cmd}\n     The node goes"
          " back to review; after"
          f" {MAX_HAND_BACKS} hand-backs it is FAILED and left to the"
          f" orchestrator.\n{QUOTING_NOTE}4. **Zero Prose Bloat Handshake**:"
          " send your caller, with `send_message`, the one-line confirmation"
          f" `Node {n['node_id']} updated in SQLite.`. {NOT_RELAYED}"
      )
      subagents.append({
          "TypeName": tn["reviewer"],
          "Role": f"Progressive Rewrite Reviewer (Pass {pass_num}/2)",
          "Prompt": prompt,
      })

    # Priority 2: Dispatch Topological Builders for the unblocked PENDING
    # nodes chosen above.
    if chosen:
      chosen_ids = {int(n["node_id"]) for n in chosen}
      for n in chosen:
        cur.execute(
            """SELECT DISTINCT p.source_symbol, p.target_file, p.tier
               FROM edges e
               JOIN nodes p ON e.parent_id = p.node_id
               JOIN nodes m ON e.child_id = m.node_id
               WHERE m.scc_id = ? AND p.scc_id != ?
               ORDER BY p.tier ASC, p.source_symbol ASC""",
            (n["scc_id"], n["scc_id"]),
        )
        parent_rows = cur.fetchall()
        parents_block = ""
        if parent_rows:
          parent_lines = [
              f"   - {_code_span(str(p['source_symbol']))} (Tier {p['tier']}"
              f" in {_code_span(str(p['target_file']))})"
              for p in parent_rows
          ]
          parents_block = (
              "\n- **Resolved Parent Dependencies (Already Compiled & Verified"
              " in Tiers 0..K-1)**:\n"
              + "\n".join(parent_lines)
              + "\n"
          )
        peers_block = _peers_block(
            cur, n, chosen_ids, cli_prefix, reviewer=False
        )
        open_note = _open_cycles_note(open_cycles, int(n["scc_id"]))
        others = ""
        if open_note:
          others = (
              ", and failures in code of the other cycles being written named"
              " above"
          )
        verify = _code_span(verification_cmd(n))
        pass_cmd = _code_span(
            f"{cli_prefix} pass-node --node-id={n['node_id']}"
        )
        fail_cmd = _code_span(
            f"{cli_prefix} fail-node --node-id={n['node_id']}"
            " --error='<diagnostic notes>'"
        )
        if peers_block:
          gate = (
              f"3. **Verification Gate**: Run {verify} until"
              " exit code 0, or until the only failures left are references"
              " to members of this cycle that are not written yet (those"
              " above, or others that `cycle-peers` lists as not written):"
              " this symbol's own calls to them, and calls among them"
              f"{others}. Everything else in this symbol's own code must"
              " compile.\n"
              "4. **Completion / Failure Handshake**:\n"
              "   - Once your symbol is complete and the build fails on"
              " nothing but those, run:\n"
          )
        elif open_note:
          gate = (
              f"3. **Verification Gate**: Run {verify} until exit code 0, or"
              " until it fails only in code of the cycles being written named"
              " above; never in this symbol's own code.\n"
              "4. **Completion / Failure Handshake**:\n"
              "   - Once your symbol compiles and the build fails on nothing"
              " but that code, run:\n"
          )
        else:
          gate = (
              f"3. **Verification Gate**: Run {verify} until exit code 0.\n"
              "4. **Completion / Failure Handshake**:\n"
              "   - On compilation success, run:\n"
          )
        prompt = (
            f"### MANDATE: Translate {_code_span(str(n['source_symbol']))}"
            f" (Tier {n['tier']})\n"
            "1. **Grounding Source**: Inspect"
            f" {_code_span(str(n['source_file']))} lines"
            f" {n['source_line_start']}-{n['source_line_end']}.\n"
            "2. **Target File**: Implement in"
            f" {_code_span(str(n['target_file']))}.\n"
            f"{domain_prompt}{parents_block}{peers_block}{open_note}"
            f"{invariants_block}"
            f"{gate}"
            f"     {pass_cmd}\n"
            "     to advance the node to Progressive Review.\n"
            "   - If unresolvable after 3 compilation attempts, record failure"
            " via CLI:\n"
            f"     {fail_cmd}\n"
            f"{QUOTING_NOTE}"
            "5. **Zero Prose Bloat Handshake**: send your caller, with"
            " `send_message`, the one-line confirmation `Node"
            f" {n['node_id']} updated in SQLite.`. {NOT_RELAYED}"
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
      bug_id = bug["bug_id"]
      cur.execute(
          "UPDATE triage_queue SET status = 'IN_PROGRESS' WHERE bug_id = ?",
          (bug_id,),
      )
      subagents.append({
          "TypeName": tn["debugger"],
          "Role": "Differential Debugger",
          "Prompt": (
              "### MANDATE: Resolve Differential Failure in"
              f" {_code_span(str(bug['test_name']))}\n1. **Error"
              f" Signature**:\n{_fenced(str(bug['error_signature']))}\n{invariants_block}2."
              " **Two-Stage Verification & Resolution**:\n   - Isolate the"
              " root cause and apply the minimal fix in the rewritten target"
              " code.\n   - Stage 1 Gate: Run the isolated failing test filter"
              " until it passes.\n   - Stage 2 Gate: Run the full"
              " module/package test suite to confirm zero regressions.\n   -"
              " Record resolution and invariant via CLI:\n    "
              f" {_code_span(f'{cli_prefix} resolve-bug --bug-id={bug_id}{RESOLVE_ARGS}')}\n"
              "   - If unresolvable after 3 in-session attempts, record"
              " failure via CLI:\n    "
              f" {_code_span(f'{cli_prefix} fail-bug --bug-id={bug_id}{FAIL_ARGS}')}\n{QUOTING_NOTE}3."
              " **Zero Prose Bloat Handshake**: send your caller, with"
              f" `send_message`, the one-line confirmation `Bug {bug['bug_id']}"
              f" updated in SQLite.`. {NOT_RELAYED}"
          ),
      })
    if not subagents:
      cur.execute("SELECT COUNT(*) FROM triage_queue")
      total_triage = int(cur.fetchone()[0])
      passed_flag = get_metadata(cur, "stage4_test_suite_passed", "0")
      # TODO: Claim the runner at dispatch too.
      if total_triage == 0 and passed_flag != "1":
        cur.execute(
            "SELECT oracle_name, test_command FROM test_oracles WHERE status ="
            " 'ACTIVE'"
        )
        oracle_rows = cur.fetchall()
        oracle_lines = [
            f"   - {_code_span(str(o['oracle_name']))}:"
            f" {_code_span(str(o['test_command']))}"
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
                "### MANDATE: Execute Stage 4 Differential Test Suite & Triage"
                " Failures\n1. Execute all active test oracles and full target"
                f" test suites:\n{oracles_text}\n2. If any test fails, pipe"
                " each failure log into the triage queue:\n  "
                f" {_code_span(f'<test_cmd> 2>&1 | {cli_prefix} triage-tests{TRIAGE_ARGS}')}\n3."
                " If ALL test oracles and integration tests pass with zero"
                " failures, mark Stage 4 verified:\n  "
                f" {_code_span(cli_prefix + ' triage-tests --all-passed')}\n{QUOTING_NOTE}4."
                " **Zero Prose Bloat Handshake**: send your caller, with"
                " `send_message`, the one-line confirmation `Stage 4 test"
                f" suite triaged in SQLite.`. {NOT_RELAYED}"
            ),
        })

  failed_blockers: list[dict[str, Any]] = []
  in_flight: list[dict[str, Any]] = []
  blocked: list[dict[str, Any]] = []
  blocked_count = 0
  if not subagents:
    cur.execute(
        "SELECT node_id, source_symbol, last_error, hand_backs FROM nodes"
        " WHERE status = 'FAILED'"
    )
    for r in cur.fetchall():
      failed_blockers.append({"type": "node", **dict(r)})
    cur.execute(
        "SELECT bug_id, test_name, error_signature, resolution_notes FROM"
        " triage_queue WHERE status = 'FAILED'"
    )
    for r in cur.fetchall():
      failed_blockers.append({"type": "bug", **dict(r)})
    cur.execute(
        "SELECT node_id, source_symbol, status, review_streak FROM nodes WHERE"
        " status IN ('IN_PROGRESS', 'IN_REVIEW')"
    )
    for r in cur.fetchall():
      in_flight.append({"type": "node", **dict(r)})
    cur.execute(
        "SELECT bug_id, test_name, status FROM triage_queue WHERE status ="
        " 'IN_PROGRESS'"
    )
    for r in cur.fetchall():
      in_flight.append({"type": "bug", **dict(r)})
    if stage_id == 3 and not failed_blockers and not in_flight:
      # Nothing running and nothing failed, yet nothing to dispatch: name the
      # PENDING nodes and the unfinished nodes they wait on.
      cur.execute(
          """SELECT DISTINCT n.node_id, n.source_symbol,
                    p.node_id AS waits_on_node_id, p.source_symbol AS waits_on,
                    p.status AS waits_on_status
             FROM nodes n
             JOIN nodes m ON m.scc_id = n.scc_id
             JOIN edges e ON e.child_id = m.node_id
             JOIN nodes p ON p.node_id = e.parent_id
             WHERE n.stage = 3 AND n.status = 'PENDING'
               AND p.scc_id != n.scc_id AND p.status != 'COMPLETED'
             ORDER BY p.status = 'PENDING', n.node_id, p.source_symbol""",
      )
      for r in cur:
        blocked_count += 1
        if len(blocked) < MAX_REPORTED_BLOCKED:
          blocked.append(dict(r))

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
  if in_flight:
    out_payload["in_flight"] = in_flight
    out_payload["in_flight_hint"] = (
        "These items are claimed by subagents, normally still running: wait"
        " for their handshakes. Reset one only if its subagent ended without"
        " a handshake."
    )
  if blocked:
    out_payload["blocked"] = blocked
    out_payload["blocked_count"] = blocked_count
    out_payload["blocked_hint"] = (
        "Nothing is running or failed, but these PENDING nodes wait on"
        " unfinished dependencies (`blocked_count` pairs in all; the first"
        f" {MAX_REPORTED_BLOCKED} are listed). If a dependency waits on them in"
        " turn, the edges form a cycle the topology has not seen: run"
        " `compute-topology`, then `next` again. If that changes nothing, look"
        " at the rows whose dependency is not itself PENDING (they are listed"
        " first): a PROGRESSIVE_REVIEW one waits for its own cycle to be"
        " written; any other status was set outside the CLI, so re-queue it"
        " with `reset-node --node-id=<its waits_on_node_id> --force"
        " --to-status=PENDING`."
    )
  if unusable_rows:
    out_payload["unusable_symbols"] = unusable_rows
    out_payload["unusable_hint"] = (
        "These unmapped rows hold a line break or another control character"
        " in the symbol or source file, so no command can carry them; they"
        " were skipped. Run each row's `remedy`: `rename-symbol` fixes the row"
        " by its `symbol_id`, and the next wave maps it."
    )
  if topology is not None:
    out_payload["topology"] = topology
  if failed_blockers:
    out_payload["recovery_hint"] = (
        "Once a failed item's cause is fixed, re-queue it with `reset-node"
        " --node-id=<id>` (Stage 3: a node reviewers handed back, with"
        f" `hand_backs` of {MAX_HAND_BACKS}, returns to review, any other to"
        " its builder) or `reset-bug --bug-id=<id>` (Stage 4), then run `next`"
        " again. A node's cause is its `last_error`, a bug's its"
        " `resolution_notes`."
    )
  return out_payload


def record_review(
    node_id: int, status: str, notes: str, db_path: str | None = None
) -> dict[str, Any]:
  """Records a progressive rewrite review pass and updates review_streak."""
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  cur.execute("SELECT review_streak FROM nodes WHERE node_id = ?", (node_id,))
  row = cur.fetchone()
  if not row:
    conn.commit()
    conn.close()
    return {"status": "error", "message": f"Unknown node {node_id}"}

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


def hand_back(
    node_id: int, reason: str, db_path: str | None = None
) -> dict[str, Any]:
  """Returns an IN_REVIEW node its reviewer cannot judge to review.

  Each hand-back is counted and its reason recorded as `last_error`. The
  `MAX_HAND_BACKS`th leaves the node FAILED, so `next` reports it in
  `failed_blockers` instead of dispatching reviewers that keep handing it
  back. `reset-node` clears the count.

  Args:
    node_id: The node under review.
    reason: Why no verdict was reached.
    db_path: Optional override path to the SQLite state database.

  Returns:
    A status dictionary with the node's new status and its hand-back count.

  Raises:
    ValueError: No node has `node_id`, or it is not IN_REVIEW.
  """
  conn = get_db(db_path)
  begin_immediate(conn)
  cur = conn.cursor()
  cur.execute(
      "SELECT status, hand_backs FROM nodes WHERE node_id = ?", (node_id,)
  )
  row = cur.fetchone()
  if row is None or str(row["status"]) != "IN_REVIEW":
    conn.rollback()
    conn.close()
    if row is None:
      raise ValueError(f"Unknown node {node_id}: nothing was changed.")
    raise ValueError(
        f"Node {node_id} is {row['status']}, not IN_REVIEW: only a node under"
        " review is handed back. Nothing was changed."
    )
  count = int(row["hand_backs"] or 0) + 1
  new_status = "FAILED" if count >= MAX_HAND_BACKS else "PROGRESSIVE_REVIEW"
  cur.execute(
      "UPDATE nodes SET status = ?, hand_backs = ?, last_error = ? WHERE"
      " node_id = ?",
      (new_status, count, f"Handed back by a reviewer: {reason}", node_id),
  )
  conn.commit()
  conn.close()
  return {
      "status": "handed_back",
      "node_id": node_id,
      "new_status": new_status,
      "hand_backs": count,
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
      "verification_cmd": get_metadata(
          cur, "verification_cmd", DEFAULT_VERIFICATION_CMD
      ),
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
  begin_immediate(conn)
  cur = conn.cursor()
  cur.execute(
      "SELECT stage_id, exit_gate_query FROM stages WHERE status ="
      " 'IN_PROGRESS' ORDER BY stage_id ASC LIMIT 1"
  )
  row = cur.fetchone()
  if not row:
    conn.commit()
    conn.close()
    return {"status": "all_stages_complete"}
  stage_id = int(row["stage_id"])
  cur.execute(row["exit_gate_query"])
  if cur.fetchone()[0] != 1:
    conn.commit()
    conn.close()
    return {
        "status": "error",
        "message": f"Stage {stage_id} exit gate not satisfied; cannot advance.",
    }

  cur.execute(
      "UPDATE stages SET status = 'COMPLETED' WHERE stage_id = ?", (stage_id,)
  )
  if stage_id < 4:
    cur.execute(
        "UPDATE stages SET status = 'IN_PROGRESS' WHERE stage_id = ?",
        (stage_id + 1,),
    )
    advanced: dict[str, Any] = {
        "advanced_from": stage_id,
        "active_stage": stage_id + 1,
    }
    if stage_id + 1 == 3:
      # Stage 1 explorers added symbols and edges after the first
      # `compute-topology`; report any cycle before a builder is dispatched.
      advanced["topology"] = _compute_topology(cur)
    conn.commit()
    conn.close()
    return advanced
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


# Lines a multi-line Python exception message may run on to.
MAX_MESSAGE_LINES = 10

# Lines that end the exception message of a Python traceback.
_MESSAGE_ENDS = (
    "Traceback (most recent call last)",
    "During handling of the above exception",
    "The above exception was the direct cause",
)


def _indent(line: str) -> int:
  return len(line) - len(line.lstrip())


def _traceback_end(lines: list[str]) -> str | None:
  """Returns the exception that ends the last Python traceback in `lines`.

  A traceback may be indented, as doctest prints it. Its frames are the lines
  indented further than its head; the exception is the next line at the
  head's indentation, with the lines a multi-line message runs on to, up to a
  blank line, a line indented less than the head, a separator line, the head
  of another traceback or `MAX_MESSAGE_LINES` lines. In a chained traceback
  the last one names the exception that was raised.

  Args:
    lines: The log's lines.

  Returns:
    The exception, or None if no traceback ends in one.
  """
  heads = [i for i, l in enumerate(lines) if _MESSAGE_ENDS[0] in l]
  if not heads:
    return None
  base = _indent(lines[heads[-1]])
  i = heads[-1] + 1
  while i < len(lines) and lines[i].strip() and _indent(lines[i]) > base:
    i += 1
  if i >= len(lines) or not lines[i].strip() or _indent(lines[i]) < base:
    return None
  message = [lines[i].strip()]
  for line in lines[i + 1 : i + MAX_MESSAGE_LINES]:
    stripped = line.strip()
    if (
        not stripped
        or _indent(line) < base
        or set(stripped) <= set("-=*")
        or any(stripped.startswith(end) for end in _MESSAGE_ENDS)
    ):
      break
    message.append(line[base:].rstrip())
  return "\n".join(message)


def _error_signature(log: str) -> str:
  """Returns the part of a failing test log a debugger needs.

  That is the line that names the failure, if one does, then the tail. The
  tail alone is often the runner's summary (`test result: FAILED`, a build
  tool's target list), with the panic or assertion cut off. The exception
  ending a Python traceback wins (`_traceback_end`), then a line with one of
  `SPECIFIC_FAILURE_MARKERS`, then one with only a generic marker, which is
  usually the runner's status line for the failing test.

  Args:
    log: The piped log, stripped.
  """
  tail = log[-ERROR_SIGNATURE_MAX_CHARS:]
  lines = log.splitlines()
  found = _traceback_end(lines)
  for markers in (SPECIFIC_FAILURE_MARKERS, GENERIC_FAILURE_MARKERS):
    if found is not None:
      break
    found = next((l for l in lines if any(m in l for m in markers)), None)
  if found is None:
    return tail
  first = found.strip()[:ERROR_SIGNATURE_MAX_CHARS]
  if first and first not in tail:
    return f"{first}\n...\n{tail}"
  return tail


def sqlite_int(text: str) -> int:
  """Parses an integer flag that fits an SQLite INTEGER, for argparse.

  Args:
    text: The flag's value.

  Returns:
    The integer.

  Raises:
    argparse.ArgumentTypeError: It is not an integer, or lies outside
      `SQLITE_INT_MIN` to `SQLITE_INT_MAX`; argparse then exits 2 with a
      usage message instead of the OverflowError storing it would raise.
  """
  try:
    value = int(text)
  except ValueError as e:
    raise argparse.ArgumentTypeError(f"{text!r} is not an integer") from e
  if not SQLITE_INT_MIN <= value <= SQLITE_INT_MAX:
    raise argparse.ArgumentTypeError(
        f"{value} is outside SQLite's 64-bit integer range"
    )
  return value


def positive_sqlite_int(text: str) -> int:
  """Parses a count flag, at least 1, that fits an SQLite INTEGER.

  SQLite reads `LIMIT -1` as no limit, so `--limit` refuses 0 and below.

  Args:
    text: The flag's value.

  Returns:
    The integer.

  Raises:
    argparse.ArgumentTypeError: It is not such an integer.
  """
  value = sqlite_int(text)
  if value < 1:
    raise argparse.ArgumentTypeError(f"{value} is not at least 1")
  return value


def main(argv: list[str] | None = None) -> int:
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
  p_conf.add_argument(
      "--verification-cmd",
      default=None,
      help=(
          "New campaign default; nodes on the old default (or on none) move to"
          " it, and nodes with a command of their own keep theirs."
      ),
  )
  p_conf.add_argument("--domain-prompt", default=None)
  p_conf.add_argument(
      "--all-nodes",
      action="store_true",
      help=(
          "Give every node the new --verification-cmd, replacing its own: the"
          " new command must still check what the old ones did."
      ),
  )

  p_batch_sym = subparsers.add_parser("batch-import-symbols")
  p_batch_sym.add_argument("--file", default=None)

  p_batch_edges = subparsers.add_parser("batch-import-edges")
  p_batch_edges.add_argument("--file", default=None)

  p_reg_sym = subparsers.add_parser("register-symbol")
  p_reg_sym.add_argument("--symbol", required=True)
  p_reg_sym.add_argument("--source-file", required=True)
  p_reg_sym.add_argument("--line-start", type=sqlite_int, required=True)
  p_reg_sym.add_argument("--line-end", type=sqlite_int, required=True)
  p_reg_sym.add_argument(
      "--declared-tier",
      type=sqlite_int,
      default=None,
      help=(
          "The tier this symbol is expected at, from something other than the"
          " call graph. Edge orientation checks compare declared tiers only;"
          " omit it rather than guess."
      ),
  )
  p_reg_sym.add_argument(
      "--tier",
      type=sqlite_int,
      default=None,
      help=(
          "A starting tier, which compute-topology overwrites; it declares"
          " nothing (see --declared-tier)."
      ),
  )
  p_reg_sym.add_argument("--target-file", default="TBD")
  p_reg_sym.add_argument("--target-symbol", default=None)
  p_reg_sym.add_argument("--status", default="mapped")
  p_reg_sym.add_argument("--verification-cmd", default=None)

  p_add_edge = subparsers.add_parser(
      "add-edge",
      help="Record that the dependent symbol depends on the dependency symbol.",
  )
  # Required, though not marked so: argparse would then refuse an older
  # spelling below, which sets the same value. `main` checks both are given.
  p_add_edge.add_argument(
      "--dependency-symbol",
      dest="dependency_symbol",
      help="Required. The callee/dependency, rewritten FIRST.",
  )
  p_add_edge.add_argument(
      "--dependent-symbol",
      dest="dependent_symbol",
      help="Required. The caller/dependent, rewritten AFTER its dependency.",
  )
  # Older spellings, still read but not shown: `--parent-symbol` reads like
  # a call tree, whose parent is the caller, the opposite of what it means.
  for legacy, dest in (
      ("--parent-symbol", "dependency_symbol"),
      ("--depends-on", "dependency_symbol"),
      ("--child-symbol", "dependent_symbol"),
      ("--symbol", "dependent_symbol"),
  ):
    p_add_edge.add_argument(legacy, dest=dest, help=argparse.SUPPRESS)

  p_remove_edge = subparsers.add_parser(
      "remove-edge",
      help="Delete a recorded edge, such as one recorded the wrong way round.",
  )
  p_remove_edge.add_argument(
      "--dependency-symbol",
      dest="dependency_symbol",
      required=True,
      help="The edge's recorded callee/dependency.",
  )
  p_remove_edge.add_argument(
      "--dependent-symbol",
      dest="dependent_symbol",
      required=True,
      help="The edge's recorded caller/dependent.",
  )

  p_rename = subparsers.add_parser(
      "rename-symbol",
      help=(
          "Rename a symbol or change its source file by symbol ID, keeping its"
          " node, edges and status."
      ),
  )
  p_rename.add_argument("--symbol-id", type=sqlite_int, required=True)
  p_rename.add_argument("--symbol", default=None)
  p_rename.add_argument("--source-file", default=None)

  p_retire = subparsers.add_parser(
      "retire-symbol",
      help=(
          "Mark a symbol not_applicable by symbol ID and delete its node,"
          " moving its edges to --into-symbol-id's node (or deleting them"
          " without it)."
      ),
  )
  p_retire.add_argument("--symbol-id", type=sqlite_int, required=True)
  p_retire.add_argument(
      "--into-symbol-id",
      type=sqlite_int,
      default=None,
      help=(
          "Symbol ID of the row that maps the same symbol; the retired node's"
          " edges move to its node instead of being deleted."
      ),
  )

  p_declare_tier = subparsers.add_parser(
      "declare-tier",
      help=(
          "Set or withdraw a symbol's declared tier, changing nothing else"
          " about it."
      ),
  )
  p_declare_tier.add_argument("--symbol", required=True)
  declared = p_declare_tier.add_mutually_exclusive_group(required=True)
  declared.add_argument("--tier", type=sqlite_int, default=None)
  declared.add_argument(
      "--clear",
      action="store_true",
      help="Withdraw the declared tier; edge checks then skip this symbol.",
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
  p_reg_oracle.add_argument("--tier", type=sqlite_int, default=0)

  subparsers.add_parser("compute-topology")

  p_next = subparsers.add_parser("next")
  p_next.add_argument("--limit", type=positive_sqlite_int, default=8)
  p_next.add_argument(
      "--typename-map",
      default=None,
      help="JSON map overriding stage archetype TypeNames",
  )

  p_cycle = subparsers.add_parser(
      "cycle-peers",
      help=(
          "List the other members of a node's cycle, with their target names"
          " and whether each is written."
      ),
  )
  p_cycle.add_argument("--node-id", type=sqlite_int, required=True)
  p_cycle.add_argument(
      "--unwritten",
      action="store_true",
      help="List only the members not written yet.",
  )
  p_cycle.add_argument(
      "--symbol", default=None, help="Look up one member by source symbol."
  )
  p_cycle.add_argument(
      "--max",
      type=positive_sqlite_int,
      default=MAX_CYCLE_PEERS_SHOWN,
      help="Most members to list; `peer_count` counts them all.",
  )

  p_pass = subparsers.add_parser("pass-node")
  p_pass.add_argument("--node-id", type=sqlite_int, required=True)

  p_rev = subparsers.add_parser("record-review")
  p_rev.add_argument("--node-id", type=sqlite_int, required=True)
  p_rev.add_argument(
      "--status", choices=["CLEAN", "FIXED_ISSUES"], required=True
  )
  p_rev.add_argument("--notes", default="")

  p_fail = subparsers.add_parser("fail-node")
  p_fail.add_argument("--node-id", type=sqlite_int, required=True)
  p_fail.add_argument("--error", required=True)

  p_hand_back = subparsers.add_parser(
      "hand-back",
      help=(
          "Return an IN_REVIEW node its reviewer cannot judge to review,"
          f" counting it; the {MAX_HAND_BACKS}th leaves it FAILED."
      ),
  )
  p_hand_back.add_argument("--node-id", type=sqlite_int, required=True)
  p_hand_back.add_argument("--reason", required=True)

  p_reset = subparsers.add_parser(
      "reset-node",
      help=(
          "Return a FAILED node, or one whose subagent ended without its"
          " handshake, to PENDING or PROGRESSIVE_REVIEW, clearing retry_count"
          " so the wave loop can dispatch it again."
      ),
  )
  p_reset.add_argument("--node-id", type=sqlite_int, required=True)
  p_reset.add_argument(
      "--force",
      action="store_true",
      help="Reset a node in any status, a COMPLETED one included.",
  )
  p_reset.add_argument(
      "--to-status",
      choices=["PENDING", "PROGRESSIVE_REVIEW"],
      default=None,
      help=(
          "Target status after reset. Defaults to PROGRESSIVE_REVIEW if the"
          " node is IN_REVIEW, or FAILED after reviewers handed it back"
          f" {MAX_HAND_BACKS} times, and to PENDING otherwise."
      ),
  )

  p_reset_bug = subparsers.add_parser(
      "reset-bug",
      help=(
          "Return a FAILED or stuck Stage 4 triage bug to PENDING, clearing"
          " retry_count and resolution_notes so the wave loop can dispatch it"
          " again."
      ),
  )
  p_reset_bug.add_argument("--bug-id", type=sqlite_int, required=True)
  p_reset_bug.add_argument(
      "--force",
      action="store_true",
      help="Reset a bug in any status, a RESOLVED one included.",
  )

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
  p_resolve.add_argument("--bug-id", type=sqlite_int, required=True)
  p_resolve.add_argument("--module-path", required=True)
  p_resolve.add_argument("--rule-summary", required=True)
  p_resolve.add_argument("--source-ref", required=True)

  p_fail_bug = subparsers.add_parser("fail-bug")
  p_fail_bug.add_argument("--bug-id", type=sqlite_int, required=True)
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
    try:
      res = init_db(
          prompt=args.prompt,
          source_target=args.source_target,
          target_lang=args.target_lang,
          verification_cmd=args.verification_cmd,
          domain_prompt=args.domain_prompt,
          db_path=db_path,
      )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "configure":
    try:
      res = configure_db(
          verification_cmd=args.verification_cmd,
          domain_prompt=args.domain_prompt,
          db_path=db_path,
          all_nodes=args.all_nodes,
      )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "batch-import-symbols":
    try:
      res = batch_import_symbols(args.file, db_path=db_path)
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "batch-import-edges":
    try:
      res = batch_import_edges(args.file, db_path=db_path)
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "register-symbol":
    try:
      check_symbol_entry(
          args.symbol, args.source_file, args.target_file, args.target_symbol
      )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    conn = get_db(db_path)
    begin_immediate(conn)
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
        tier=args.declared_tier,
        status=args.status,
        verification_cmd=ver_cmd,
        verification_cmd_given=args.verification_cmd is not None,
        start_tier=args.tier,
    )
    warning = (
        _contradicted_edges_warning(cur, [args.symbol])
        if args.declared_tier is not None
        else None
    )
    conn.commit()
    conn.close()
    registered: dict[str, Any] = {"status": "ok", "symbol": args.symbol}
    if warning:
      registered["warning"] = warning
    print(json.dumps(registered))
  elif args.cmd == "add-edge":
    if args.dependency_symbol is None or args.dependent_symbol is None:
      p_add_edge.error(
          "--dependency-symbol and --dependent-symbol are both required"
      )
    try:
      res = add_edge(
          dependency=args.dependency_symbol,
          dependent=args.dependent_symbol,
          db_path=db_path,
      )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd in ("remove-edge", "rename-symbol", "retire-symbol"):
    try:
      if args.cmd == "remove-edge":
        res = remove_edge(
            dependency=args.dependency_symbol,
            dependent=args.dependent_symbol,
            db_path=db_path,
        )
      elif args.cmd == "rename-symbol":
        res = rename_symbol(
            symbol_id=args.symbol_id,
            symbol=args.symbol,
            source_file=args.source_file,
            db_path=db_path,
        )
      else:
        res = retire_symbol(
            symbol_id=args.symbol_id,
            into_symbol_id=args.into_symbol_id,
            db_path=db_path,
        )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "declare-tier":
    try:
      res = declare_tier(
          symbol=args.symbol,
          tier=None if args.clear else args.tier,
          db_path=db_path,
      )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "register-oracle":
    refusal = _line_breaking_refusal(
        ("oracle name", args.name), ("oracle command", args.oracle_cmd)
    )
    if refusal:
      print(json.dumps({"status": "error", "message": refusal}))
      return 1
    conn = get_db(db_path)
    begin_immediate(conn)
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
    try:
      tn_map = json.loads(args.typename_map) if args.typename_map else None
      if tn_map is not None and not (
          isinstance(tn_map, dict)
          and all(isinstance(v, str) for v in tn_map.values())
      ):
        raise ValueError("it is not a JSON object of strings")
    except ValueError as e:
      print(
          json.dumps({
              "status": "error",
              "message": f"Refusing --typename-map: {e}. Nothing was changed.",
          })
      )
      return 1
    try:
      res = dispatch_next(args.limit, typenames=tn_map, db_path=db_path)
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res, indent=2))
  elif args.cmd == "pass-node":
    conn = get_db(db_path)
    begin_immediate(conn)
    cur = conn.cursor()
    cur.execute(
        "UPDATE nodes SET status = 'PROGRESSIVE_REVIEW', review_streak = 0"
        " WHERE node_id = ?",
        (args.node_id,),
    )
    updated = cur.rowcount
    conn.commit()
    conn.close()
    if not updated:
      print(
          json.dumps(
              {"status": "error", "message": f"Unknown node {args.node_id}"}
          )
      )
      return 1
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
    if res.get("status") == "error":
      return 1
  elif args.cmd == "fail-node":
    conn = get_db(db_path)
    begin_immediate(conn)
    cur = conn.cursor()
    cur.execute(
        "UPDATE nodes SET retry_count = retry_count + 1, last_error = ?,"
        " status = CASE WHEN retry_count + 1 >= 3 THEN 'FAILED' ELSE 'PENDING'"
        " END WHERE node_id = ?",
        (args.error, args.node_id),
    )
    updated = cur.rowcount
    conn.commit()
    conn.close()
    if not updated:
      print(
          json.dumps(
              {"status": "error", "message": f"Unknown node {args.node_id}"}
          )
      )
      return 1
    print(json.dumps({"status": "recorded_failure", "node_id": args.node_id}))
  elif args.cmd == "cycle-peers":
    try:
      res = cycle_peers(
          args.node_id,
          unwritten_only=args.unwritten,
          symbol=args.symbol,
          limit=args.max,
          db_path=db_path,
      )
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "hand-back":
    try:
      res = hand_back(args.node_id, args.reason, db_path=db_path)
    except ValueError as e:
      print(json.dumps({"status": "error", "message": str(e)}))
      return 1
    print(json.dumps(res))
  elif args.cmd == "reset-node":
    conn = get_db(db_path)
    begin_immediate(conn)
    cur = conn.cursor()
    cur.execute(
        "SELECT status, review_streak, hand_backs FROM nodes WHERE node_id = ?",
        (args.node_id,),
    )
    row = cur.fetchone()
    refusal = None
    if not row:
      refusal = f"Unknown node {args.node_id}"
    elif str(row["status"]) not in RESETTABLE_NODE_STATUSES and not args.force:
      refusal = (
          f"Node {args.node_id} is {row['status']}: only a"
          f" {', '.join(RESETTABLE_NODE_STATUSES)} node is reset; pass"
          " `--force` to reset it anyway. Nothing was changed."
      )
    if refusal:
      conn.commit()
      conn.close()
      print(json.dumps({"status": "error", "message": refusal}))
      return 1
    cur_status = str(row["status"])
    cur_streak = int(row["review_streak"])
    # A node under review, or one reviewers handed back until it FAILED, is
    # written: it goes back to review, not to a builder.
    handed_back = int(row["hand_backs"] or 0) >= MAX_HAND_BACKS
    target_status = args.to_status or (
        "PROGRESSIVE_REVIEW"
        if cur_status == "IN_REVIEW" or (cur_status == "FAILED" and handed_back)
        else "PENDING"
    )
    new_streak = (
        cur_streak
        if (target_status == "PROGRESSIVE_REVIEW" and cur_status == "IN_REVIEW")
        else 0
    )
    cur.execute(
        "UPDATE nodes SET status = ?, retry_count = 0, hand_backs = 0,"
        " review_streak = ?, last_error = NULL WHERE node_id = ?",
        (target_status, new_streak, args.node_id),
    )
    conn.commit()
    conn.close()
    print(
        json.dumps({
            "status": "reset",
            "node_id": args.node_id,
            "new_status": target_status,
        })
    )
  elif args.cmd == "reset-bug":
    conn = get_db(db_path)
    begin_immediate(conn)
    cur = conn.cursor()
    cur.execute(
        "SELECT status FROM triage_queue WHERE bug_id = ?", (args.bug_id,)
    )
    row = cur.fetchone()
    refusal = None
    if not row:
      refusal = f"Unknown bug {args.bug_id}"
    elif str(row["status"]) not in RESETTABLE_BUG_STATUSES and not args.force:
      refusal = (
          f"Bug {args.bug_id} is {row['status']}: only a"
          f" {', '.join(RESETTABLE_BUG_STATUSES)} bug is reset; pass"
          " `--force` to reset it anyway. Nothing was changed."
      )
    if refusal:
      conn.commit()
      conn.close()
      print(json.dumps({"status": "error", "message": refusal}))
      return 1
    cur.execute(
        "UPDATE triage_queue SET status = 'PENDING', retry_count = 0,"
        " resolution_notes = NULL WHERE bug_id = ?",
        (args.bug_id,),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "reset", "bug_id": args.bug_id}))
  elif args.cmd == "status":
    res = report_status(args.show_failed, db_path=db_path)
    print(json.dumps(res, indent=2))
  elif args.cmd == "advance-stage":
    res = advance_stage(db_path=db_path)
    print(json.dumps(res))
    if res.get("status") == "error":
      return 1
  elif args.cmd == "triage-tests":
    if args.all_passed:
      conn = get_db(db_path)
      begin_immediate(conn)
      set_metadata(conn.cursor(), "stage4_test_suite_passed", "1")
      conn.commit()
      conn.close()
      print(json.dumps({"status": "all_tests_passed"}))
    else:
      if not args.test_target:
        parser.error(
            "triage-tests requires either --test-target or --all-passed"
        )
      refusal = _line_breaking_refusal(("test target", args.test_target))
      if refusal:
        print(json.dumps({"status": "error", "message": refusal}))
        return 1
      err_sig = args.error_signature
      if not err_sig and not sys.stdin.isatty():
        piped_log = sys.stdin.read().strip()
        if piped_log:
          # The line naming the failure (a panic, assertion or compiler
          # error) and the tail; see `_error_signature`.
          err_sig = _error_signature(piped_log)
      err_sig = err_sig or "Test failure recorded"

      conn = get_db(db_path)
      begin_immediate(conn)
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
    refusal = _line_breaking_refusal(
        ("module path", args.module_path),
        ("source reference", args.source_ref),
    )
    if refusal:
      print(json.dumps({"status": "error", "message": refusal}))
      return 1
    conn = get_db(db_path)
    begin_immediate(conn)
    cur = conn.cursor()
    cur.execute(
        "UPDATE triage_queue SET status = 'RESOLVED', resolution_notes = ?"
        " WHERE bug_id = ?",
        (args.rule_summary, args.bug_id),
    )
    if not cur.rowcount:
      conn.commit()
      conn.close()
      print(
          json.dumps(
              {"status": "error", "message": f"Unknown bug {args.bug_id}"}
          )
      )
      return 1
    cur.execute(
        "INSERT INTO invariants (module_path, rule_summary, source_reference)"
        " VALUES (?, ?, ?)",
        (args.module_path, args.rule_summary, args.source_ref),
    )
    conn.commit()
    conn.close()
    print(json.dumps({"status": "resolved", "bug_id": args.bug_id}))
  elif args.cmd == "fail-bug":
    conn = get_db(db_path)
    begin_immediate(conn)
    cur = conn.cursor()
    cur.execute(
        "UPDATE triage_queue SET retry_count = retry_count + 1,"
        " resolution_notes = ?, status = CASE WHEN retry_count + 1 >= 3 THEN"
        " 'FAILED' ELSE 'PENDING' END WHERE bug_id = ?",
        (args.error, args.bug_id),
    )
    updated = cur.rowcount
    conn.commit()
    conn.close()
    if not updated:
      print(
          json.dumps(
              {"status": "error", "message": f"Unknown bug {args.bug_id}"}
          )
      )
      return 1
    print(json.dumps({"status": "recorded_bug_failure", "bug_id": args.bug_id}))
  elif args.cmd == "record-benchmark":
    conn = get_db(db_path)
    begin_immediate(conn)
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
  return 0


if __name__ == "__main__":
  sys.exit(main())
