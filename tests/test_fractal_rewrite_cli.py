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


"""Unit tests for the Fractal Rewrite CLI Harness (fractal_rewrite_cli.py)."""

import ast
import contextlib
import inspect
import io
import json
import os
import re
import shlex
import sys
import tempfile
import threading
from unittest import mock

import unittest

from fractal_rewrite_tools import fractal_rewrite_cli

# Matches `{name}`, `{name.attr}`, `{name['key']}`, and `{name + 1}` so a
# dropped `f` prefix is caught on subscripted and dotted interpolations too,
# not just on bare identifiers.
_PLACEHOLDER_RE = re.compile(
    r"\{([A-Za-z_][A-Za-z0-9_]*)(?:[\.\[\s\+\-\*/][^}]*)?\}"
)


def _find_unrendered_placeholders(source: str) -> list[str]:
  """Returns `line N: {placeholder}` for non-f-string literals with a name."""
  tree = ast.parse(source)
  docstrings = {
      n.body[0].value
      for n in ast.walk(tree)
      if isinstance(
          n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
      )
      and n.body
      and isinstance(n.body[0], ast.Expr)
      and isinstance(n.body[0].value, ast.Constant)
  }
  bound_names = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.Name):
      bound_names.add(node.id)
    elif isinstance(node, ast.arg):
      bound_names.add(node.arg)

  offenders = []
  for node in ast.walk(tree):
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node not in docstrings
    ):
      for match in _PLACEHOLDER_RE.finditer(node.value):
        if match.group(1) in bound_names:
          offenders.append(f"line {node.lineno}: {match.group(0)}")
  return offenders


class FractalRewriteCliTest(unittest.TestCase):

  # Extra assertion helpers for the stdlib unittest runner.
  def assertLen(self, container, expected_len, msg=None):
    self.assertEqual(len(container), expected_len, msg)

  def assertEmpty(self, container, msg=None):
    self.assertEqual(len(container), 0, msg)

  def assertNotEmpty(self, container, msg=None):
    self.assertNotEqual(len(container), 0, msg)
  """Tests for the subcommands of fractal_rewrite_cli."""

  def setUp(self):
    super().setUp()
    self.temp_dir = tempfile.TemporaryDirectory()
    self.db_path = os.path.join(self.temp_dir.name, "test_state.db")
    self.env_patcher = mock.patch.dict(
        os.environ, {"FRACTAL_DB_PATH": self.db_path}
    )
    self.env_patcher.start()

  def tearDown(self):
    self.env_patcher.stop()
    self.temp_dir.cleanup()
    super().tearDown()

  def _run_cli(self, argv):
    """Executes fractal_rewrite_cli.main(argv) and returns parsed JSON stdout."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      fractal_rewrite_cli.main(argv)
    output = buf.getvalue().strip()
    if not output:
      return None
    return json.loads(output)

  def _init_default_db(self):
    """Initializes a standard database for tests."""
    return self._run_cli([
        "init",
        "--prompt=Rewrite C++ parser to Rust",
        "--source-target=//foo/bar:parser",
        "--target-lang=rust",
    ])

  def test_init_creates_schema_and_stages(self):
    res = self._init_default_db()
    self.assertEqual(res["status"], "initialized")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT stage_id, stage_name, status FROM stages ORDER BY stage_id"
    )
    stages = cur.fetchall()
    self.assertLen(stages, 4)
    self.assertEqual(stages[0]["stage_id"], 1)
    self.assertEqual(stages[0]["status"], "IN_PROGRESS")
    self.assertEqual(stages[1]["status"], "PENDING")

    cur.execute("SELECT value FROM metadata WHERE key = 'target_lang'")
    self.assertEqual(cur.fetchone()["value"], "rust")
    conn.close()

  def test_register_symbol_and_batch_import_symbols(self):
    self._init_default_db()
    res = self._run_cli([
        "register-symbol",
        "--symbol=foo::ParseHeader",
        "--source-file=foo/parser.cc",
        "--line-start=10",
        "--line-end=50",
        "--tier=0",
        "--target-file=rust/parser.rs",
        "--target-symbol=rust_parser::parse_header",
    ])
    self.assertEqual(res["status"], "ok")
    self.assertEqual(res["symbol"], "foo::ParseHeader")

    symbols_json = [
        {
            "source_symbol": "foo::ParseBody",
            "source_file": "foo/parser.cc",
            "source_line_start": 51,
            "source_line_end": 120,
            "target_symbol": "rust_parser::parse_body",
            "target_file": "rust/parser.rs",
            "tier": 1,
            "status": "mapped",
        },
        {
            "source_symbol": "foo::ParseHeader",
            "source_file": "foo/parser.cc",
            "source_line_start": 12,
            "source_line_end": 52,
            "target_file": "rust/parser_v2.rs",
            "tier": 0,
            "status": "mapped",
        },
    ]
    json_path = os.path.join(self.temp_dir.name, "symbols.json")
    with open(json_path, "w", encoding="utf-8") as f:
      json.dump(symbols_json, f)

    batch_res = self._run_cli(["batch-import-symbols", f"--file={json_path}"])
    self.assertEqual(batch_res["imported_symbols"], 2)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM nodes")
    self.assertEqual(cur.fetchone()[0], 2)
    cur.execute(
        "SELECT target_file FROM nodes WHERE source_symbol = 'foo::ParseHeader'"
    )
    self.assertEqual(cur.fetchone()["target_file"], "rust/parser_v2.rs")
    cur.execute(
        "SELECT source_line_start, source_line_end, target_file,"
        " target_symbol FROM isomorphism_map WHERE source_symbol ="
        " 'foo::ParseHeader'"
    )
    iso = cur.fetchone()
    self.assertEqual(iso["source_line_start"], 12)
    self.assertEqual(iso["source_line_end"], 52)
    self.assertEqual(iso["target_file"], "rust/parser_v2.rs")
    cur.execute(
        "SELECT target_symbol FROM isomorphism_map WHERE source_symbol ="
        " 'foo::ParseBody'"
    )
    self.assertEqual(cur.fetchone()["target_symbol"], "rust_parser::parse_body")
    conn.close()

  def test_add_edge_and_compute_topology_dag_and_scc(self):
    self._init_default_db()
    for sym in ["sym::A", "sym::B", "sym::C", "sym::D"]:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=src.cc",
          "--line-start=1",
          "--line-end=10",
      ])

    # A -> B -> C, and C <-> D mutual recursion cycle (SCC)
    self._run_cli(
        ["add-edge", "--parent-symbol=sym::A", "--child-symbol=sym::B"]
    )
    edges_json = [
        {"parent_symbol": "sym::B", "child_symbol": "sym::C"},
        {"parent_symbol": "sym::C", "child_symbol": "sym::D"},
        {"parent_symbol": "sym::D", "child_symbol": "sym::C"},
    ]
    edges_path = os.path.join(self.temp_dir.name, "edges.json")
    with open(edges_path, "w", encoding="utf-8") as f:
      json.dump(edges_json, f)

    self._run_cli(["batch-import-edges", f"--file={edges_path}"])
    topo_res = self._run_cli(["compute-topology"])
    self.assertEqual(topo_res["status"], "topology_computed")
    self.assertEqual(topo_res["total_nodes"], 4)
    self.assertEqual(topo_res["total_sccs"], 3)
    self.assertEqual(topo_res["cyclic_sccs"], 1)
    self.assertEqual(topo_res["cyclic_scc_groups"], [["sym::C", "sym::D"]])
    self.assertEqual(topo_res["max_tier"], 2)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT source_symbol, tier FROM nodes")
    tiers = {row["source_symbol"]: row["tier"] for row in cur.fetchall()}
    conn.close()

    self.assertEqual(
        tiers,
        {"sym::A": 0, "sym::B": 1, "sym::C": 2, "sym::D": 2},
    )

  def test_progressive_review_two_pass_rule_and_streak_reset(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=sym::Leaf",
        "--source-file=leaf.cc",
        "--line-start=1",
        "--line-end=20",
    ])
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes WHERE source_symbol = 'sym::Leaf'")
    node_id = cur.fetchone()["node_id"]
    conn.close()

    pass_res = self._run_cli(["pass-node", f"--node-id={node_id}"])
    self.assertEqual(pass_res["status"], "PROGRESSIVE_REVIEW")

    r1 = self._run_cli([
        "record-review",
        f"--node-id={node_id}",
        "--status=CLEAN",
        "--notes=Pass 1 clean",
    ])
    self.assertEqual(r1["new_review_streak"], 1)
    self.assertEqual(r1["node_status"], "PROGRESSIVE_REVIEW")

    r2 = self._run_cli([
        "record-review",
        f"--node-id={node_id}",
        "--status=FIXED_ISSUES",
        "--notes=Fixed boundary check",
    ])
    self.assertEqual(r2["new_review_streak"], 0)
    self.assertEqual(r2["node_status"], "PROGRESSIVE_REVIEW")

    self._run_cli([
        "record-review",
        f"--node-id={node_id}",
        "--status=CLEAN",
        "--notes=Pass 1 after fix",
    ])
    r4 = self._run_cli([
        "record-review",
        f"--node-id={node_id}",
        "--status=CLEAN",
        "--notes=Pass 2 after fix",
    ])
    self.assertEqual(r4["new_review_streak"], 2)
    self.assertEqual(r4["node_status"], "COMPLETED")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT pass_number, review_status FROM reviews WHERE node_id = ?"
        " ORDER BY review_id",
        (node_id,),
    )
    reviews = [(r["pass_number"], r["review_status"]) for r in cur.fetchall()]
    conn.close()
    self.assertEqual(
        reviews,
        [
            (1, "CLEAN"),
            (2, "FIXED_ISSUES"),
            (1, "CLEAN"),
            (2, "CLEAN"),
        ],
    )

  def test_fail_node_retry_limit_and_status_reporting(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=sym::Flaky",
        "--source-file=flaky.cc",
        "--line-start=1",
        "--line-end=10",
    ])
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes WHERE source_symbol = 'sym::Flaky'")
    node_id = cur.fetchone()["node_id"]
    conn.close()

    self._run_cli(
        ["fail-node", f"--node-id={node_id}", "--error=Compile err 1"]
    )
    self._run_cli(
        ["fail-node", f"--node-id={node_id}", "--error=Compile err 2"]
    )
    status_res = self._run_cli(["status"])
    self.assertEqual(status_res["node_counts"].get("PENDING"), 1)
    self.assertNotIn("failed_nodes", status_res)
    self.assertEqual(status_res["review_streaks"], {"0": 1})
    self.assertEqual(status_res["isomorphism_coverage_ratio"], 1.0)

    self._run_cli(["fail-node", f"--node-id={node_id}", "--error=Fatal err 3"])
    status_no_flag = self._run_cli(["status"])
    self.assertEqual(status_no_flag["node_counts"].get("FAILED"), 1)
    self.assertNotIn("failed_nodes", status_no_flag)

    status_failed = self._run_cli(["status", "--show-failed"])
    self.assertEqual(status_failed["node_counts"].get("FAILED"), 1)
    self.assertLen(status_failed["failed_nodes"], 1)
    self.assertEqual(status_failed["failed_nodes"][0]["node_id"], node_id)
    self.assertEqual(
        status_failed["failed_nodes"][0]["source_symbol"], "sym::Flaky"
    )
    self.assertEqual(
        status_failed["failed_nodes"][0]["last_error"], "Fatal err 3"
    )

  def test_stage_advancement_and_next_dispatch(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=sym::Core",
        "--source-file=core.cc",
        "--line-start=1",
        "--line-end=10",
        "--status=mapped",
    ])

    adv1 = self._run_cli(["advance-stage"])
    self.assertEqual(adv1["active_stage"], 2)

    next_s2 = self._run_cli(["next"])
    self.assertEqual(next_s2["active_stage"], 2)

    self._run_cli([
        "register-oracle",
        "--name=core_oracle",
        "--type=ffi_micro_oracle",
        "--cmd=bazel test //foo:oracle_test",
        "--tier=0",
    ])
    adv2 = self._run_cli(["advance-stage"])
    self.assertEqual(adv2["active_stage"], 3)

    next_s3 = self._run_cli(["next"])
    self.assertEqual(next_s3["active_stage"], 3)
    subagents = next_s3["dispatch_payload"]["Subagents"]
    self.assertLen(subagents, 1)
    self.assertIn("Topological Builder", subagents[0]["Role"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT status FROM nodes WHERE source_symbol = 'sym::Core'")
    self.assertEqual(cur.fetchone()["status"], "IN_PROGRESS")
    conn.close()

  def test_triage_tests_stdin_and_resolve_bug_and_converge(self):
    self._init_default_db()
    fake_stdin = io.StringIO("FAILED: assertion left == right at line 42\n")
    with mock.patch("sys.stdin", fake_stdin):
      triage_res = self._run_cli([
          "triage-tests",
          "--test-target=//foo:bar_test",
      ])
    self.assertEqual(triage_res["status"], "triaged")
    self.assertIn("assertion left == right", triage_res["error_signature"])

    conv1 = self._run_cli(["converge"])
    self.assertFalse(conv1["converged"])
    self.assertEqual(conv1["open_triage_bugs"], 1)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT bug_id FROM triage_queue LIMIT 1")
    bug_id = cur.fetchone()["bug_id"]
    conn.close()

    self._run_cli([
        "resolve-bug",
        f"--bug-id={bug_id}",
        "--module-path=rust/parser.rs",
        "--rule-summary=Always handle empty slice before indexing",
        "--source-ref=parser.cc:42",
    ])

    bench_res = self._run_cli([
        "record-benchmark",
        "--name=BM_Parse",
        "--hotspot=foo::Parse",
        "--baseline=150.0",
        "--current=120.5",
        "--unit=ns/op",
        "--notes=20% speedup",
    ])
    self.assertEqual(bench_res["status"], "recorded_benchmark")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT status, resolution_notes FROM triage_queue WHERE bug_id = ?",
        (bug_id,),
    )
    t_row = cur.fetchone()
    self.assertEqual(t_row["status"], "RESOLVED")
    self.assertEqual(
        t_row["resolution_notes"], "Always handle empty slice before indexing"
    )
    cur.execute("SELECT module_path, rule_summary FROM invariants")
    inv = cur.fetchone()
    self.assertEqual(inv["module_path"], "rust/parser.rs")
    self.assertEqual(
        inv["rule_summary"], "Always handle empty slice before indexing"
    )
    cur.execute("SELECT baseline_metric, current_metric FROM benchmarks")
    bench = cur.fetchone()
    self.assertEqual(bench["baseline_metric"], 150.0)
    self.assertEqual(bench["current_metric"], 120.5)
    conn.close()

    self._run_cli([
        "register-symbol",
        "--symbol=foo::Parse",
        "--source-file=parser.cc",
        "--line-start=1",
        "--line-end=10",
        "--status=mapped",
    ])
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes LIMIT 1")
    nid = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={nid}"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])

    self._run_cli([
        "register-oracle",
        "--name=parse_oracle",
        "--type=black_box_cli",
        "--cmd=bazel test //foo:parse_test",
    ])
    conv2 = self._run_cli(["converge"])
    self.assertEqual(
        conv2,
        {
            "converged": True,
            "open_triage_bugs": 0,
            "unverified_nodes": 0,
            "unmapped_symbols": 0,
            "registered_oracles": [{
                "oracle_name": "parse_oracle",
                "test_command": "bazel test //foo:parse_test",
            }],
        },
    )

  def test_advance_stage_exit_gate_failures_and_terminal_completion(self):
    self._init_default_db()
    err1 = self._run_cli(["advance-stage"])
    self.assertEqual(err1["status"], "error")

    self._run_cli([
        "register-symbol",
        "--symbol=sym::Unmapped",
        "--source-file=u.cc",
        "--line-start=1",
        "--line-end=5",
        "--status=unmapped",
    ])
    err2 = self._run_cli(["advance-stage"])
    self.assertEqual(err2["status"], "error")

    self._run_cli([
        "register-symbol",
        "--symbol=sym::Unmapped",
        "--source-file=u.cc",
        "--line-start=1",
        "--line-end=5",
        "--status=mapped",
    ])
    adv1 = self._run_cli(["advance-stage"])
    self.assertEqual(adv1["active_stage"], 2)

    err_s2 = self._run_cli(["advance-stage"])
    self.assertEqual(err_s2["status"], "error")

    self._run_cli([
        "register-oracle",
        "--name=o1",
        "--type=black_box_cli",
        "--cmd=true",
    ])
    adv2 = self._run_cli(["advance-stage"])
    self.assertEqual(adv2["active_stage"], 3)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes LIMIT 1")
    nid = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={nid}"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    err_s3 = self._run_cli(["advance-stage"])
    self.assertEqual(err_s3["status"], "error")

    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    adv3 = self._run_cli(["advance-stage"])
    self.assertEqual(adv3["active_stage"], 4)

    # Stage 4 with empty triage_queue cannot advance until triaged
    err_s4_empty = self._run_cli(["advance-stage"])
    self.assertEqual(err_s4_empty["status"], "error")

    self._run_cli([
        "triage-tests",
        "--test-target=//foo:gate_test",
        "--error-signature=Gate failure",
    ])
    err_s4 = self._run_cli(["advance-stage"])
    self.assertEqual(err_s4["status"], "error")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT bug_id FROM triage_queue LIMIT 1")
    bid = cur.fetchone()["bug_id"]
    conn.close()
    self._run_cli([
        "resolve-bug",
        f"--bug-id={bid}",
        "--module-path=m.rs",
        "--rule-summary=Rule",
        "--source-ref=m.cc:1",
    ])

    adv4 = self._run_cli(["advance-stage"])
    self.assertEqual(adv4["status"], "all_stages_complete")

    self.assertEqual(
        self._run_cli(["status"])["stage_status"], "all_stages_complete"
    )
    self.assertEqual(self._run_cli(["next"])["status"], "all_stages_complete")
    self.assertEqual(
        self._run_cli(["advance-stage"])["status"], "all_stages_complete"
    )

  def test_stage_3_next_dispatch_prioritization_and_dependency_blocking(self):
    self._init_default_db()
    for sym in ["sym::Parent", "sym::Child", "sym::ReviewMe"]:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=f.cc",
          "--line-start=1",
          "--line-end=10",
          "--status=mapped",
      ])
    self._run_cli([
        "add-edge",
        "--parent-symbol=sym::Parent",
        "--child-symbol=sym::Child",
    ])
    self._run_cli(["compute-topology"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT node_id FROM nodes WHERE source_symbol = 'sym::ReviewMe'"
    )
    rev_id = cur.fetchone()["node_id"]
    cur.execute("SELECT node_id FROM nodes WHERE source_symbol = 'sym::Parent'")
    parent_id = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={rev_id}"])

    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=o1",
        "--type=black_box_cli",
        "--cmd=true",
    ])
    self._run_cli(["advance-stage"])

    next_p1 = self._run_cli(["next", "--limit=1"])
    subagents_p1 = next_p1["dispatch_payload"]["Subagents"]
    self.assertLen(subagents_p1, 1)
    self.assertEqual(
        subagents_p1[0]["Role"], "Progressive Rewrite Reviewer (Pass 1/2)"
    )
    self.assertIn("sym::ReviewMe", subagents_p1[0]["Prompt"])

    # Pass 1 recorded, the node is dispatched again for pass 2.
    self._run_cli(["record-review", f"--node-id={rev_id}", "--status=CLEAN"])

    next_all = self._run_cli(["next", "--limit=5"])
    subagents_all = next_all["dispatch_payload"]["Subagents"]
    self.assertLen(subagents_all, 2)
    self.assertEqual(
        subagents_all[0]["Role"], "Progressive Rewrite Reviewer (Pass 2/2)"
    )
    self.assertEqual(subagents_all[1]["Role"], "Topological Builder (Tier 0)")

    prompts = [s["Prompt"] for s in subagents_all]
    self.assertTrue(any("sym::Parent" in p for p in prompts))
    self.assertFalse(any("sym::Child" in p for p in prompts))

    self._run_cli(["pass-node", f"--node-id={parent_id}"])
    self._run_cli(["record-review", f"--node-id={parent_id}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={parent_id}", "--status=CLEAN"])
    next_unblocked = self._run_cli(["next", "--limit=5"])
    prompts_unblocked = [
        s["Prompt"] for s in next_unblocked["dispatch_payload"]["Subagents"]
    ]
    self.assertTrue(any("sym::Child" in p for p in prompts_unblocked))

  def test_stage_1_and_stage_4_next_dispatch(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=sym::UnmappedSym",
        "--source-file=a.cc",
        "--line-start=1",
        "--line-end=10",
        "--status=unmapped",
    ])

    next_s1 = self._run_cli(["next"])
    self.assertEqual(next_s1["active_stage"], 1)
    self.assertEqual(
        next_s1["dispatch_payload"]["Subagents"][0]["Role"],
        "Static Analysis & Isomorphism Mapper",
    )

    self._run_cli([
        "register-symbol",
        "--symbol=sym::UnmappedSym",
        "--source-file=a.cc",
        "--line-start=1",
        "--line-end=10",
        "--status=mapped",
    ])
    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=o1",
        "--type=black_box_cli",
        "--cmd=true",
    ])
    self._run_cli(["advance-stage"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes LIMIT 1")
    nid = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={nid}"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    self._run_cli(["advance-stage"])

    self._run_cli([
        "triage-tests",
        "--test-target=//foo:fail_test",
        "--error-signature=Segfault at 0x0",
    ])
    next_s4 = self._run_cli(["next"])
    self.assertEqual(next_s4["active_stage"], 4)
    self.assertEqual(
        next_s4["dispatch_payload"]["Subagents"][0]["Role"],
        "Differential Debugger",
    )
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT status FROM triage_queue LIMIT 1")
    self.assertEqual(cur.fetchone()["status"], "IN_PROGRESS")
    conn.close()

  def test_batch_import_symbols_and_edges_from_stdin(self):
    self._init_default_db()
    syms_stdin = io.StringIO(
        json.dumps([
            {
                "symbol": "stdin::X",
                "source_file": "x.cc",
                "line_start": 1,
                "line_end": 10,
            },
            {
                "symbol": "stdin::Y",
                "source_file": "y.cc",
                "line_start": 1,
                "line_end": 10,
            },
        ])
    )
    with mock.patch("sys.stdin", syms_stdin):
      res_s = self._run_cli(["batch-import-symbols"])
    self.assertEqual(res_s["imported_symbols"], 2)

    edges_stdin = io.StringIO(
        json.dumps([{"parent_symbol": "stdin::X", "child_symbol": "stdin::Y"}])
    )
    with mock.patch("sys.stdin", edges_stdin):
      res_e = self._run_cli(["batch-import-edges"])
    self.assertEqual(res_e["imported_edges"], 1)

  def test_record_review_missing_node_and_triage_tests_fallbacks(self):
    self._init_default_db()
    missing_rev = self._run_cli([
        "record-review",
        "--node-id=99999",
        "--status=CLEAN",
    ])
    self.assertEqual(missing_rev["status"], "error")

    t_explicit = self._run_cli([
        "triage-tests",
        "--test-target=//a:b",
        "--error-signature=Explicit error message",
    ])
    self.assertEqual(t_explicit["error_signature"], "Explicit error message")

    mock_stdin = mock.MagicMock()
    mock_stdin.isatty.return_value = True
    with mock.patch("sys.stdin", mock_stdin):
      t_tty = self._run_cli(["triage-tests", "--test-target=//a:c"])
    self.assertEqual(t_tty["error_signature"], "Test failure recorded")

  def test_compute_topology_diamond_self_loop_and_disconnected_components(self):
    self._init_default_db()
    symbols = ["A", "B", "C", "D", "E", "S", "X", "Y"]
    for sym in symbols:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=graph.cc",
          "--line-start=1",
          "--line-end=10",
      ])

    edges = [
        {"parent_symbol": "A", "child_symbol": "B"},
        {"parent_symbol": "B", "child_symbol": "D"},
        {"parent_symbol": "A", "child_symbol": "C"},
        {"parent_symbol": "C", "child_symbol": "E"},
        {"parent_symbol": "E", "child_symbol": "D"},
        {"parent_symbol": "S", "child_symbol": "S"},
        {"parent_symbol": "X", "child_symbol": "Y"},
    ]
    for e in edges:
      self._run_cli([
          "add-edge",
          f"--parent-symbol={e['parent_symbol']}",
          f"--child-symbol={e['child_symbol']}",
      ])

    topo_res = self._run_cli(["compute-topology"])
    self.assertEqual(topo_res["total_nodes"], 8)
    self.assertEqual(topo_res["total_sccs"], 8)
    self.assertEqual(topo_res["cyclic_sccs"], 0)
    self.assertEqual(topo_res["max_tier"], 3)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT source_symbol, tier FROM nodes")
    tiers = {r["source_symbol"]: r["tier"] for r in cur.fetchall()}
    conn.close()

    self.assertEqual(
        tiers,
        {
            "A": 0,
            "B": 1,
            "C": 1,
            "E": 2,
            "D": 3,
            "S": 0,
            "X": 0,
            "Y": 1,
        },
    )

  def test_status_reporting_streaks_coverage_ratio_and_stage_status(self):
    self._init_default_db()
    s0 = self._run_cli(["status"])
    self.assertEqual(s0["isomorphism_coverage_ratio"], 1.0)
    self.assertEqual(s0["stage_status"], "in_progress")

    self._run_cli([
        "register-symbol",
        "--symbol=s1",
        "--source-file=a.cc",
        "--line-start=1",
        "--line-end=5",
        "--status=mapped",
    ])
    self._run_cli([
        "register-symbol",
        "--symbol=s2",
        "--source-file=a.cc",
        "--line-start=6",
        "--line-end=10",
        "--status=unmapped",
    ])
    self._run_cli([
        "register-symbol",
        "--symbol=s3",
        "--source-file=a.cc",
        "--line-start=11",
        "--line-end=15",
        "--status=unmapped",
    ])

    s1 = self._run_cli(["status"])
    self.assertEqual(s1["isomorphism_coverage_ratio"], 0.3333)
    self.assertEqual(s1["stage_status"], "in_progress")

    self._run_cli([
        "register-symbol",
        "--symbol=s2",
        "--source-file=a.cc",
        "--line-start=6",
        "--line-end=10",
        "--status=mapped",
    ])
    self._run_cli([
        "register-symbol",
        "--symbol=s3",
        "--source-file=a.cc",
        "--line-start=11",
        "--line-end=15",
        "--status=mapped",
    ])
    s2 = self._run_cli(["status"])
    self.assertEqual(s2["isomorphism_coverage_ratio"], 1.0)
    self.assertEqual(s2["stage_status"], "stage_complete")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes ORDER BY node_id")
    nids = [r["node_id"] for r in cur.fetchall()]
    conn.close()

    self._run_cli(["pass-node", f"--node-id={nids[1]}"])
    self._run_cli(["record-review", f"--node-id={nids[1]}", "--status=CLEAN"])
    self._run_cli(["pass-node", f"--node-id={nids[2]}"])
    self._run_cli(["record-review", f"--node-id={nids[2]}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={nids[2]}", "--status=CLEAN"])

    s3 = self._run_cli(["status"])
    self.assertEqual(s3["review_streaks"], {"0": 1, "1": 1, "2": 1})

  def test_register_oracle_upsert_and_converge_with_unverified_nodes(self):
    self._init_default_db()
    self._run_cli([
        "register-oracle",
        "--name=diff_oracle",
        "--type=black_box_cli",
        "--cmd=bazel test //old:cmd",
        "--tier=0",
    ])
    self._run_cli([
        "register-oracle",
        "--name=diff_oracle",
        "--type=ffi_micro_oracle",
        "--cmd=bazel test //new:cmd",
        "--tier=2",
    ])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT COUNT(*), oracle_type, test_command, target_tier FROM"
        " test_oracles"
    )
    row = cur.fetchone()
    self.assertEqual(row[0], 1)
    self.assertEqual(row["oracle_type"], "ffi_micro_oracle")
    self.assertEqual(row["test_command"], "bazel test //new:cmd")
    self.assertEqual(row["target_tier"], 2)

    self._run_cli([
        "register-symbol",
        "--symbol=sym::Unverified",
        "--source-file=u.cc",
        "--line-start=1",
        "--line-end=10",
    ])
    cur.execute("SELECT node_id FROM nodes LIMIT 1")
    nid = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={nid}"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])

    c1 = self._run_cli(["converge"])
    self.assertFalse(c1["converged"])
    self.assertEqual(c1["unverified_nodes"], 1)

    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    c2 = self._run_cli(["converge"])
    self.assertTrue(c2["converged"])
    self.assertEqual(c2["unverified_nodes"], 0)

  def test_triage_tests_truncation_and_nonexistent_edge_handling(self):
    self._init_default_db()
    long_error = "E" * 400
    fake_stdin = io.StringIO(long_error)
    with mock.patch("sys.stdin", fake_stdin):
      t_res = self._run_cli(["triage-tests", "--test-target=//foo:trunc_test"])
    self.assertLen(t_res["error_signature"], 300)

    self._run_cli([
        "add-edge",
        "--parent-symbol=ghost::A",
        "--child-symbol=ghost::B",
    ])
    edges_stdin = io.StringIO(
        json.dumps([{"parent_symbol": "ghost::C", "child_symbol": "ghost::D"}])
    )
    with mock.patch("sys.stdin", edges_stdin):
      b_res = self._run_cli(["batch-import-edges"])
    self.assertEqual(b_res["imported_edges"], 0)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM edges")
    self.assertEqual(cur.fetchone()[0], 0)
    conn.close()

  def test_compute_topology_empty_db_and_connected_sccs_dag(self):
    self._init_default_db()
    empty_topo = self._run_cli(["compute-topology"])
    self.assertEqual(empty_topo["total_nodes"], 0)
    self.assertEqual(empty_topo["total_sccs"], 0)
    self.assertEqual(empty_topo["cyclic_sccs"], 0)
    self.assertEqual(empty_topo["max_tier"], 0)

    for sym in ["A", "B", "C", "D"]:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=scc.cc",
          "--line-start=1",
          "--line-end=5",
      ])
    edges = [
        {"parent_symbol": "A", "child_symbol": "B"},
        {"parent_symbol": "B", "child_symbol": "A"},
        {"parent_symbol": "B", "child_symbol": "C"},
        {"parent_symbol": "C", "child_symbol": "D"},
        {"parent_symbol": "D", "child_symbol": "C"},
    ]
    for e in edges:
      self._run_cli([
          "add-edge",
          f"--parent-symbol={e['parent_symbol']}",
          f"--child-symbol={e['child_symbol']}",
      ])

    topo = self._run_cli(["compute-topology"])
    self.assertEqual(topo["total_nodes"], 4)
    self.assertEqual(topo["total_sccs"], 2)
    self.assertEqual(topo["cyclic_sccs"], 2)
    self.assertEqual(topo["max_tier"], 1)

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT source_symbol, tier FROM nodes")
    tiers = {r["source_symbol"]: r["tier"] for r in cur.fetchall()}
    conn.close()
    self.assertEqual(tiers, {"A": 0, "B": 0, "C": 1, "D": 1})

  def test_init_idempotency_preserves_stage_progress_and_updates_metadata(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=sym::S1",
        "--source-file=s1.cc",
        "--line-start=1",
        "--line-end=10",
        "--status=mapped",
    ])
    self._run_cli(["advance-stage"])

    self._run_cli([
        "init",
        "--prompt=Updated Prompt",
        "--source-target=//new/target:lib",
        "--target-lang=go",
    ])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT value FROM metadata WHERE key = 'target_lang'")
    self.assertEqual(cur.fetchone()["value"], "go")
    cur.execute("SELECT status FROM stages WHERE stage_id = 1")
    self.assertEqual(cur.fetchone()["status"], "COMPLETED")
    cur.execute("SELECT status FROM stages WHERE stage_id = 2")
    self.assertEqual(cur.fetchone()["status"], "IN_PROGRESS")
    conn.close()

  def test_next_limit_enforcement_and_ordering_in_stage_1_and_stage_4(self):
    self._init_default_db()
    for i in range(3):
      self._run_cli([
          "register-symbol",
          f"--symbol=unmapped::{i}",
          "--source-file=u.cc",
          "--line-start=1",
          "--line-end=5",
          "--status=unmapped",
      ])
    s1_next = self._run_cli(["next", "--limit=2"])
    self.assertEqual(s1_next["dispatched_count"], 2)

    for i in range(3):
      self._run_cli([
          "register-symbol",
          f"--symbol=unmapped::{i}",
          "--source-file=u.cc",
          "--line-start=1",
          "--line-end=5",
          "--status=mapped",
      ])
    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=o1",
        "--type=black_box_cli",
        "--cmd=true",
    ])
    self._run_cli(["advance-stage"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes")
    for row in cur.fetchall():
      nid = row["node_id"]
      self._run_cli(["pass-node", f"--node-id={nid}"])
      self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
      self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    self._run_cli(["advance-stage"])

    cur.execute(
        "INSERT INTO triage_queue (test_name, error_signature, failing_tier)"
        " VALUES ('//t:tier2', 'sig2', 2)"
    )
    cur.execute(
        "INSERT INTO triage_queue (test_name, error_signature, failing_tier)"
        " VALUES ('//t:tier0', 'sig0', 0)"
    )
    cur.execute(
        "INSERT INTO triage_queue (test_name, error_signature, failing_tier)"
        " VALUES ('//t:tier1', 'sig1', 1)"
    )
    conn.commit()
    conn.close()

    s4_next = self._run_cli(["next", "--limit=2"])
    self.assertEqual(s4_next["dispatched_count"], 2)
    prompts = [s["Prompt"] for s in s4_next["dispatch_payload"]["Subagents"]]
    self.assertIn("//t:tier0", prompts[0])
    self.assertIn("//t:tier1", prompts[1])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT status FROM triage_queue WHERE test_name = '//t:tier2'")
    self.assertEqual(cur.fetchone()["status"], "PENDING")
    conn.close()

  def test_stage_3_next_mixed_priority_partial_limit_and_status_transitions(
      self,
  ):
    self._init_default_db()
    for sym, tier in [
        ("rev::T0", 0),
        ("rev::T1", 1),
        ("pend::T0", 0),
        ("pend::T1", 1),
    ]:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=m.cc",
          "--line-start=1",
          "--line-end=10",
          f"--tier={tier}",
          "--status=mapped",
      ])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT node_id FROM nodes WHERE source_symbol IN ('rev::T0',"
        " 'rev::T1')"
    )
    for r in cur.fetchall():
      self._run_cli(["pass-node", f"--node-id={r['node_id']}"])
    conn.close()

    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=o1",
        "--type=black_box_cli",
        "--cmd=true",
    ])
    self._run_cli(["advance-stage"])

    res = self._run_cli(["next", "--limit=3"])
    self.assertEqual(res["dispatched_count"], 3)
    subagents = res["dispatch_payload"]["Subagents"]
    self.assertEqual(
        subagents[0]["Role"], "Progressive Rewrite Reviewer (Pass 1/2)"
    )
    self.assertEqual(
        subagents[1]["Role"], "Progressive Rewrite Reviewer (Pass 1/2)"
    )
    self.assertEqual(subagents[2]["Role"], "Topological Builder (Tier 0)")
    self.assertIn("pend::T0", subagents[2]["Prompt"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT status FROM nodes WHERE source_symbol = 'pend::T0'")
    self.assertEqual(cur.fetchone()["status"], "IN_PROGRESS")
    cur.execute("SELECT status FROM nodes WHERE source_symbol = 'pend::T1'")
    self.assertEqual(cur.fetchone()["status"], "PENDING")
    conn.close()

  def test_add_edge_idempotency_and_all_register_oracle_types(self):
    self._init_default_db()
    for sym in ["idemp::A", "idemp::B"]:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=i.cc",
          "--line-start=1",
          "--line-end=5",
      ])

    self._run_cli(
        ["add-edge", "--parent-symbol=idemp::A", "--child-symbol=idemp::B"]
    )
    self._run_cli(
        ["add-edge", "--parent-symbol=idemp::A", "--child-symbol=idemp::B"]
    )
    edges_stdin = io.StringIO(
        json.dumps([{"parent_symbol": "idemp::A", "child_symbol": "idemp::B"}])
    )
    with mock.patch("sys.stdin", edges_stdin):
      self._run_cli(["batch-import-edges"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM edges")
    self.assertEqual(cur.fetchone()[0], 1)

    for otype in ["white_box_probe", "fuzz", "rpc_replay"]:
      self._run_cli([
          "register-oracle",
          f"--name=oracle_{otype}",
          f"--type={otype}",
          "--cmd=true",
      ])
    cur.execute("SELECT oracle_type FROM test_oracles ORDER BY oracle_type")
    types = [r["oracle_type"] for r in cur.fetchall()]
    conn.close()
    self.assertEqual(types, ["fuzz", "rpc_replay", "white_box_probe"])

  def test_resolve_bug_resolution_notes_and_whitespace_stdin_triage(self):
    self._init_default_db()
    ws_stdin = io.StringIO("   \n\t  \n ")
    with mock.patch("sys.stdin", ws_stdin):
      t_res = self._run_cli(["triage-tests", "--test-target=//foo:ws_test"])
    self.assertEqual(t_res["error_signature"], "Test failure recorded")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT bug_id FROM triage_queue LIMIT 1")
    bug_id = cur.fetchone()["bug_id"]
    conn.close()

    self._run_cli([
        "resolve-bug",
        f"--bug-id={bug_id}",
        "--module-path=foo/ws.rs",
        "--rule-summary=Fix null pointer dereference",
        "--source-ref=ws.cc:10",
    ])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT status, resolution_notes FROM triage_queue WHERE bug_id = ?",
        (bug_id,),
    )
    row = cur.fetchone()
    conn.close()
    self.assertEqual(row["status"], "RESOLVED")
    self.assertEqual(row["resolution_notes"], "Fix null pointer dereference")

  def test_configure_db_updates_verification_cmd_and_domain_prompt(self):
    self._init_default_db()
    conf = self._run_cli([
        "configure",
        "--verification-cmd=bazel test //new/target:all",
        "--domain-prompt=Use zero-allocation slice views",
    ])
    self.assertEqual(conf["status"], "configured")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    self.assertEqual(
        fractal_rewrite_cli.get_metadata(cur, "verification_cmd"),
        "bazel test //new/target:all",
    )
    self.assertEqual(
        fractal_rewrite_cli.get_metadata(cur, "domain_prompt"),
        "Use zero-allocation slice views",
    )
    conn.close()

  def test_stage_4_empty_triage_dispatches_test_runner_and_all_passed(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=sym::One",
        "--source-file=one.cc",
        "--line-start=1",
        "--line-end=10",
        "--status=mapped",
    ])
    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=o1",
        "--type=black_box_cli",
        "--cmd=bazel test //foo:oracle",
    ])
    self._run_cli(["advance-stage"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT node_id FROM nodes LIMIT 1")
    nid = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={nid}"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    self._run_cli(["advance-stage"])

    # In Stage 4 with empty triage_queue, next should dispatch the Stage 4A
    # test runner.
    next_s4 = self._run_cli(["next"])
    self.assertEqual(next_s4["active_stage"], 4)
    self.assertEqual(next_s4["dispatched_count"], 1)
    self.assertEqual(
        next_s4["dispatch_payload"]["Subagents"][0]["Role"],
        "Differential Test Suite Runner & Triage",
    )

    # Mark all tests passed
    all_pass = self._run_cli(["triage-tests", "--all-passed"])
    self.assertEqual(all_pass["status"], "all_tests_passed")

    adv4 = self._run_cli(["advance-stage"])
    self.assertEqual(adv4["status"], "all_stages_complete")

  def test_fail_bug_retry_limit_and_failed_blockers_reporting(self):
    self._init_default_db()
    self._run_cli([
        "triage-tests",
        "--test-target=//foo:buggy_test",
        "--error-signature=Assertion failed",
    ])
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT bug_id FROM triage_queue LIMIT 1")
    bug_id = cur.fetchone()["bug_id"]
    conn.close()

    self._run_cli(["fail-bug", f"--bug-id={bug_id}", "--error=Attempt 1"])
    self._run_cli(["fail-bug", f"--bug-id={bug_id}", "--error=Attempt 2"])
    self._run_cli(["fail-bug", f"--bug-id={bug_id}", "--error=Attempt 3"])

    status_failed = self._run_cli(["status", "--show-failed"])
    self.assertEqual(status_failed["triage_counts"].get("FAILED"), 1)
    self.assertLen(status_failed["failed_bugs"], 1)
    self.assertEqual(status_failed["failed_bugs"][0]["bug_id"], bug_id)

  def test_converge_rejects_empty_database(self):
    self._init_default_db()
    conv = self._run_cli(["converge"])
    self.assertFalse(conv["converged"])

  def test_stage_3_cyclic_scc_no_deadlock_on_dispatch(self):
    self._init_default_db()
    for sym in ["expr::Tokenize", "expr::ParseFactor", "expr::ParseTerm"]:
      self._run_cli([
          "register-symbol",
          f"--symbol={sym}",
          "--source-file=eval.cc",
          "--line-start=1",
          "--line-end=20",
          "--status=mapped",
      ])
    self._run_cli([
        "add-edge",
        "--parent-symbol=expr::Tokenize",
        "--child-symbol=expr::ParseFactor",
    ])
    self._run_cli([
        "add-edge",
        "--parent-symbol=expr::ParseFactor",
        "--child-symbol=expr::ParseTerm",
    ])
    self._run_cli([
        "add-edge",
        "--parent-symbol=expr::ParseTerm",
        "--child-symbol=expr::ParseFactor",
    ])
    topo = self._run_cli(["compute-topology"])
    self.assertEqual(topo["cyclic_sccs"], 1)

    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=expr_oracle",
        "--type=ffi_micro_oracle",
        "--cmd=cargo test",
    ])
    self._run_cli(["advance-stage"])

    # Tier 0 (Tokenize) should be dispatched first
    next_t0 = self._run_cli(["next", "--limit=5"])
    subs_t0 = next_t0["dispatch_payload"]["Subagents"]
    self.assertLen(subs_t0, 1)
    self.assertIn("expr::Tokenize", subs_t0[0]["Prompt"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT node_id FROM nodes WHERE source_symbol = 'expr::Tokenize'"
    )
    tok_id = cur.fetchone()["node_id"]
    conn.close()
    self._run_cli(["pass-node", f"--node-id={tok_id}"])
    self._run_cli(["record-review", f"--node-id={tok_id}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={tok_id}", "--status=CLEAN"])

    # Now Tier 1 cyclic SCC (ParseFactor <-> ParseTerm) must NOT deadlock!
    next_t1 = self._run_cli(["next", "--limit=5"])
    subs_t1 = next_t1["dispatch_payload"]["Subagents"]
    self.assertLen(subs_t1, 2)
    prompts_t1 = [s["Prompt"] for s in subs_t1]
    self.assertTrue(any("expr::ParseFactor" in p for p in prompts_t1))
    self.assertTrue(any("expr::ParseTerm" in p for p in prompts_t1))
    self.assertTrue(any("Cycle peers" in p for p in prompts_t1))
    # Each builder is told to write only its own symbol, and the peer's
    # target name.
    factor = next(p for p in prompts_t1 if "Translate `expr::ParseFactor`" in p)
    self.assertIn("Write only your own symbol", factor)
    self.assertIn("`expr::ParseTerm` -> `expr::ParseTerm`", factor)

  def _register_single_node(self):
    """Registers one Tier 0 symbol and returns its node_id."""
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=expr::Tokenize",
        "--source-file=expr/lexer.cc",
        "--line-start=1",
        "--line-end=40",
        "--tier=0",
        "--target-file=src/lexer.rs",
        "--target-symbol=lexer::tokenize",
    ])
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT node_id FROM nodes WHERE source_symbol = ?",
        ("expr::Tokenize",),
    )
    node_id = int(cur.fetchone()["node_id"])
    conn.close()
    return node_id

  def test_reset_node_recovers_a_permanently_failed_node(self):
    node_id = self._register_single_node()
    for _ in range(3):
      self._run_cli(
          ["fail-node", f"--node-id={node_id}", "--error=linker exploded"]
      )

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT status, retry_count FROM nodes WHERE node_id = ?", (node_id,)
    )
    row = cur.fetchone()
    conn.close()
    self.assertEqual(row["status"], "FAILED")
    self.assertEqual(row["retry_count"], 3)

    res = self._run_cli(["reset-node", f"--node-id={node_id}"])
    self.assertEqual(res["status"], "reset")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT status, retry_count, review_streak, last_error FROM nodes"
        " WHERE node_id = ?",
        (node_id,),
    )
    row = cur.fetchone()
    conn.close()
    self.assertEqual(row["status"], "PENDING")
    self.assertEqual(row["retry_count"], 0)
    self.assertEqual(row["review_streak"], 0)
    self.assertIsNone(row["last_error"])

  def test_reset_node_reports_unknown_node_and_exits_nonzero(self):
    self._init_default_db()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      exit_code = fractal_rewrite_cli.main(["reset-node", "--node-id=4242"])
    self.assertEqual(exit_code, 1)
    self.assertEqual(json.loads(buf.getvalue())["status"], "error")

  def test_main_returns_zero_on_success(self):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      exit_code = fractal_rewrite_cli.main([
          "init",
          "--prompt=Rewrite",
          "--source-target=//foo:bar",
          "--target-lang=rust",
      ])
    self.assertEqual(exit_code, 0)

  def test_get_db_enables_wal_and_busy_timeout(self):
    self._init_default_db()
    conn = fractal_rewrite_cli.get_db()
    mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
    timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.close()
    self.assertEqual(mode.lower(), "wal")
    self.assertEqual(
        timeout, int(fractal_rewrite_cli.DB_LOCK_TIMEOUT_SECONDS * 1000)
    )

  def test_concurrent_writer_with_open_reader_does_not_lock(self):
    node_id = self._register_single_node()
    # Under the default rollback journal an open read transaction blocks a
    # writer's commit; WAL lets the wave loop's parallel subagents commit while
    # others read.
    reader = fractal_rewrite_cli.get_db()
    reader.execute("BEGIN")
    reader.execute("SELECT * FROM nodes").fetchall()
    writer = fractal_rewrite_cli.sqlite3.connect(self.db_path, timeout=0.1)
    writer.execute(
        "UPDATE nodes SET status = 'IN_PROGRESS' WHERE node_id = ?", (node_id,)
    )
    writer.commit()
    writer.close()
    reader.rollback()
    reader.close()

  def test_triage_tests_keeps_the_tail_of_a_piped_log(self):
    self._init_default_db()
    head = "Compiling crate...\n" * 200
    tail = "thread 'main' panicked at src/lexer.rs:42: index out of bounds"
    fake_stdin = io.StringIO(head + tail)
    fake_stdin.isatty = lambda: False
    with mock.patch.object(fractal_rewrite_cli.sys, "stdin", fake_stdin):
      self._run_cli(["triage-tests", "--test-target=//expr:lexer_test"])

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT error_signature FROM triage_queue")
    signature = cur.fetchone()["error_signature"]
    conn.close()
    self.assertIn("index out of bounds", signature)
    self.assertLen(signature, fractal_rewrite_cli.ERROR_SIGNATURE_MAX_CHARS)

  def test_triage_tests_keeps_the_failure_line_ahead_of_a_summary(self):
    self._init_default_db()
    # As libtest prints it: the test's `FAILED` status line comes before the
    # captured panic.
    log = (
        "running 40 tests\ntest lexer::tests::subnormal ... FAILED\n"
        + "test lexer::tests::other ... ok\n" * 60
        + "\nfailures:\n\n---- lexer::tests::subnormal stdout ----\n"
        "thread 'lexer::tests::subnormal' panicked at src/lexer.rs:42:\n"
        + "note: run with `RUST_BACKTRACE=1` for a backtrace\n" * 8
        + "\nfailures:\n    lexer::tests::subnormal\n\n"
        "test result: FAILED. 39 passed; 1 failed\n"
        "error: test failed, to rerun pass `--lib`"
    )
    fake_stdin = io.StringIO(log)
    fake_stdin.isatty = lambda: False
    with mock.patch.object(fractal_rewrite_cli.sys, "stdin", fake_stdin):
      self._run_cli(["triage-tests", "--test-target=//expr:lexer_test"])
    self._to_stage_4()

    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("panicked at src/lexer.rs:42", prompt)
    self.assertIn("test result: FAILED", prompt)
    # In a fenced block, so the backticks in the log do not break it.
    self.assertIn("```\nthread 'lexer::tests::subnormal'", prompt)

  def _to_stage_4(self):
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE stages SET status = CASE WHEN stage_id = 4 THEN"
        " 'IN_PROGRESS' ELSE 'COMPLETED' END"
    )
    conn.commit()
    conn.close()

  def test_concurrent_dispatch_next_does_not_duplicate_nodes(self):
    self._init_default_db()
    for i in range(4):
      self._run_cli([
          "register-symbol",
          f"--symbol=sym{i}",
          f"--source-file=src/f{i}.cc",
          "--line-start=1",
          "--line-end=10",
          f"--target-file=src/f{i}.rs",
      ])
    self._run_cli(["compute-topology"])
    self._run_cli([
        "register-oracle",
        "--name=smoke",
        "--type=black_box_cli",
        "--cmd=cargo test",
    ])
    self._run_cli(["advance-stage"])  # 1 -> 2
    self._run_cli(["advance-stage"])  # 2 -> 3

    barrier = threading.Barrier(2)
    results = []
    errors = []

    def worker():
      try:
        barrier.wait(timeout=5.0)
        res = fractal_rewrite_cli.dispatch_next(limit=2, db_path=self.db_path)
        results.append(res)
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    self.assertEmpty(errors)
    self.assertLen(results, 2)
    self.assertEqual(results[0]["dispatched_count"], 2)
    self.assertEqual(results[1]["dispatched_count"], 2)

    prompts_0 = {
        sub["Prompt"] for sub in results[0]["dispatch_payload"]["Subagents"]
    }
    prompts_1 = {
        sub["Prompt"] for sub in results[1]["dispatch_payload"]["Subagents"]
    }
    self.assertEmpty(prompts_0 & prompts_1)
    self.assertLen(prompts_0 | prompts_1, 4)

  def test_reset_bug_recovers_failed_triage_bug(self):
    node_id = self._register_single_node()
    self._run_cli(["compute-topology"])
    self._run_cli([
        "register-oracle",
        "--name=smoke",
        "--type=black_box_cli",
        "--cmd=cargo test",
    ])
    self._run_cli(["advance-stage"])  # 1 -> 2
    self._run_cli(["advance-stage"])  # 2 -> 3
    self._run_cli(["pass-node", f"--node-id={node_id}"])
    self._run_cli(["record-review", f"--node-id={node_id}", "--status=CLEAN"])
    self._run_cli(["record-review", f"--node-id={node_id}", "--status=CLEAN"])
    self._run_cli(["advance-stage"])  # 3 -> 4

    self._run_cli([
        "triage-tests",
        "--test-target=//foo:bar_test",
        "--error-signature=assertion failed",
    ])
    for _ in range(3):
      self._run_cli(["fail-bug", "--bug-id=1", "--error=still failing"])

    blocked = self._run_cli(["next", "--limit=4"])
    self.assertEqual(blocked["dispatched_count"], 0)
    self.assertLen(blocked["failed_blockers"], 1)
    self.assertEqual(blocked["failed_blockers"][0]["type"], "bug")
    self.assertIn("reset-bug", blocked["recovery_hint"])

    reset_res = self._run_cli(["reset-bug", "--bug-id=1"])
    self.assertEqual(reset_res["status"], "reset")
    self.assertEqual(reset_res["bug_id"], 1)

    dispatched = self._run_cli(["next", "--limit=4"])
    self.assertEqual(dispatched["dispatched_count"], 1)
    self.assertEqual(
        dispatched["dispatch_payload"]["Subagents"][0]["Role"],
        "Differential Debugger",
    )
    self.assertIn(
        "--bug-id=1",
        dispatched["dispatch_payload"]["Subagents"][0]["Prompt"],
    )

  def test_reset_bug_unknown_id_returns_nonzero_exit_code(self):
    self._init_default_db()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      exit_code = fractal_rewrite_cli.main(["reset-bug", "--bug-id=99999"])
    self.assertEqual(exit_code, 1)

  def test_no_string_literal_ships_an_unrendered_placeholder(self):
    """Guards the silent failure mode of dropping an f-string prefix.

    Worker prompts are assembled from long implicitly-concatenated string
    literals. Dropping the `f` on one fragment still parses, still passes
    every behavioral test that does not inspect that exact fragment, and
    silently ships a literal `{cli_prefix}` or `{n['node_id']}` to the
    subagent instead of a runnable command.
    """
    src = inspect.getsource(fractal_rewrite_cli)
    self.assertEmpty(
        _find_unrendered_placeholders(src),
        "Non-f-string literal(s) contain a live variable placeholder; add the"
        " missing `f` prefix.",
    )

    # The detector itself, on synthetic snippets, so rewording a prompt does
    # not break this check.
    for snippet in (
        "cli_prefix = 'x'\nprompt = ' `{cli_prefix} record-review`'\n",
        "n = {}\nprompt = ' --node-id={n[\"node_id\"]}'\n",
    ):
      with self.subTest(snippet):
        self.assertNotEmpty(_find_unrendered_placeholders(snippet))
        self.assertEmpty(
            _find_unrendered_placeholders(snippet.replace("= '", "= f'"))
        )

  def test_progressive_review_prompt_renders_runnable_cli_commands(self):
    node_id = self._register_single_node()
    self._run_cli(["compute-topology"])
    self._run_cli([
        "register-oracle",
        "--name=smoke",
        "--type=black_box_cli",
        "--cmd=cargo test",
    ])
    self._run_cli(["advance-stage"])  # 1 -> 2
    self._run_cli(["advance-stage"])  # 2 -> 3
    self._run_cli(["pass-node", f"--node-id={node_id}"])

    res = self._run_cli(["next", "--limit=4"])
    self.assertEqual(res["dispatched_count"], 1)
    prompt = res["dispatch_payload"]["Subagents"][0]["Prompt"]

    self.assertNotIn("{cli_prefix}", prompt)
    self.assertIn("record-review", prompt)
    self.assertIn("--status=FIXED_ISSUES", prompt)
    self.assertIn("--status=CLEAN", prompt)
    # Both recorded outcomes must be invocable, not just the CLEAN one.
    for outcome in ("FIXED_ISSUES", "CLEAN"):
      self.assertIn(
          f"{self.db_path} record-review --node-id={node_id}"
          f" --status={outcome}",
          prompt,
      )

  def test_in_flight_blocker_surfaced_and_reset_node_preserves_review_stage(
      self,
  ):
    node_id = self._register_single_node()
    self._run_cli(["compute-topology"])
    self._run_cli([
        "register-oracle",
        "--name=smoke",
        "--type=black_box_cli",
        "--cmd=cargo test",
    ])
    self._run_cli(["advance-stage"])  # 1 -> 2
    self._run_cli(["advance-stage"])  # 2 -> 3
    self._run_cli(["pass-node", f"--node-id={node_id}"])

    # Dispatch Reviewer Pass 1/2 and complete it CLEAN.
    first_wave = self._run_cli(["next", "--limit=4"])
    self.assertEqual(first_wave["dispatched_count"], 1)
    self._run_cli([
        "record-review",
        f"--node-id={node_id}",
        "--status=CLEAN",
        "--notes=Pass 1 ok",
    ])

    # Dispatch Reviewer Pass 2/2, then simulate subagent crash/timeout.
    second_wave = self._run_cli(["next", "--limit=4"])
    self.assertEqual(second_wave["dispatched_count"], 1)
    self.assertIn(
        "Pass 2/2",
        second_wave["dispatch_payload"]["Subagents"][0]["Role"],
    )

    # The next wave returns 0 subagents and lists the claimed item as in
    # flight, to wait for rather than reset.
    stalled = self._run_cli(["next", "--limit=4"])
    self.assertEqual(stalled["dispatched_count"], 0)
    self.assertLen(stalled["in_flight"], 1)
    self.assertEqual(stalled["in_flight"][0]["node_id"], node_id)
    self.assertEqual(stalled["in_flight"][0]["status"], "IN_REVIEW")
    self.assertEqual(stalled["in_flight"][0]["review_streak"], 1)
    self.assertIn("wait for their handshakes", stalled["in_flight_hint"])
    self.assertNotIn("recovery_hint", stalled)

    # Resetting an IN_REVIEW node preserves Stage 3B status and review_streak.
    reset_res = self._run_cli(["reset-node", f"--node-id={node_id}"])
    self.assertEqual(reset_res["new_status"], "PROGRESSIVE_REVIEW")

    resumed = self._run_cli(["next", "--limit=4"])
    self.assertEqual(resumed["dispatched_count"], 1)
    self.assertIn(
        "Pass 2/2",
        resumed["dispatch_payload"]["Subagents"][0]["Role"],
    )

  def test_mutation_commands_reject_unknown_ids_without_corrupting_db(self):
    self._init_default_db()
    for argv in [
        ["pass-node", "--node-id=99999"],
        ["fail-node", "--node-id=99999", "--error=boom"],
        ["record-review", "--node-id=99999", "--status=CLEAN"],
        [
            "resolve-bug",
            "--bug-id=99999",
            "--module-path=m",
            "--rule-summary=r",
            "--source-ref=s",
        ],
        ["fail-bug", "--bug-id=99999", "--error=boom"],
    ]:
      buf = io.StringIO()
      with contextlib.redirect_stdout(buf):
        exit_code = fractal_rewrite_cli.main(argv)
      self.assertEqual(exit_code, 1, f"Expected exit code 1 for {argv}")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM invariants")
    self.assertEqual(cur.fetchone()[0], 0)
    conn.close()

  def _main(self, argv):
    """Runs the CLI; returns its exit code and parsed JSON stdout."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      exit_code = fractal_rewrite_cli.main(argv)
    return exit_code, json.loads(buf.getvalue())

  def _write_json(self, name, data):
    path = os.path.join(self.temp_dir.name, name)
    with open(path, "w", encoding="utf-8") as f:
      json.dump(data, f)
    return path

  def _import_symbols(self, tiers):
    """Imports a symbol per key of `tiers`, declaring its tier unless None."""
    entries = []
    for line, (symbol, tier) in enumerate(tiers.items(), start=1):
      entry = {
          "symbol": symbol,
          "source_file": "src.cc",
          "line_start": line,
          "line_end": line,
      }
      if tier is not None:
        entry["declared_tier"] = tier
      entries.append(entry)
    path = self._write_json("symbols.json", entries)
    self._run_cli(["batch-import-symbols", f"--file={path}"])

  def _import_edges(self, edges):
    """Runs batch-import-edges; returns its exit code and JSON stdout."""
    path = self._write_json("edges.json", edges)
    return self._main(["batch-import-edges", f"--file={path}"])

  def _edges(self):
    """Returns the recorded edges as sorted (dependency, dependent) pairs."""
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT d.source_symbol, n.source_symbol FROM edges e JOIN nodes d ON"
        " e.parent_id = d.node_id JOIN nodes n ON e.child_id = n.node_id"
    )
    edges = sorted((r[0], r[1]) for r in cur.fetchall())
    conn.close()
    return edges

  def _clear_edges(self):
    conn = fractal_rewrite_cli.get_db()
    conn.execute("DELETE FROM edges")
    conn.commit()
    conn.close()

  def _raw_edges(self):
    """Returns every row of `edges` as (dependency, dependent) symbol pairs.

    Unlike `_edges`, an edge whose node is gone shows as None, so a test sees
    edges a deleted node left behind.
    """
    conn = fractal_rewrite_cli.get_db()
    rows = conn.execute(
        "SELECT (SELECT source_symbol FROM nodes WHERE node_id = e.parent_id),"
        " (SELECT source_symbol FROM nodes WHERE node_id = e.child_id)"
        " FROM edges e"
    ).fetchall()
    conn.close()
    return sorted((r[0], r[1]) for r in rows)

  def _run_printed(self, text, index):
    """Runs the `index`th CLI command a message prints, as an agent would.

    Args:
      text: A message holding commands, each in a Markdown code span.
      index: Which of its commands to run.

    Returns:
      The command's exit code and parsed JSON output.
    """
    spans = re.findall(r"(`+) ?(.+?) ?\1(?!`)", text)
    commands = [
        body for _, body in spans if re.search(r"\w+-\w+ --[a-z-]+=", body)
    ]
    words = shlex.split(commands[index])
    if "fractal_rewrite_cli.py" in commands[index]:
      # Drop `python3 <script> --db-path=<db>`; the test's env names the db.
      words = words[3:]
    return self._main(words)

  def _declared_tier(self, symbol):
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT declared_tier FROM nodes WHERE source_symbol = ?", (symbol,)
    )
    tier = cur.fetchone()["declared_tier"]
    conn.close()
    return tier

  def test_batch_import_edges_refuses_edges_against_declared_tiers(self):
    self._init_default_db()
    self._import_symbols({"TokenType": 0, "Tokenize": 1, "EvaluateExpr": 2})

    # Written as a call tree, caller first.
    exit_code, out = self._import_edges([
        {"parent_symbol": "EvaluateExpr", "child_symbol": "Tokenize"},
        {"parent_symbol": "Tokenize", "child_symbol": "TokenType"},
    ])

    self.assertEqual(exit_code, 1)
    self.assertEqual(out["status"], "error")
    self.assertIn("2 edge(s) run from a higher declared tier", out["message"])
    self.assertIn(
        "'EvaluateExpr' (tier 2) -> 'Tokenize' (tier 1)", out["message"]
    )
    # Either could be the cause, so the message names both.
    self.assertIn(
        "if the dependency calls the dependent, swap its two ends",
        out["message"],
    )
    self.assertIn(
        "if the dependent calls the dependency, a declared tier is wrong",
        out["message"],
    )
    self.assertEqual(self._edges(), [])

  def test_batch_import_edges_refuses_a_mixed_batch_whole(self):
    self._init_default_db()
    self._import_symbols({"Leaf": 0, "Mid": 1, "Top": 2})

    exit_code, out = self._import_edges([
        {"dependency_symbol": "Leaf", "dependent_symbol": "Mid"},
        {"dependency_symbol": "Top", "dependent_symbol": "Mid"},
    ])

    self.assertEqual(exit_code, 1)
    self.assertIn("1 edge(s)", out["message"])
    self.assertIn("'Top' (tier 2) -> 'Mid' (tier 1)", out["message"])
    self.assertNotIn("'Leaf'", out["message"])
    self.assertEqual(self._edges(), [])

  def test_edges_to_a_symbol_registered_without_a_tier_are_accepted(self):
    # `compute-topology` overwrites the stored tiers, and a symbol registered
    # after it without `--tier` is stored at 0, below `Mid`.
    self._init_default_db()
    self._import_symbols({"Leaf": 0, "Mid": 1})
    self._import_edges(
        [{"dependency_symbol": "Leaf", "dependent_symbol": "Mid"}]
    )
    self._run_cli(["compute-topology"])
    for caller in ("NewCaller", "OtherCaller"):
      self._run_cli([
          "register-symbol",
          f"--symbol={caller}",
          "--source-file=new.cc",
          "--line-start=1",
          "--line-end=2",
      ])

    batch_exit, _ = self._import_edges(
        [{"dependency_symbol": "Mid", "dependent_symbol": "NewCaller"}]
    )
    edge_exit, _ = self._main([
        "add-edge",
        "--dependency-symbol=Mid",
        "--dependent-symbol=OtherCaller",
    ])

    self.assertEqual((batch_exit, edge_exit), (0, 0))
    self.assertEqual(
        self._edges(),
        [("Leaf", "Mid"), ("Mid", "NewCaller"), ("Mid", "OtherCaller")],
    )

  def test_batch_import_edges_reads_every_key_spelling(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    for dependency_key, dependent_key in (
        ("dependency_symbol", "dependent_symbol"),
        ("parent_symbol", "child_symbol"),
        ("depends_on", "symbol"),
    ):
      with self.subTest(dependency_key):
        self._clear_edges()
        exit_code, _ = self._import_edges(
            [{dependency_key: "A", dependent_key: "B"}]
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(self._edges(), [("A", "B")])

  def test_batch_import_edges_keeps_the_legacy_key_precedence(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "C": None, "D": None})

    self._import_edges([{
        "parent_symbol": "A",
        "depends_on": "C",
        "child_symbol": "B",
        "symbol": "D",
    }])

    self.assertEqual(self._edges(), [("A", "B")])

  def test_batch_import_edges_names_the_documented_key_it_misses(self):
    self._init_default_db()

    exit_code, out = self._import_edges([{"dependent_symbol": "B"}])

    self.assertEqual(exit_code, 1)
    self.assertIn("names no `dependency_symbol`.", out["message"])
    self.assertNotIn("parent_symbol", out["message"])

  def test_add_edge_reads_every_flag_spelling(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    for dependency_flag, dependent_flag in (
        ("--dependency-symbol", "--dependent-symbol"),
        ("--parent-symbol", "--child-symbol"),
        ("--depends-on", "--symbol"),
    ):
      with self.subTest(dependency_flag):
        self._clear_edges()
        exit_code, out = self._main(
            ["add-edge", f"{dependency_flag}=A", f"{dependent_flag}=B"]
        )
        self.assertEqual(exit_code, 0)
        self.assertEqual(
            (out["dependency_symbol"], out["dependent_symbol"]), ("A", "B")
        )
        self.assertEqual(self._edges(), [("A", "B")])

  def test_add_edge_refuses_an_edge_against_declared_tiers(self):
    self._init_default_db()
    self._import_symbols({"Leaf": 0, "Caller": 1})

    exit_code, out = self._main([
        "add-edge",
        "--dependency-symbol=Caller",
        "--dependent-symbol=Leaf",
    ])

    self.assertEqual(exit_code, 1)
    self.assertIn("'Caller' (tier 1) -> 'Leaf' (tier 0)", out["message"])
    self.assertEqual(self._edges(), [])

  def test_add_edge_reports_an_unknown_symbol(self):
    self._init_default_db()
    self._import_symbols({"A": None})

    exit_code, out = self._main(
        ["add-edge", "--dependency-symbol=A", "--dependent-symbol=ghost::B"]
    )

    self.assertEqual(exit_code, 1)
    self.assertIn("'ghost::B'", out["message"])
    self.assertNotIn("'A'", out["message"])
    # A library callee is skipped, not registered as a node to rewrite.
    self.assertIn("skip the edge", out["message"])
    self.assertIn("--status=unmapped", out["message"])
    self.assertEqual(self._edges(), [])

  def test_batch_import_edges_counts_the_edges_it_skips(self):
    self._init_default_db()
    self._import_symbols({"Caller": None, "Callee": None})

    exit_code, out = self._import_edges([
        {"dependency_symbol": "Callee", "dependent_symbol": "Caller"},
        {"dependency_symbol": "std::memcpy", "dependent_symbol": "Caller"},
    ])

    self.assertEqual(exit_code, 0)
    self.assertEqual((out["imported_edges"], out["skipped_edges"]), (1, 1))
    self.assertEqual(self._edges(), [("Callee", "Caller")])

  def test_an_edge_between_equal_declared_tiers_is_accepted(self):
    self._init_default_db()
    self._import_symbols({"A": 1, "B": 1})

    batch_exit, _ = self._import_edges(
        [{"dependency_symbol": "A", "dependent_symbol": "B"}]
    )
    edge_exit, _ = self._main(
        ["add-edge", "--dependency-symbol=B", "--dependent-symbol=A"]
    )

    self.assertEqual((batch_exit, edge_exit), (0, 0))
    self.assertEqual(self._edges(), [("A", "B"), ("B", "A")])

  def test_add_edge_reversing_a_recorded_edge_asks_whether_the_call_exists(
      self,
  ):
    self._init_default_db()
    self._import_symbols({"A": 1, "B": 0})
    self._main(["add-edge", "--dependency-symbol=B", "--dependent-symbol=A"])

    # The same call, written caller first.
    exit_code, out = self._main(
        ["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"]
    )

    self.assertEqual(exit_code, 1)
    self.assertIn(
        "'A' (tier 1) -> 'B' (tier 0) (closes a path: 'B' -> 'A')",
        out["message"],
    )
    self.assertIn("which of its two symbols calls the other", out["message"])
    self.assertIn(
        "if the dependency calls the dependent, swap its two ends, and it runs",
        out["message"],
    )
    self.assertIn("give each the same declared tier, or none", out["message"])
    self.assertIn("`remove-edge`", out["message"])
    self.assertNotIn("An edge without a mark", out["message"])
    self.assertEqual(self._edges(), [("B", "A")])

  def test_add_edge_closing_a_longer_path_gives_both_readings(self):
    # C -> B -> A is recorded; A -> C may be a real cycle or the call
    # C -> A written caller first, which the recorded path already covers.
    self._init_default_db()
    self._import_symbols({"A": 2, "B": None, "C": 0})
    self._main(["add-edge", "--dependency-symbol=C", "--dependent-symbol=B"])
    self._main(["add-edge", "--dependency-symbol=B", "--dependent-symbol=A"])

    exit_code, out = self._main(
        ["add-edge", "--dependency-symbol=A", "--dependent-symbol=C"]
    )

    self.assertEqual(exit_code, 1)
    # Every symbol on the cycle is named, as each needs the same tier.
    self.assertIn(
        "'A' (tier 2) -> 'C' (tier 0) (closes a path: 'C' -> 'B' -> 'A')",
        out["message"],
    )
    self.assertIn("check each edge of its path", out["message"])
    self.assertIn(
        "if the dependency calls the dependent, swap its two ends",
        out["message"],
    )
    self.assertNotIn("An edge without a mark", out["message"])
    self.assertEqual(self._edges(), [("B", "A"), ("C", "B")])

  def test_refused_batch_edges_are_not_counted_as_cycles(self):
    self._init_default_db()
    self._import_symbols(
        {"A": 1, "B": 0, "C": 2, "D": 0, "E": 2, "F": 1, "G": 0}
    )

    exit_code, out = self._import_edges([
        # A -> B reverses B -> A, which the batch accepts.
        {"dependency_symbol": "B", "dependent_symbol": "A"},
        {"dependency_symbol": "A", "dependent_symbol": "B"},
        # A plain inverted edge.
        {"dependency_symbol": "C", "dependent_symbol": "D"},
        # E -> F -> G -> E is a loop only through the two refused edges; read
        # caller first, they are G -> F -> E, which G -> E agrees with.
        {"dependency_symbol": "E", "dependent_symbol": "F"},
        {"dependency_symbol": "F", "dependent_symbol": "G"},
        {"dependency_symbol": "G", "dependent_symbol": "E"},
    ])

    self.assertEqual(exit_code, 1)
    self.assertIn("4 edge(s)", out["message"])
    self.assertIn("(closes a path: 'B' -(batch)-> 'A'); 'C'", out["message"])
    self.assertIn("'C' (tier 2) -> 'D' (tier 0);", out["message"])
    self.assertIn("'E' (tier 2) -> 'F' (tier 1);", out["message"])
    self.assertIn("'F' (tier 1) -> 'G' (tier 0).", out["message"])
    self.assertNotIn("follows a path", out["message"])
    self.assertIn(
        "An edge without a mark: if the dependency calls the dependent, swap",
        out["message"],
    )
    self.assertEqual(self._edges(), [])

  def test_a_refusal_names_five_edges_and_counts_the_rest(self):
    self._init_default_db()
    symbols = {f"Top{i}": 1 for i in range(6)}
    symbols.update({f"Leaf{i}": 0 for i in range(6)})
    self._import_symbols(symbols)

    exit_code, out = self._import_edges([
        {"dependency_symbol": f"Top{i}", "dependent_symbol": f"Leaf{i}"}
        for i in range(6)
    ])

    self.assertEqual(exit_code, 1)
    self.assertIn("6 edge(s)", out["message"])
    self.assertIn("'Top4'", out["message"])
    self.assertNotIn("'Top5'", out["message"])
    self.assertIn("; and 1 more.", out["message"])

  def test_declare_tier_changes_only_the_declared_tier(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=Leaf",
        "--source-file=leaf.cc",
        "--line-start=3",
        "--line-end=9",
        "--declared-tier=1",
        "--target-file=leaf.rs",
        "--target-symbol=leaf_rs",
        "--status=verified",
        "--verification-cmd=cargo test leaf",
    ])
    self._import_symbols({"Caller": 0})

    def fields():
      conn = fractal_rewrite_cli.get_db()
      row = conn.execute(
          "SELECT n.tier, n.target_file, n.verification_cmd, n.status,"
          " m.target_symbol, m.isomorphism_status FROM nodes n JOIN"
          " isomorphism_map m ON m.source_symbol = n.source_symbol WHERE"
          " n.source_symbol = 'Leaf'"
      ).fetchone()
      conn.close()
      return tuple(row)

    before = fields()
    _, refusal = self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )
    # Follows the refusal's remedy.
    self.assertIn(
        "declare-tier --symbol='<symbol>' --clear", refusal["message"]
    )
    cleared_exit, cleared = self._main(
        ["declare-tier", "--symbol=Leaf", "--clear"]
    )
    edge_exit, _ = self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )
    cleared_tier = self._declared_tier("Leaf")
    set_exit, _ = self._main(["declare-tier", "--symbol=Leaf", "--tier=0"])

    self.assertEqual((cleared_exit, edge_exit, set_exit), (0, 0, 0))
    self.assertIsNone(cleared["declared_tier"])
    self.assertEqual((cleared_tier, self._declared_tier("Leaf")), (None, 0))
    self.assertEqual(fields(), before)
    self.assertEqual(self._edges(), [("Leaf", "Caller")])

  def test_declare_tier_reports_an_unknown_symbol(self):
    self._init_default_db()

    exit_code, out = self._main(["declare-tier", "--symbol=Ghost", "--tier=1"])

    self.assertEqual(exit_code, 1)
    self.assertIn("'Ghost'", out["message"])

  def test_registering_again_without_a_tier_keeps_the_computed_tier(self):
    self._init_default_db()
    self._import_symbols({"Leaf": None, "Mid": None})
    self._import_edges(
        [{"dependency_symbol": "Leaf", "dependent_symbol": "Mid"}]
    )
    self._run_cli(["compute-topology"])

    self._run_cli([
        "register-symbol",
        "--symbol=Mid",
        "--source-file=src.cc",
        "--line-start=2",
        "--line-end=2",
        "--target-file=mid.rs",
    ])

    conn = fractal_rewrite_cli.get_db()
    tier = conn.execute(
        "SELECT tier FROM nodes WHERE source_symbol = 'Mid'"
    ).fetchone()["tier"]
    conn.close()
    self.assertEqual(tier, 1)

  def test_only_a_given_tier_is_declared(self):
    self._init_default_db()
    self._import_symbols({"Declared": 0, "Undeclared": None})
    self._run_cli([
        "register-symbol",
        "--symbol=Flagless",
        "--source-file=f.cc",
        "--line-start=1",
        "--line-end=2",
    ])

    self.assertEqual(
        [
            self._declared_tier(s)
            for s in ("Declared", "Undeclared", "Flagless")
        ],
        [0, None, None],
    )

  def test_registering_again_without_a_tier_keeps_the_declared_one(self):
    self._init_default_db()
    register = [
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
    ]

    self._run_cli(register + ["--declared-tier=2"])
    self._run_cli(register)
    kept = self._declared_tier("S")
    self._run_cli(register + ["--declared-tier=1"])

    self.assertEqual((kept, self._declared_tier("S")), (2, 1))

  def test_stage_1_prompt_names_edge_ends_by_dependency(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
        "--status=unmapped",
    ])

    wave = self._run_cli(["next"])

    prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]
    self.assertIn(
        "add-edge --dependency-symbol='<callee/dependency>'"
        " --dependent-symbol=S",
        prompt,
    )
    self.assertNotIn("--parent-symbol", prompt)
    self.assertNotIn('="<', prompt)
    self.assertIn("send_message", prompt)

  def test_a_database_from_an_older_cli_gains_the_newer_node_columns(self):
    self._init_default_db()
    conn = fractal_rewrite_cli.get_db()
    conn.executescript("""
        DROP TABLE nodes;
        CREATE TABLE nodes (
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
            last_error TEXT
        );
    """)
    conn.close()

    # No `init` again: the CLI at HEAD changed under a campaign in flight.
    self._run_cli([
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
        "--declared-tier=1",
    ])

    self.assertEqual(self._declared_tier("S"), 1)

  def test_a_migrated_database_still_blocks_a_dependent_in_stage_3(self):
    self._init_default_db()
    for symbol in ("Leaf", "Mid"):
      self._run_cli([
          "register-symbol",
          f"--symbol={symbol}",
          "--source-file=f.cc",
          "--line-start=1",
          "--line-end=2",
      ])
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Mid"]
    )
    self._run_cli(["advance-stage"])
    self._run_cli(
        ["register-oracle", "--name=o", "--type=black_box_cli", "--cmd=true"]
    )
    self._run_cli(["advance-stage"])
    # Rebuild `nodes` as an older CLI made it: no `scc_id`, no `declared_tier`.
    conn = fractal_rewrite_cli.get_db()
    conn.executescript("""
        CREATE TABLE old_nodes (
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
            last_error TEXT
        );
        INSERT INTO old_nodes SELECT node_id, stage, tier, source_symbol,
            source_file, source_line_start, source_line_end, target_file,
            status, review_streak, retry_count, verification_cmd, last_error
            FROM nodes;
        DROP TABLE nodes;
        ALTER TABLE old_nodes RENAME TO nodes;
    """)
    conn.close()

    wave = self._run_cli(["next", "--limit=5"])

    prompts = [s["Prompt"] for s in wave["dispatch_payload"]["Subagents"]]
    self.assertLen(prompts, 1)
    self.assertIn("`Leaf`", prompts[0])

  def test_nodes_left_in_scc_group_0_get_groups_of_their_own(self):
    # The `init` of an older CLI added `scc_id` with default 0 to a live
    # campaign's nodes.
    self._init_default_db()
    self._import_symbols({"Leaf": None, "Mid": None})
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET scc_id = 0")
    conn.commit()
    conn.close()

    conn = fractal_rewrite_cli.get_db()
    groups = conn.execute(
        "SELECT COUNT(DISTINCT scc_id), MIN(scc_id) FROM nodes"
    ).fetchone()
    conn.close()
    self.assertEqual(tuple(groups), (2, 1))

  def test_dispatch_prompts_quote_the_db_path(self):
    for directory in ("a b", "$(touch x)"):
      with self.subTest(directory):
        db_path = os.path.join(self.temp_dir.name, directory, "state.db")
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        with mock.patch.dict(os.environ, {"FRACTAL_DB_PATH": db_path}):
          self._init_default_db()
          self._run_cli([
              "register-symbol",
              "--symbol=S",
              "--source-file=s.cc",
              "--line-start=1",
              "--line-end=2",
              "--status=unmapped",
          ])
          wave = self._run_cli(["next"])

        prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]
        self.assertIn(f"--db-path='{db_path}'", prompt)

  def test_dispatch_refuses_a_db_path_with_a_newline(self):
    db_path = os.path.join(self.temp_dir.name, "a\nb", "state.db")
    os.makedirs(os.path.dirname(db_path))
    with mock.patch.dict(os.environ, {"FRACTAL_DB_PATH": db_path}):
      # A state.db made before `init` refused such a path.
      fractal_rewrite_cli.get_db(db_path).close()

      exit_code, out = self._main(["next"])

    self.assertEqual(exit_code, 1)
    self.assertIn("control or line-breaking character", out["message"])

  def test_init_refuses_a_db_path_that_next_would_refuse(self):
    for name in ("a\nb", "a\u0085b", "a\u2028b"):
      with self.subTest(repr(name)):
        db_path = os.path.join(self.temp_dir.name, name, "state.db")
        with mock.patch.dict(os.environ, {"FRACTAL_DB_PATH": db_path}):
          exit_code, out = self._main([
              "init",
              "--prompt=p",
              "--source-target=t",
              "--target-lang=rust",
          ])

        self.assertEqual(exit_code, 1)
        self.assertIn("line-breaking character", out["message"])
        self.assertIn("--db-path", out["message"])
        self.assertFalse(os.path.exists(db_path))

  def test_dispatch_prompts_quote_the_script_path(self):
    script_dir = os.path.join(self.temp_dir.name, "tools dir")
    script = os.path.join(script_dir, "fractal_rewrite_cli.py")
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
        "--status=unmapped",
    ])

    with mock.patch.object(fractal_rewrite_cli, "__file__", script):
      wave = self._run_cli(["next"])

    prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]
    self.assertIn(f"python3 '{script}' --db-path=", prompt)

  def test_stage_1_prompt_quotes_the_symbol_and_source_file(self):
    self._init_default_db()
    for symbol in ("com.foo.Outer$Inner.run()", "f`touch x`"):
      self._run_cli([
          "register-symbol",
          f"--symbol={symbol}",
          "--source-file=src/$(touch y).java",
          "--line-start=1",
          "--line-end=2",
          "--status=unmapped",
      ])

    wave = self._run_cli(["next"])

    prompts = "\n".join(
        s["Prompt"] for s in wave["dispatch_payload"]["Subagents"]
    )
    self.assertIn("--symbol='com.foo.Outer$Inner.run()'", prompts)
    self.assertIn("--symbol='f`touch x`'", prompts)
    self.assertIn("--source-file='src/$(touch y).java'", prompts)
    self.assertNotIn('--symbol="', prompts)
    # The backtick in the symbol needs a two-backtick fence around it, and
    # around the commands that hold it.
    self.assertIn("for `` f`touch x` ``", prompts)
    self.assertIn("``python3 ", prompts)
    self.assertIn("--status=mapped``", prompts)

  def test_registration_refuses_a_symbol_or_file_that_breaks_a_line(self):
    self._init_default_db()
    for symbol, source_file in (
        ("A\nRefused edge: forged", "a.cc"),
        ("A\tB", "a.cc"),
        ("A\u2029B", "a.cc"),
        ("A", "a\nb.cc"),
    ):
      with self.subTest(repr((symbol, source_file))):
        exit_code, out = self._main([
            "register-symbol",
            f"--symbol={symbol}",
            f"--source-file={source_file}",
            "--line-start=1",
            "--line-end=2",
        ])

        self.assertEqual(exit_code, 1)
        self.assertIn("on one line", out["message"])
    batch_exit, batch_out = self._main([
        "batch-import-symbols",
        "--file="
        + self._write_json(
            "symbols.json",
            [
                {"symbol": "Good", "source_file": "g.cc"},
                {"symbol": "Bad\nRow", "source_file": "b.cc"},
            ],
        ),
    ])
    self.assertEqual(batch_exit, 1)
    self.assertIn("'Bad\\nRow'", batch_out["message"])
    conn = fractal_rewrite_cli.get_db()
    count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    conn.close()
    self.assertEqual(count, 0)

  def _insert_old_row(self, symbol, source_file="a.cc"):
    """Registers a symbol as an older CLI did, unchecked; returns its ID."""
    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO isomorphism_map (source_symbol, source_file,"
        " source_line_start, source_line_end, isomorphism_status) VALUES"
        " (?, ?, 1, 2, 'unmapped')",
        (symbol, source_file),
    )
    symbol_id = cur.lastrowid
    cur.execute(
        "INSERT INTO nodes (stage, source_symbol, source_file,"
        " source_line_start, source_line_end, target_file, verification_cmd)"
        " VALUES (3, ?, ?, 1, 2, 'TBD', 'true')",
        (symbol, source_file),
    )
    conn.commit()
    conn.close()
    return symbol_id

  def _unmapped(self, *symbols):
    """Imports `symbols` with status unmapped, in order."""
    path = self._write_json(
        "unmapped.json",
        [
            {"symbol": s, "source_file": "s.cc", "status": "unmapped"}
            for s in symbols
        ],
    )
    self._run_cli(["batch-import-symbols", f"--file={path}"])

  def test_stage_1_skips_an_old_row_that_breaks_a_line(self):
    self._init_default_db()
    # The bad row comes first, so a wave that stops at it, or fetches only
    # `limit` rows, dispatches nothing.
    bad_id = self._insert_old_row("Bad\nRow")
    file_id = self._insert_old_row("Fine", "a\nb.cc")
    self._unmapped("Good1", "Good2")

    exit_code, wave = self._main(["next", "--limit=1"])

    self.assertEqual(exit_code, 0)
    self.assertEqual(wave["dispatched_count"], 1)
    self.assertIn("Good1", wave["dispatch_payload"]["Subagents"][0]["Prompt"])
    unusable = {u["symbol_id"]: u for u in wave["unusable_symbols"]}
    self.assertEqual(set(unusable), {bad_id, file_id})
    self.assertIn(
        f"rename-symbol --symbol-id={bad_id} --symbol='Bad Row'`",
        unusable[bad_id]["remedy"],
    )
    self.assertIn(
        f"rename-symbol --symbol-id={file_id} --source-file='<source_file>'`",
        unusable[file_id]["remedy"],
    )

  def test_an_unusable_row_is_cleared_by_its_remedy(self):
    self._init_default_db()
    self._insert_old_row("Bad\nRow")
    self._unmapped("Leaf")
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Bad\nRow"]
    )

    remedy = self._run_cli(["next"])["unusable_symbols"][0]["remedy"]
    _, out = self._run_printed(remedy, 0)
    wave = self._run_cli(["next"])

    self.assertEqual(out["status"], "renamed")
    self.assertEqual(out["source_symbol"], "Bad Row")
    self.assertIn("choose another name", remedy)
    self.assertNotIn("unusable_symbols", wave)
    self.assertEqual(wave["dispatched_count"], 2)
    self.assertEqual(self._edges(), [("Leaf", "Bad Row")])
    for symbol in ("Bad Row", "Leaf"):
      self._run_cli([
          "register-symbol",
          f"--symbol={symbol}",
          "--source-file=s.cc",
          "--line-start=1",
          "--line-end=2",
      ])
    self.assertEqual(self._run_cli(["advance-stage"])["active_stage"], 2)

  def test_retire_symbol_clears_a_row_that_another_row_maps(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow")
    self._unmapped("Bad Row", "Leaf")
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Bad\nRow"]
    )

    remedy = self._run_cli(["next"])["unusable_symbols"][0]["remedy"]
    rename_exit, renamed = self._run_printed(remedy, 0)
    retire_exit, retired = self._run_printed(renamed["message"], 0)

    self.assertEqual((rename_exit, retire_exit), (1, 0))
    self.assertIn(
        f"retire-symbol --symbol-id={bad_id} --into-symbol-id=",
        renamed["message"],
    )
    self.assertEqual(
        retired["moved_edges"],
        [{"dependency_symbol": "Leaf", "dependent_symbol": "Bad\nRow"}],
    )
    self.assertEqual(retired["removed_edges"], [])
    self.assertEqual(self._raw_edges(), [("Leaf", "Bad Row")])
    for symbol in ("Bad Row", "Leaf"):
      self._run_cli([
          "register-symbol",
          f"--symbol={symbol}",
          "--source-file=s.cc",
          "--line-start=1",
          "--line-end=2",
      ])
    self.assertEqual(self._run_cli(["advance-stage"])["active_stage"], 2)
    conn = fractal_rewrite_cli.get_db()
    nodes = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    conn.close()
    self.assertEqual(nodes, 2)

  def test_retire_symbol_refuses_a_node_whose_rewrite_started(self):
    self._init_default_db()
    self._unmapped("S")
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET status = 'IN_PROGRESS'")
    conn.commit()
    conn.close()

    exit_code, out = self._main(["retire-symbol", "--symbol-id=1"])
    unknown_exit, _ = self._main(["retire-symbol", "--symbol-id=99"])

    self.assertEqual((exit_code, unknown_exit), (1, 1))
    self.assertIn("IN_PROGRESS", out["message"])

  def test_a_lock_error_while_migrating_is_not_swallowed(self):
    self._init_default_db()
    conn = fractal_rewrite_cli.get_db()
    conn.executescript("""
        CREATE TABLE old_nodes (node_id INTEGER PRIMARY KEY, stage INTEGER);
        DROP TABLE nodes;
        ALTER TABLE old_nodes RENAME TO nodes;
    """)
    conn.close()
    real_connect = fractal_rewrite_cli.sqlite3.connect

    closed = []

    class LockedConnection:
      """Wraps a connection whose ALTER TABLE fails as if locked."""

      def __init__(self, inner):
        self._inner = inner

      def close(self):
        closed.append(True)
        self._inner.close()

      def execute(self, sql, *args):
        if sql.startswith("ALTER TABLE"):
          raise fractal_rewrite_cli.sqlite3.OperationalError(
              "database is locked"
          )
        return self._inner.execute(sql, *args)

      def __getattr__(self, name):
        return getattr(self._inner, name)

      def __setattr__(self, name, value):
        if name == "_inner":
          object.__setattr__(self, name, value)
        else:
          setattr(self._inner, name, value)

    with mock.patch.object(
        fractal_rewrite_cli.sqlite3,
        "connect",
        lambda *a, **k: LockedConnection(real_connect(*a, **k)),
    ):
      with self.assertRaisesRegex(
          fractal_rewrite_cli.sqlite3.OperationalError, "database is locked"
      ):
        fractal_rewrite_cli.get_db()

    self.assertEqual(closed, [True])

  def test_dispatch_next_ends_the_default_domain_prompt_with_a_newline(self):
    self._init_default_db()
    self._run_cli([
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
    ])
    self._run_cli(["advance-stage"])
    self._run_cli(
        ["register-oracle", "--name=o", "--type=black_box_cli", "--cmd=true"]
    )
    self._run_cli(["advance-stage"])

    wave = self._run_cli(["next", "--limit=1"])

    prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]
    self.assertIn(
        fractal_rewrite_cli.DEFAULT_DOMAIN_PROMPT
        + "\n3. **Verification Gate**:",
        prompt,
    )

  def test_batch_import_edges_names_the_unknown_symbols(self):
    self._init_default_db()
    self._import_symbols({"Caller": None})

    _, out = self._import_edges([
        {"dependency_symbol": "std::memcpy", "dependent_symbol": "Caller"},
        {"dependency_symbol": "Calee", "dependent_symbol": "Caller"},
    ])

    self.assertEqual(out["unknown_symbols"], ["Calee", "std::memcpy"])

  def test_declare_tier_warns_about_recorded_edges_it_contradicts(self):
    self._init_default_db()
    self._import_symbols({"Leaf": None, "Caller": 0})
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )

    exit_code, out = self._main(["declare-tier", "--symbol=Leaf", "--tier=1"])
    _, quiet = self._main(["declare-tier", "--symbol=Leaf", "--tier=0"])

    self.assertEqual(exit_code, 0)
    self.assertIn("'Leaf' (tier 1) -> 'Caller' (tier 0)", out["warning"])
    self.assertNotIn("warning", quiet)

  def test_registering_again_keeps_a_symbols_own_verification_cmd(self):
    self._init_default_db()
    path = self._write_json(
        "symbols.json",
        [{
            "symbol": "S",
            "source_file": "s.cc",
            "line_start": 1,
            "line_end": 2,
            "verification_cmd": "cargo test s",
        }],
    )
    self._run_cli(["batch-import-symbols", f"--file={path}"])
    register = [
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
    ]

    self._run_cli(register)
    kept = self._verification_cmd("S")
    self._run_cli(register + ["--verification-cmd=cargo test s2"])

    self.assertEqual(
        (kept, self._verification_cmd("S")), ("cargo test s", "cargo test s2")
    )

  def _verification_cmd(self, symbol):
    conn = fractal_rewrite_cli.get_db()
    cmd = conn.execute(
        "SELECT verification_cmd FROM nodes WHERE source_symbol = ?", (symbol,)
    ).fetchone()["verification_cmd"]
    conn.close()
    return cmd

  def test_configure_moves_nodes_on_the_old_default_command(self):
    self._init_default_db()
    self._import_symbols({"Default": None})
    own = self._write_json(
        "own.json",
        [{
            "symbol": "Own",
            "source_file": "o.cc",
            "verification_cmd": "make o",
        }],
    )
    self._run_cli(["batch-import-symbols", f"--file={own}"])

    res = self._run_cli(["configure", "--verification-cmd=cargo build -p expr"])
    self._run_cli([
        "register-symbol",
        "--symbol=Default",
        "--source-file=src.cc",
        "--line-start=1",
        "--line-end=1",
    ])

    self.assertEqual(res["nodes_on_new_default"], 1)
    self.assertEqual(self._verification_cmd("Default"), "cargo build -p expr")
    self.assertEqual(self._verification_cmd("Own"), "make o")

  def test_reimporting_without_a_verification_cmd_keeps_the_nodes_own(self):
    self._init_default_db()
    path = self._write_json(
        "symbols.json",
        [{"symbol": "S", "source_file": "s.cc", "verification_cmd": "make s"}],
    )
    self._run_cli(["batch-import-symbols", f"--file={path}"])
    self._import_symbols({"S": None})

    self.assertEqual(self._verification_cmd("S"), "make s")

  def test_unknown_symbols_include_dependent_ends_and_are_capped(self):
    self._init_default_db()
    self._import_symbols({"Known": None})
    edges = [
        {"dependency_symbol": "Known", "dependent_symbol": "GhostCaller"},
    ] + [
        {"dependency_symbol": f"lib::f{i:02d}", "dependent_symbol": "Known"}
        for i in range(fractal_rewrite_cli.MAX_REPORTED_SYMBOLS + 4)
    ]

    _, out = self._import_edges(edges)

    self.assertIn("GhostCaller", out["unknown_symbols"])
    self.assertLen(
        out["unknown_symbols"], fractal_rewrite_cli.MAX_REPORTED_SYMBOLS
    )
    self.assertEqual(
        out["unknown_symbol_count"],
        fractal_rewrite_cli.MAX_REPORTED_SYMBOLS + 5,
    )

  def test_declare_tier_warns_when_the_dependent_end_is_declared(self):
    self._init_default_db()
    self._import_symbols({"Leaf": 1, "Caller": None})
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )

    _, out = self._main(["declare-tier", "--symbol=Caller", "--tier=0"])

    self.assertIn("'Leaf' (tier 1) -> 'Caller' (tier 0)", out["warning"])
    self.assertIn("`remove-edge`", out["warning"])

  def test_the_contradiction_warning_is_capped(self):
    self._init_default_db()
    callers = {f"C{i}": None for i in range(7)}
    self._import_symbols({"Leaf": None, **callers})
    for caller in callers:
      self._main([
          "add-edge",
          "--dependency-symbol=Leaf",
          f"--dependent-symbol={caller}",
      ])
    for caller in callers:
      self._main(["declare-tier", f"--symbol={caller}", "--tier=0"])

    _, out = self._main(["declare-tier", "--symbol=Leaf", "--tier=1"])

    self.assertIn("7 recorded edge(s)", out["warning"])
    self.assertIn("'C4'", out["warning"])
    self.assertNotIn("'C5'", out["warning"])
    self.assertNotIn("'C6'", out["warning"])
    self.assertIn("; and 2 more.", out["warning"])

  def test_register_symbol_and_batch_import_warn_about_contradictions(self):
    self._init_default_db()
    self._import_symbols({"Leaf": None, "Caller": 0})
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )

    _, registered = self._main([
        "register-symbol",
        "--symbol=Leaf",
        "--source-file=src.cc",
        "--line-start=1",
        "--line-end=1",
        "--declared-tier=1",
    ])
    path = self._write_json(
        "again.json",
        [{"symbol": "Leaf", "source_file": "src.cc", "declared_tier": 2}],
    )
    _, imported = self._main(["batch-import-symbols", f"--file={path}"])

    self.assertIn("'Leaf' (tier 1) -> 'Caller' (tier 0)", registered["warning"])
    self.assertIn("'Leaf' (tier 2) -> 'Caller' (tier 0)", imported["warning"])

  def test_a_refused_init_creates_no_directory(self):
    parent = os.path.join(self.temp_dir.name, "a\nb")
    db_path = os.path.join(parent, "state.db")
    with mock.patch.dict(os.environ, {"FRACTAL_DB_PATH": db_path}):
      exit_code, out = self._main(
          ["init", "--prompt=p", "--source-target=t", "--target-lang=rust"]
      )

    self.assertEqual(exit_code, 1)
    self.assertFalse(os.path.exists(parent))
    self.assertIn("state.db file path", out["message"])

  def test_a_failing_dispatch_releases_its_connection(self):
    self._init_default_db()
    self._import_symbols({"S": None})
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE isomorphism_map SET isomorphism_status = 'unmapped'")
    conn.commit()
    conn.close()

    with mock.patch.object(
        fractal_rewrite_cli, "_code_span", side_effect=RuntimeError("boom")
    ):
      with self.assertRaises(RuntimeError):
        fractal_rewrite_cli.dispatch_next(limit=1)

    # The write lock is free again: a short-timeout writer gets it.
    writer = fractal_rewrite_cli.sqlite3.connect(self.db_path, timeout=0.1)
    writer.execute("BEGIN IMMEDIATE")
    writer.rollback()
    writer.close()

  def test_a_duplicated_refused_edge_is_listed_once(self):
    self._init_default_db()
    self._import_symbols({"Top": 1, "Leaf": 0})

    _, out = self._import_edges(
        [{"dependency_symbol": "Top", "dependent_symbol": "Leaf"}] * 2
    )

    self.assertIn("1 edge(s)", out["message"])
    self.assertEqual(out["message"].count("'Top' (tier 1)"), 1)

  def test_the_command_span_survives_a_backtick_in_the_symbol(self):
    self.assertEqual(fractal_rewrite_cli._code_span("a`b"), "``a`b``")  # pylint: disable=protected-access
    self.assertEqual(fractal_rewrite_cli._code_span("`a"), "`` `a ``")  # pylint: disable=protected-access

  def test_an_edge_whose_swap_closes_a_cycle_is_marked(self):
    # X -> M -> Y is recorded; X -> Y is refused on tiers. Swapped, it would
    # close the cycle [M, X, Y].
    self._init_default_db()
    self._import_symbols({"X": 2, "M": None, "Y": 0})
    self._main(["add-edge", "--dependency-symbol=X", "--dependent-symbol=M"])
    self._main(["add-edge", "--dependency-symbol=M", "--dependent-symbol=Y"])

    exit_code, out = self._main(
        ["add-edge", "--dependency-symbol=X", "--dependent-symbol=Y"]
    )

    self.assertEqual(exit_code, 1)
    self.assertIn(
        "'X' (tier 2) -> 'Y' (tier 0) (follows a path: 'X' -> 'M' -> 'Y')",
        out["message"],
    )
    self.assertIn("its swap closes a cycle with the path", out["message"])
    self.assertNotIn("An edge without a mark", out["message"])
    self.assertNotIn("closes a path", out["message"])

  def test_a_refusal_lists_marked_edges_first_and_counts_hidden_ones(self):
    self._init_default_db()
    symbols = {f"Top{i}": 1 for i in range(6)}
    symbols.update({f"Leaf{i}": 0 for i in range(6)})
    symbols.update({"P": 1, "Q": 0, "R": 1, "S": 0})
    self._import_symbols(symbols)
    self._main(["add-edge", "--dependency-symbol=Q", "--dependent-symbol=P"])
    self._main(["add-edge", "--dependency-symbol=S", "--dependent-symbol=R"])

    edges = [
        {"dependency_symbol": f"Top{i}", "dependent_symbol": f"Leaf{i}"}
        for i in range(6)
    ] + [
        {"dependency_symbol": "P", "dependent_symbol": "Q"},
        {"dependency_symbol": "R", "dependent_symbol": "S"},
    ]
    _, out = self._import_edges(edges)

    message = out["message"]
    self.assertIn("8 edge(s)", message)
    self.assertLess(message.index("'P' (tier 1)"), message.index("'Top0'"))
    self.assertLess(message.index("'R' (tier 1)"), message.index("'Top0'"))
    self.assertIn("'Top2'", message)
    self.assertNotIn("'Top3'", message)
    self.assertIn("; and 3 more.", message)
    # With room for one edge, one of the two marked edges is cut off.
    with mock.patch.object(fractal_rewrite_cli, "MAX_REPORTED_EDGES", 1):
      _, short = self._import_edges(edges)
    self.assertIn("; and 7 more, 1 of them marked.", short["message"])

  def test_a_long_path_is_shortened_in_its_mark(self):
    self._init_default_db()
    chain = [f"N{i:02d}" for i in range(12)]
    tiers = {name: None for name in chain}
    tiers["N00"], tiers["N11"] = 0, 1
    self._import_symbols(tiers)
    for dependency, dependent in zip(chain, chain[1:]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])

    _, out = self._main(
        ["add-edge", "--dependency-symbol=N11", "--dependent-symbol=N00"]
    )

    path = " -> ".join(f"'{name}'" for name in chain)
    self.assertIn(f"(closes a path: {path})", out["message"])
    with mock.patch.object(fractal_rewrite_cli, "MAX_PATH_SYMBOLS", 8):
      _, short = self._main(
          ["add-edge", "--dependency-symbol=N11", "--dependent-symbol=N00"]
      )
    self.assertIn(
        "(closes a path: 'N00' -> 'N01' -> 'N02' -> 'N03' -> 'N04' -> 'N05'"
        " -> 'N06' -> (4 more) -> 'N11')",
        short["message"],
    )

  def test_remove_edge_deletes_a_recorded_edge_only(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    self._main(["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"])

    wrong_exit, wrong = self._main(
        ["remove-edge", "--dependency-symbol=B", "--dependent-symbol=A"]
    )
    exit_code, out = self._main(
        ["remove-edge", "--dependency-symbol=A", "--dependent-symbol=B"]
    )
    unknown_exit, unknown = self._main(
        ["remove-edge", "--dependency-symbol=A", "--dependent-symbol=Ghost"]
    )

    self.assertEqual((wrong_exit, exit_code, unknown_exit), (1, 0, 1))
    self.assertIn(
        "Unknown symbol(s) 'Ghost': nothing was removed", unknown["message"]
    )
    self.assertNotIn("register-symbol", unknown["message"])
    self.assertNotIn("add the edge again", unknown["message"])
    self.assertIn("No edge 'B' -> 'A' is recorded", wrong["message"])
    self.assertEqual(out["status"], "removed")
    self.assertEqual(self._edges(), [])

  def test_configure_moves_nodes_on_the_placeholder_command(self):
    # An older CLI copied the placeholder onto imported nodes, and its
    # `configure` changed only the metadata.
    self._init_default_db()
    self._import_symbols({"S": None})
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE metadata SET value = 'cargo build' WHERE key ="
        " 'verification_cmd'"
    )
    conn.commit()
    conn.close()
    self.assertEqual(
        self._verification_cmd("S"),
        fractal_rewrite_cli.DEFAULT_VERIFICATION_CMD,
    )
    register = [
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
    ]

    self._run_cli(register)
    registered = self._verification_cmd("S")
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET verification_cmd = ?",
        (fractal_rewrite_cli.DEFAULT_VERIFICATION_CMD,),
    )
    conn.commit()
    conn.close()
    res = self._run_cli(["configure", "--verification-cmd=cargo test"])

    self.assertEqual(registered, "cargo build")
    self.assertEqual(res["nodes_on_new_default"], 1)
    self.assertEqual(self._verification_cmd("S"), "cargo test")

  def test_configure_all_nodes_replaces_every_command(self):
    self._init_default_db()
    own = self._write_json(
        "own.json",
        [{"symbol": "Own", "source_file": "o.cc", "verification_cmd": "make"}],
    )
    self._run_cli(["batch-import-symbols", f"--file={own}"])

    plain = self._run_cli(["configure", "--verification-cmd=cargo build"])
    kept = self._verification_cmd("Own")
    every = self._run_cli(
        ["configure", "--verification-cmd=cargo test", "--all-nodes"]
    )

    self.assertEqual((plain["nodes_on_new_default"], kept), (0, "make"))
    self.assertEqual(every["nodes_on_new_default"], 1)
    self.assertEqual(self._verification_cmd("Own"), "cargo test")

  def test_the_contradiction_warning_handles_more_symbols_than_sql_allows(
      self,
  ):
    self._init_default_db()
    self._import_symbols({"Leaf": None, "Caller": 0})
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )
    symbols = [
        {"symbol": "Leaf", "source_file": "s.cc", "declared_tier": 1}
    ] + [
        {"symbol": f"S{i}", "source_file": "s.cc", "declared_tier": 0}
        for i in range(250)
    ]
    path = self._write_json("many.json", symbols)
    real_connect = fractal_rewrite_cli.sqlite3.connect

    def connect(*args, **kwargs):
      conn = real_connect(*args, **kwargs)
      conn.setlimit(
          fractal_rewrite_cli.sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 99
      )
      return conn

    with mock.patch.object(fractal_rewrite_cli, "SQL_CHUNK_SIZE", 40):
      with mock.patch.object(fractal_rewrite_cli.sqlite3, "connect", connect):
        exit_code, out = self._main(["batch-import-symbols", f"--file={path}"])

    self.assertEqual(exit_code, 0)
    self.assertEqual(out["imported_symbols"], 251)
    self.assertIn("1 recorded edge(s)", out["warning"])

  def test_batch_import_symbols_names_a_non_integer_field(self):
    self._init_default_db()
    for key, value in (("tier", "high"), ("line_start", "ten")):
      with self.subTest(key):
        path = self._write_json(
            "bad.json",
            [
                {"symbol": "Good", "source_file": "g.cc"},
                {"symbol": "Bad", "source_file": "b.cc", key: value},
            ],
        )

        exit_code, out = self._main(["batch-import-symbols", f"--file={path}"])

        self.assertEqual(exit_code, 1)
        self.assertIn(f"Entry 'Bad': `{key}` is {value!r}", out["message"])
    conn = fractal_rewrite_cli.get_db()
    count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    conn.close()
    self.assertEqual(count, 0)

  def _to_stage_3(self):
    self._run_cli(["advance-stage"])
    self._run_cli(
        ["register-oracle", "--name=o", "--type=black_box_cli", "--cmd=true"]
    )
    self._run_cli(["advance-stage"])

  def test_stage_3_recomputes_the_topology_after_late_edges(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "C": None})
    self._run_cli(["compute-topology"])
    # Edges an explorer adds after the topology was computed: A and B call
    # each other, and C calls A.
    for dependency, dependent in (("A", "B"), ("B", "A"), ("A", "C")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._run_cli(["advance-stage"])
    self._run_cli(
        ["register-oracle", "--name=o", "--type=black_box_cli", "--cmd=true"]
    )
    advanced = self._run_cli(["advance-stage"])

    wave = self._run_cli(["next", "--limit=5"])

    # The cycle is reported before any builder is dispatched.
    self.assertEqual(advanced["topology"]["cyclic_scc_groups"], [["A", "B"]])
    self.assertNotIn("topology", wave)
    self.assertEqual(wave["dispatched_count"], 2)
    prompts = "\n".join(
        s["Prompt"] for s in wave["dispatch_payload"]["Subagents"]
    )
    self.assertIn("Translate `A`", prompts)
    self.assertIn("Translate `B`", prompts)
    self.assertNotIn("Translate `C`", prompts)
    # An edge added once Stage 3 runs is caught by `next` itself.
    self._import_symbols({"D": None})
    self._main(["add-edge", "--dependency-symbol=C", "--dependent-symbol=D"])
    self.assertIn("topology", self._run_cli(["next", "--limit=5"]))

  def test_next_refuses_a_db_path_before_creating_its_directory(self):
    parent = os.path.join(self.temp_dir.name, "a\nb")
    with mock.patch.dict(
        os.environ, {"FRACTAL_DB_PATH": os.path.join(parent, "state.db")}
    ):
      exit_code, out = self._main(["next"])

    self.assertEqual(exit_code, 1)
    self.assertFalse(os.path.exists(parent))
    self.assertIn("state.db file path", out["message"])

  def test_stage_2_to_4_prompts_send_the_handshake_and_single_quote(self):
    self._init_default_db()
    self._import_symbols({"S": None})
    self._run_cli(["advance-stage"])
    stage_2 = self._run_cli(["next"])["dispatch_payload"]["Subagents"]
    self._run_cli(
        ["register-oracle", "--name=o", "--type=black_box_cli", "--cmd=true"]
    )
    self._run_cli(["advance-stage"])
    build = self._run_cli(["next"])["dispatch_payload"]["Subagents"]
    self._run_cli(["pass-node", "--node-id=1"])
    review = self._run_cli(["next"])["dispatch_payload"]["Subagents"]
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET status = 'COMPLETED', review_streak = 2")
    conn.commit()
    conn.close()
    self._run_cli(["advance-stage"])
    runner = self._run_cli(["next"])["dispatch_payload"]["Subagents"]
    self._run_cli(["triage-tests", "--test-target=t", "--error-signature=e"])
    debugger = self._run_cli(["next"])["dispatch_payload"]["Subagents"]

    for name, wave in (
        ("stage 2", stage_2),
        ("build", build),
        ("review", review),
        ("runner", runner),
        ("debugger", debugger),
    ):
      with self.subTest(name):
        prompt = wave[0]["Prompt"]
        self.assertIn("`send_message`", prompt)
        self.assertIn(fractal_rewrite_cli.NOT_RELAYED, prompt)
        self.assertNotIn("Terminate your response", prompt)
        self.assertNotIn('="<', prompt)
        self.assertIn("inside its single quotes", prompt)

  def test_registering_again_moves_a_node_off_the_placeholder(self):
    self._init_default_db()
    self._import_symbols({"S": None})
    self._run_cli(["configure", "--verification-cmd=cargo build"])
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET verification_cmd = ?",
        (fractal_rewrite_cli.DEFAULT_VERIFICATION_CMD,),
    )
    conn.commit()
    conn.close()

    self._import_symbols({"S": None})

    self.assertEqual(self._verification_cmd("S"), "cargo build")

  def test_a_refusal_releases_the_write_lock_before_searching_paths(self):
    self._init_default_db()
    self._import_symbols({"Top": 1, "Leaf": 0})
    locked = []
    real_error = fractal_rewrite_cli._inverted_error  # pylint: disable=protected-access

    def check_lock(*args):
      writer = fractal_rewrite_cli.sqlite3.connect(self.db_path, timeout=0.1)
      try:
        writer.execute("BEGIN IMMEDIATE")
        writer.rollback()
      except fractal_rewrite_cli.sqlite3.OperationalError:
        locked.append(True)
      finally:
        writer.close()
      return real_error(*args)

    with mock.patch.object(fractal_rewrite_cli, "_inverted_error", check_lock):
      batch_exit, _ = self._import_edges(
          [{"dependency_symbol": "Top", "dependent_symbol": "Leaf"}]
      )
      edge_exit, _ = self._main(
          ["add-edge", "--dependency-symbol=Top", "--dependent-symbol=Leaf"]
      )

    self.assertEqual((batch_exit, edge_exit), (1, 1))
    self.assertEqual(locked, [])

  def test_a_refusal_checks_paths_for_a_bounded_number_of_edges(self):
    self._init_default_db()
    symbols = {f"Top{i}": 1 for i in range(8)}
    symbols.update({f"Leaf{i}": 0 for i in range(8)})
    self._import_symbols(symbols)
    searched = []
    real_path = fractal_rewrite_cli._path  # pylint: disable=protected-access

    def count(*args):
      searched.append(args[1:])
      return real_path(*args)

    with mock.patch.object(fractal_rewrite_cli, "MAX_CHECKED_EDGES", 3):
      with mock.patch.object(fractal_rewrite_cli, "_path", count):
        _, out = self._import_edges([
            {"dependency_symbol": f"Top{i}", "dependent_symbol": f"Leaf{i}"}
            for i in range(8)
        ])

    # Two searches (back, then ahead) for each of the three checked edges.
    self.assertLen(searched, 6)
    self.assertIn("8 edge(s)", out["message"])
    self.assertIn("The last 5 were not checked for paths", out["message"])

  def test_a_refusal_marks_batch_edges_on_its_path(self):
    self._init_default_db()
    self._import_symbols({"A": 1, "B": None, "C": 0})
    self._main(["add-edge", "--dependency-symbol=C", "--dependent-symbol=B"])

    _, out = self._import_edges([
        {"dependency_symbol": "B", "dependent_symbol": "A"},
        {"dependency_symbol": "A", "dependent_symbol": "C"},
    ])

    self.assertIn("(closes a path: 'C' -> 'B' -(batch)-> 'A')", out["message"])

  def test_a_recorded_edge_a_newer_tier_contradicts_is_marked_so(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    self._main(["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"])
    self._main(["declare-tier", "--symbol=A", "--tier=1"])
    self._main(["declare-tier", "--symbol=B", "--tier=0"])

    _, out = self._main(
        ["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"]
    )

    self.assertIn(
        "'A' (tier 1) -> 'B' (tier 0) (already recorded)", out["message"]
    )
    self.assertNotIn("follows a path", out["message"])

  def test_a_refusal_says_to_leave_out_an_edge_neither_symbol_calls(self):
    self._init_default_db()
    self._import_symbols({"Top": 1, "Leaf": 0})

    _, out = self._main(
        ["add-edge", "--dependency-symbol=Top", "--dependent-symbol=Leaf"]
    )

    self.assertIn("If neither calls the other", out["message"])
    self.assertIn("leave it out", out["message"])
    self.assertIn(
        "if the dependency calls the dependent, swap its two ends",
        out["message"],
    )

  def test_the_stale_flag_is_set_by_every_change_to_symbols_or_edges(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "C": None})
    self._main(["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"])
    changes = {
        "register": lambda: self._import_symbols({"D": None}),
        "batch edges": lambda: self._import_edges(
            [{"dependency_symbol": "B", "dependent_symbol": "C"}]
        ),
        "remove edge": lambda: self._main(
            ["remove-edge", "--dependency-symbol=A", "--dependent-symbol=B"]
        ),
        "retire": lambda: self._main(["retire-symbol", "--symbol-id=4"]),
    }
    for name, change in changes.items():
      with self.subTest(name):
        self._run_cli(["compute-topology"])
        self.assertEqual(self._metadata("topology_stale"), "0")

        change()

        self.assertEqual(self._metadata("topology_stale"), "1")

  def _metadata(self, key):
    conn = fractal_rewrite_cli.get_db()
    row = conn.execute(
        "SELECT value FROM metadata WHERE key = ?", (key,)
    ).fetchone()
    conn.close()
    return row["value"] if row else None

  def test_the_contradiction_warning_reads_every_chunk(self):
    self._init_default_db()
    # `Zed` sorts last, so only a query over every chunk sees its edge.
    self._import_symbols({"Zed": None, "Caller": 0})
    self._main(
        ["add-edge", "--dependency-symbol=Zed", "--dependent-symbol=Caller"]
    )
    symbols = [
        {"symbol": f"A{i:03d}", "source_file": "s.cc", "declared_tier": 0}
        for i in range(100)
    ]
    symbols.append({"symbol": "Zed", "source_file": "s.cc", "declared_tier": 1})
    path = self._write_json("chunks.json", symbols)

    with mock.patch.object(fractal_rewrite_cli, "SQL_CHUNK_SIZE", 40):
      _, out = self._main(["batch-import-symbols", f"--file={path}"])

    self.assertIn("'Zed' (tier 1) -> 'Caller' (tier 0)", out["warning"])

  def test_batch_import_symbols_accepts_json_integers_only(self):
    self._init_default_db()
    for key, value in (
        ("tier", 1.7),
        ("tier", True),
        ("tier", "3"),
        ("line_end", 1e400),
        ("source_line_start", "x"),
        ("source_line_end", 2.0),
    ):
      with self.subTest(f"{key}={value!r}"):
        path = self._write_json(
            "bad.json", [{"symbol": "S", "source_file": "s.cc", key: value}]
        )

        exit_code, out = self._main(["batch-import-symbols", f"--file={path}"])

        self.assertEqual(exit_code, 1)
        self.assertIn("not an integer", out["message"])

  def test_rename_symbol_changes_the_symbol_file_and_target(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow", "a\nb.cc")

    refused, _ = self._main(["rename-symbol", f"--symbol-id={bad_id}"])
    still_bad, _ = self._main([
        "rename-symbol",
        f"--symbol-id={bad_id}",
        "--symbol=Still\tBad",
        "--source-file=ok.cc",
    ])
    _, out = self._main([
        "rename-symbol",
        f"--symbol-id={bad_id}",
        "--symbol=Good Row",
        "--source-file=ok.cc",
    ])

    self.assertEqual((refused, still_bad), (1, 1))
    self.assertEqual(out["source_file"], "ok.cc")
    conn = fractal_rewrite_cli.get_db()
    row = conn.execute(
        "SELECT source_symbol, source_file, target_symbol FROM isomorphism_map"
    ).fetchone()
    node = conn.execute(
        "SELECT source_symbol, source_file FROM nodes"
    ).fetchone()
    conn.close()
    self.assertEqual(tuple(node), ("Good Row", "ok.cc"))
    self.assertEqual(row["source_file"], "ok.cc")

  def test_configure_refuses_all_nodes_without_a_command(self):
    self._init_default_db()

    exit_code, out = self._main(["configure", "--all-nodes"])

    self.assertEqual(exit_code, 1)
    self.assertIn("nothing was changed", out["message"])

  def test_stage_3_prompts_run_the_campaign_default_over_the_placeholder(self):
    self._init_default_db()
    self._import_symbols({"S": None})
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE metadata SET value = 'cargo build' WHERE key ="
        " 'verification_cmd'"
    )
    conn.commit()
    conn.close()
    self._to_stage_3()

    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("Run `cargo build` until", prompt)
    self.assertNotIn(fractal_rewrite_cli.DEFAULT_VERIFICATION_CMD, prompt)

  def test_init_and_next_refuse_a_script_path_that_breaks_a_line(self):
    script = os.path.join(self.temp_dir.name, "a\nb", "fractal_rewrite_cli.py")
    with mock.patch.object(fractal_rewrite_cli, "__file__", script):
      init_exit, init = self._main(
          ["init", "--prompt=p", "--source-target=t", "--target-lang=rust"]
      )
      next_exit, nxt = self._main(["next"])

    self.assertEqual((init_exit, next_exit), (1, 1))
    for out in (init, nxt):
      self.assertIn("script path", out["message"])
      self.assertIn("Copy fractal_rewrite_cli.py", out["message"])
      self.assertNotIn("--db-path", out["message"])

  def test_add_edge_help_shows_only_the_documented_flags(self):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), self.assertRaises(SystemExit):
      fractal_rewrite_cli.main(["add-edge", "--help"])

    self.assertIn("--dependency-symbol", buf.getvalue())
    self.assertNotIn("--parent-symbol", buf.getvalue())
    self.assertNotIn("--rewrite-first", buf.getvalue())

  def test_stage_3_dispatches_a_cycle_whole_or_not_at_all(self):
    # The cycle {X, Z} and the lone Y share a tier; with room for two, the
    # wave takes the cycle, not X and Y.
    self._init_default_db()
    self._import_symbols({"X": None, "Y": None, "Z": None})
    self._main(["add-edge", "--dependency-symbol=X", "--dependent-symbol=Z"])
    self._main(["add-edge", "--dependency-symbol=Z", "--dependent-symbol=X"])
    self._to_stage_3()

    wave = self._run_cli(["next", "--limit=2"])
    one = self._run_cli(["next", "--limit=1"])

    roles = sorted(
        re.search(r"Translate `(\w+)`", s["Prompt"]).group(1)
        for s in wave["dispatch_payload"]["Subagents"]
    )
    self.assertEqual(roles, ["X", "Z"])
    self.assertEqual(one["dispatched_count"], 1)
    self.assertIn(
        "Translate `Y`", one["dispatch_payload"]["Subagents"][0]["Prompt"]
    )

  def test_stage_3_splits_a_cycle_larger_than_the_limit(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "C": None})
    for dependency, dependent in (("A", "B"), ("B", "C"), ("C", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()

    wave = self._run_cli(["next", "--limit=2"])
    rest = self._run_cli(["next", "--limit=2"])

    self.assertEqual(
        (wave["dispatched_count"], rest["dispatched_count"]), (2, 1)
    )

  def test_stage_3_names_blocked_nodes_when_nothing_runs(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    self._main(["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"])
    self._to_stage_3()
    self._run_cli(["next"])
    # An edge that closes a cycle behind the stale-flag's back, as an older
    # CLI or a hand edit would leave it.
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET status = 'PENDING'")
    conn.execute(
        "INSERT INTO edges (parent_id, child_id) SELECT b.node_id, a.node_id"
        " FROM nodes a, nodes b WHERE a.source_symbol = 'A' AND"
        " b.source_symbol = 'B'"
    )
    conn.execute("UPDATE metadata SET value = '0' WHERE key = 'topology_stale'")
    conn.commit()
    conn.close()

    stalled = self._run_cli(["next"])

    self.assertEqual(stalled["dispatched_count"], 0)
    self.assertEqual(
        {(b["source_symbol"], b["waits_on"]) for b in stalled["blocked"]},
        {("A", "B"), ("B", "A")},
    )
    self.assertIn("compute-topology", stalled["blocked_hint"])

  def test_reset_refuses_a_finished_item_without_force(self):
    node_id = self._register_single_node()
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET status = 'COMPLETED', review_streak = 2")
    conn.execute(
        "INSERT INTO triage_queue (test_name, error_signature, failing_tier,"
        " status) VALUES ('t', 'e', 0, 'RESOLVED')"
    )
    conn.commit()
    conn.close()

    node_exit, node = self._main(["reset-node", f"--node-id={node_id}"])
    bug_exit, bug = self._main(["reset-bug", "--bug-id=1"])
    forced_exit, forced = self._main(
        ["reset-node", f"--node-id={node_id}", "--force"]
    )

    self.assertEqual((node_exit, bug_exit, forced_exit), (1, 1, 0))
    self.assertIn("is COMPLETED", node["message"])
    self.assertIn("is RESOLVED", bug["message"])
    self.assertEqual(forced["new_status"], "PENDING")

  def test_errors_share_one_shape(self):
    self._init_default_db()

    review_exit, review = self._main(
        ["record-review", "--node-id=99", "--status=CLEAN"]
    )
    advance_exit, advance = self._main(["advance-stage"])

    self.assertEqual((review_exit, advance_exit), (1, 1))
    for out in (review, advance):
      self.assertEqual(out["status"], "error")
      self.assertIn("message", out)
      self.assertNotIn("error", out)

  def test_compute_topology_handles_a_deep_chain_without_recursion(self):
    self._init_default_db()
    depth = 3000
    names = [f"N{i}" for i in range(depth)]
    self._import_symbols({name: None for name in names})
    # Callers first, so a depth-first search walks the whole chain.
    edges = [
        {"dependency_symbol": dependency, "dependent_symbol": dependent}
        for dependency, dependent in zip(names, names[1:])
    ][::-1]
    self._import_edges(edges)

    with mock.patch.object(
        fractal_rewrite_cli.sys, "setrecursionlimit", side_effect=AssertionError
    ):
      topo = self._run_cli(["compute-topology"])

    self.assertEqual(topo["max_tier"], depth - 1)
    self.assertEqual(topo["cyclic_sccs"], 0)

  def test_the_gate_indexes_exist_on_new_and_migrated_databases(self):
    self._init_default_db()
    conn = fractal_rewrite_cli.get_db()
    conn.execute("DROP INDEX edges_child")
    conn.execute("DROP INDEX nodes_scc")
    conn.commit()
    conn.close()

    conn = fractal_rewrite_cli.get_db()
    names = {
        r["name"]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )
    }
    conn.close()

    self.assertLessEqual({"edges_child", "nodes_scc"}, names)

  def test_reviewers_can_hand_back_a_node_they_cannot_judge(self):
    node_id = self._register_single_node()
    self._to_stage_3()
    self._run_cli(["pass-node", f"--node-id={node_id}"])

    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("cannot reach a verdict", prompt)
    self.assertIn(f"hand-back --node-id={node_id} --reason='<why>'`", prompt)
    self.assertNotIn("reset-node", prompt)

  def test_retire_symbol_checks_the_row_that_takes_its_edges(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow")
    self._unmapped("Bad Row", "Other", "Leaf")
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Bad\nRow"]
    )
    good_id = self._symbol_id("Bad Row")

    same_exit, _ = self._main(
        ["retire-symbol", f"--symbol-id={bad_id}", f"--into-symbol-id={bad_id}"]
    )
    other_exit, other = self._main([
        "retire-symbol",
        f"--symbol-id={bad_id}",
        f"--into-symbol-id={self._symbol_id('Other')}",
    ])
    # A row whose node is gone cannot take the edges.
    self._main(["retire-symbol", f"--symbol-id={self._symbol_id('Other')}"])
    gone_exit, gone = self._main([
        "retire-symbol",
        f"--symbol-id={bad_id}",
        f"--into-symbol-id={self._symbol_id('Other')}",
    ])

    self.assertEqual((same_exit, other_exit, gone_exit), (1, 1, 1))
    self.assertIn("not 'Bad\\nRow'", other["message"])
    self.assertIn("has no node", gone["message"])
    self.assertEqual(self._raw_edges(), [("Leaf", "Bad\nRow")])

    _, retired = self._main([
        "retire-symbol",
        f"--symbol-id={bad_id}",
        f"--into-symbol-id={good_id}",
    ])
    self.assertEqual(retired["into_symbol"], "Bad Row")
    self.assertEqual(self._raw_edges(), [("Leaf", "Bad Row")])

  def _symbol_id(self, symbol):
    conn = fractal_rewrite_cli.get_db()
    row = conn.execute(
        "SELECT symbol_id FROM isomorphism_map WHERE source_symbol = ?",
        (symbol,),
    ).fetchone()
    conn.close()
    return int(row["symbol_id"])

  def test_retire_symbol_drops_a_self_edge_and_duplicate_edges(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow")
    self._unmapped("Bad Row", "Leaf")
    for dependency, dependent in (
        ("Bad Row", "Bad\nRow"),
        ("Leaf", "Bad\nRow"),
        ("Leaf", "Bad Row"),
    ):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])

    exit_code, retired = self._main([
        "retire-symbol",
        f"--symbol-id={bad_id}",
        f"--into-symbol-id={self._symbol_id('Bad Row')}",
    ])

    self.assertEqual(exit_code, 0)
    self.assertEqual(
        retired["removed_edges"],
        [{"dependency_symbol": "Bad Row", "dependent_symbol": "Bad\nRow"}],
    )
    self.assertLen(retired["moved_edges"], 1)
    # The moved edge was already there, so it is recorded once.
    self.assertEqual(self._raw_edges(), [("Leaf", "Bad Row")])

  def test_retire_symbol_without_a_target_warns_about_deleted_edges(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow")
    self._unmapped("Leaf")
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Bad\nRow"]
    )

    _, retired = self._main(["retire-symbol", f"--symbol-id={bad_id}"])

    self.assertIn("pass `--into-symbol-id`", retired["warning"])
    self.assertEqual(self._raw_edges(), [])

  def test_retire_symbol_warns_when_a_moved_edge_contradicts_a_tier(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow")
    self._import_symbols({"Bad Row": 0, "Leaf": 1})
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Bad\nRow"]
    )

    _, retired = self._main([
        "retire-symbol",
        f"--symbol-id={bad_id}",
        f"--into-symbol-id={self._symbol_id('Bad Row')}",
    ])

    self.assertIn("'Leaf' (tier 1) -> 'Bad Row' (tier 0)", retired["warning"])

  def test_rename_symbol_refusals_name_their_reason(self):
    self._init_default_db()
    self._unmapped("Fine", "Taken")
    fine_id = self._symbol_id("Fine")
    self._main(["retire-symbol", f"--symbol-id={self._symbol_id('Taken')}"])

    noop_exit, noop = self._main(
        ["rename-symbol", f"--symbol-id={fine_id}", "--symbol=Fine"]
    )
    retired_exit, retired = self._main(
        ["rename-symbol", f"--symbol-id={fine_id}", "--symbol=Taken"]
    )

    self.assertEqual((noop_exit, retired_exit), (1, 1))
    self.assertIn("already has that symbol and source file", noop["message"])
    # `Taken` is another symbol, so nothing can merge: no commands to run,
    # since registering it again would overwrite that row's source.
    self.assertIn("since retired", retired["message"])
    self.assertIn("Choose another name", retired["message"])
    self.assertNotIn("register-symbol", retired["message"])
    self.assertNotIn("retire-symbol", retired["message"])
    self._unmapped("Live")
    live_exit, live = self._main(
        ["rename-symbol", f"--symbol-id={fine_id}", "--symbol=Live"]
    )
    self.assertEqual(live_exit, 1)
    self.assertIn("Choose another name", live["message"])
    self.assertNotIn("since retired", live["message"])
    self.assertNotIn("retire-symbol", live["message"])

  def test_rename_symbol_renames_a_target_that_followed_the_symbol(self):
    self._init_default_db()
    self._unmapped("Old")
    symbol_id = self._symbol_id("Old")

    self._main(["rename-symbol", f"--symbol-id={symbol_id}", "--symbol=New"])

    conn = fractal_rewrite_cli.get_db()
    target = conn.execute(
        "SELECT target_symbol FROM isomorphism_map WHERE symbol_id = ?",
        (symbol_id,),
    ).fetchone()["target_symbol"]
    conn.close()
    self.assertEqual(target, "New")

  def test_stage_3_reviewer_prompt_runs_the_campaign_default(self):
    self._init_default_db()
    self._import_symbols({"S": None})
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE metadata SET value = 'cargo build' WHERE key ="
        " 'verification_cmd'"
    )
    conn.commit()
    conn.close()
    self._to_stage_3()
    self._run_cli(["next"])
    self._run_cli(["pass-node", "--node-id=1"])

    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("Run verification command: `cargo build`", prompt)

  def test_add_edge_needs_both_ends(self):
    self._init_default_db()
    with contextlib.redirect_stderr(io.StringIO()):
      with self.assertRaises(SystemExit):
        fractal_rewrite_cli.main(["add-edge", "--dependency-symbol=A"])

  def test_already_recorded_edges_get_their_own_advice(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    self._main(["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"])
    self._main(["declare-tier", "--symbol=A", "--tier=1"])
    self._main(["declare-tier", "--symbol=B", "--tier=0"])

    _, out = self._main(
        ["add-edge", "--dependency-symbol=A", "--dependent-symbol=B"]
    )

    self.assertIn(
        "An edge marked `already recorded` contradicts a tier", out["message"]
    )

  def test_batch_import_symbols_refuses_integers_past_64_bits(self):
    self._init_default_db()
    for key, value in (("tier", 10**23), ("line_start", 2**63)):
      with self.subTest(key):
        path = self._write_json(
            "big.json", [{"symbol": "S", "source_file": "s.cc", key: value}]
        )

        exit_code, out = self._main(["batch-import-symbols", f"--file={path}"])

        self.assertEqual(exit_code, 1)
        self.assertIn("64-bit", out["message"])

  def test_a_refusal_survives_a_node_retired_while_it_is_built(self):
    self._init_default_db()
    self._import_symbols({"A": 1, "B": None, "C": 0})
    self._main(["add-edge", "--dependency-symbol=C", "--dependent-symbol=B"])
    self._main(["add-edge", "--dependency-symbol=B", "--dependent-symbol=A"])
    real_error = fractal_rewrite_cli._inverted_error  # pylint: disable=protected-access

    def retire_b_first(*args):
      other = fractal_rewrite_cli.sqlite3.connect(self.db_path)
      other.execute("DELETE FROM nodes WHERE source_symbol = 'B'")
      other.commit()
      other.close()
      return real_error(*args)

    with mock.patch.object(
        fractal_rewrite_cli, "_inverted_error", retire_b_first
    ):
      exit_code, out = self._main(
          ["add-edge", "--dependency-symbol=A", "--dependent-symbol=C"]
      )

    self.assertEqual(exit_code, 1)
    self.assertIn("(a retired symbol)", out["message"])

  def test_status_and_stage_2_show_the_campaign_command(self):
    self._run_cli([
        "init",
        "--prompt=p",
        "--source-target=t",
        "--target-lang=rust",
        "--verification-cmd=cargo build",
    ])
    self._import_symbols({"S": None})
    self._run_cli(["advance-stage"])

    status = self._run_cli(["status"])
    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertEqual(status["verification_cmd"], "cargo build")
    self.assertIn("current verification command is `cargo build`", prompt)

  def test_triage_tests_keeps_a_gtest_failure_over_its_status_line(self):
    self._init_default_db()
    log = (
        "[ RUN      ] Lexer.Subnormal\n"
        "lexer_test.cc:42: Failure\n"
        "Expected equality of these values:\n"
        + "[       OK ] Lexer.Other (0 ms)\n" * 40
        + "[  FAILED  ] Lexer.Subnormal (1 ms)\n"
        "[==========] 41 tests ran.\n"
        "[  FAILED  ] 1 test, listed below:\n"
        "[  FAILED  ] Lexer.Subnormal\n"
    )
    fake_stdin = io.StringIO(log)
    fake_stdin.isatty = lambda: False
    with mock.patch.object(fractal_rewrite_cli.sys, "stdin", fake_stdin):
      out = self._run_cli(["triage-tests", "--test-target=//expr:lexer_test"])

    self.assertTrue(
        out["error_signature"].startswith("lexer_test.cc:42: Failure\n...\n")
    )

  def test_stage_3_never_dispatches_more_than_the_limit(self):
    self._init_default_db()
    names = [f"C{i}" for i in range(5)]
    self._import_symbols({"Y": None, **{name: None for name in names}})
    for dependency, dependent in zip(names, names[1:] + names[:1]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()

    waves = [self._run_cli(["next", "--limit=2"]) for _ in range(4)]

    # Y comes first, and the cycle does not fit in the one slot it leaves; the
    # cycle then fills the next waves, in parts.
    self.assertEqual([w["dispatched_count"] for w in waves], [1, 2, 2, 1])
    self.assertIn(
        "Translate `Y`", waves[0]["dispatch_payload"]["Subagents"][0]["Prompt"]
    )
    first = waves[1]["dispatch_payload"]["Subagents"][0]["Prompt"]
    self.assertIn("one of 5 that call each other", first)
    self.assertIn("a later wave builds it", first)
    self.assertNotIn("dispatched in this wave", first)

  def test_stage_3_skips_a_cycle_that_does_not_fit_after_another_group(self):
    # Y comes first, so the cycle {X, Z} has one slot left and waits.
    self._init_default_db()
    self._import_symbols({"Y": None, "X": None, "Z": None})
    self._main(["add-edge", "--dependency-symbol=X", "--dependent-symbol=Z"])
    self._main(["add-edge", "--dependency-symbol=Z", "--dependent-symbol=X"])
    self._to_stage_3()

    wave = self._run_cli(["next", "--limit=2"])

    roles = [
        re.search(r"Translate `(\w+)`", sub["Prompt"]).group(1)
        for sub in wave["dispatch_payload"]["Subagents"]
    ]
    self.assertEqual(roles, ["Y"])

  def test_a_cycle_member_is_reviewed_only_once_every_peer_is_written(self):
    self._init_default_db()
    self._import_symbols({"X": None, "Z": None})
    self._main(["add-edge", "--dependency-symbol=X", "--dependent-symbol=Z"])
    self._main(["add-edge", "--dependency-symbol=Z", "--dependent-symbol=X"])
    self._to_stage_3()
    self._run_cli(["next", "--limit=2"])
    x_id = self._node_id("X")
    z_id = self._node_id("Z")
    self._run_cli(["pass-node", f"--node-id={x_id}"])

    waiting = self._run_cli(["next"])
    self._set_status(z_id, "FAILED")
    failed = self._run_cli(["next"])
    self._main(["reset-node", f"--node-id={z_id}", "--force"])
    self._set_status(z_id, "PROGRESSIVE_REVIEW")
    both = self._run_cli(["next"])

    self.assertEqual(waiting["dispatched_count"], 0)
    self.assertIn("in_flight", waiting)
    self.assertEqual(failed["dispatched_count"], 0)
    self.assertEqual(
        [b["source_symbol"] for b in failed["failed_blockers"]], ["Z"]
    )
    self.assertEqual(both["dispatched_count"], 2)
    review = both["dispatch_payload"]["Subagents"][0]["Prompt"]
    self.assertIn("Every one of them is written", review)

  def _node_id(self, symbol):
    conn = fractal_rewrite_cli.get_db()
    row = conn.execute(
        "SELECT node_id FROM nodes WHERE source_symbol = ?", (symbol,)
    ).fetchone()
    conn.close()
    return int(row["node_id"])

  def _set_status(self, node_id, status):
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET status = ? WHERE node_id = ?", (status, node_id)
    )
    conn.commit()
    conn.close()

  def test_a_cycle_peer_is_named_by_its_own_target_symbol(self):
    self._init_default_db()
    path = self._write_json(
        "cycle.json",
        [
            {
                "symbol": "X",
                "source_file": "s.cc",
                "target_symbol": "x_rs",
                "target_file": "x.rs",
            },
            {
                "symbol": "Z`q",
                "source_file": "s.cc",
                "target_symbol": "z_rs",
                "target_file": "z.rs",
            },
        ],
    )
    self._run_cli(["batch-import-symbols", f"--file={path}"])
    self._main(["add-edge", "--dependency-symbol=X", "--dependent-symbol=Z`q"])
    self._main(["add-edge", "--dependency-symbol=Z`q", "--dependent-symbol=X"])
    self._to_stage_3()

    prompts = [
        sub["Prompt"]
        for sub in self._run_cli(["next"])["dispatch_payload"]["Subagents"]
    ]

    x_prompt = next(p for p in prompts if "Translate `X`" in p)
    self.assertIn("``Z`q`` -> `z_rs` in `z.rs`", x_prompt)
    self.assertNotIn("`Z`q` ->", x_prompt)

  def test_a_prompt_names_only_the_peers_its_symbol_calls(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "C": None})
    for dependency, dependent in (("A", "B"), ("B", "C"), ("C", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()

    prompts = {
        re.search(r"Translate `(\w+)`", sub["Prompt"]).group(1): sub["Prompt"]
        for sub in self._run_cli(["next"])["dispatch_payload"]["Subagents"]
    }

    # B calls A only, so its prompt names A and not C.
    self.assertIn("- `A` -> `A`", prompts["B"])
    self.assertNotIn("- `C` ->", prompts["B"])
    self.assertIn("its builder starts in this wave", prompts["B"])

  def test_hand_backs_are_capped(self):
    node_id = self._register_single_node()
    self._to_stage_3()
    self._run_cli(["pass-node", f"--node-id={node_id}"])

    outs = []
    for _ in range(fractal_rewrite_cli.MAX_HAND_BACKS):
      prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
          "Prompt"
      ]
      outs.append(self._run_printed(prompt, 2))
    final = self._run_cli(["next"])
    not_in_review = self._main(
        ["hand-back", f"--node-id={node_id}", "--reason=x"]
    )

    self.assertEqual(
        [out["new_status"] for _, out in outs],
        ["PROGRESSIVE_REVIEW", "PROGRESSIVE_REVIEW", "FAILED"],
    )
    self.assertEqual(final["dispatched_count"], 0)
    self.assertIn("Handed back", final["failed_blockers"][0]["last_error"])
    self.assertEqual(not_in_review[0], 1)
    self._main(["reset-node", f"--node-id={node_id}"])
    conn = fractal_rewrite_cli.get_db()
    count = conn.execute(
        "SELECT hand_backs FROM nodes WHERE node_id = ?", (node_id,)
    ).fetchone()[0]
    conn.close()
    self.assertEqual(count, 0)

  def test_blocked_nodes_are_capped_and_counted(self):
    self._init_default_db()
    names = [f"D{i:02d}" for i in range(25)]
    self._import_symbols({"Root": None, **{name: None for name in names}})
    for name in names:
      self._main(
          ["add-edge", "--dependency-symbol=Root", f"--dependent-symbol={name}"]
      )
    self._to_stage_3()
    self._run_cli(["next"])
    self._set_status(self._node_id("Root"), "PROGRESSIVE_REVIEW")
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET status = 'PENDING', review_streak = 0 WHERE"
        " source_symbol = 'Root'"
    )
    # Root now waits on every D, a cycle the stale flag does not know of.
    conn.execute(
        "INSERT INTO edges (parent_id, child_id) SELECT d.node_id, r.node_id"
        " FROM nodes d, nodes r WHERE r.source_symbol = 'Root' AND"
        " d.source_symbol != 'Root'"
    )
    conn.execute("UPDATE metadata SET value = '0' WHERE key = 'topology_stale'")
    conn.commit()
    conn.close()

    stalled = self._run_cli(["next"])

    self.assertLen(stalled["blocked"], fractal_rewrite_cli.MAX_REPORTED_BLOCKED)
    self.assertEqual(stalled["blocked_count"], 50)

  def test_integer_flags_refuse_values_past_64_bits(self):
    self._init_default_db()
    for argv in (
        [
            "register-symbol",
            "--symbol=S",
            "--source-file=s.cc",
            "--line-start=9223372036854775808",
            "--line-end=1",
        ],
        ["declare-tier", "--symbol=S", "--tier=-9223372036854775809"],
        ["reset-node", "--node-id=9223372036854775808"],
    ):
      with self.subTest(argv[0]):
        err = io.StringIO()
        with (
            contextlib.redirect_stderr(err),
            self.assertRaises(SystemExit) as e,
        ):
          fractal_rewrite_cli.main(argv)
        self.assertEqual(e.exception.code, 2)
        self.assertIn("64-bit", err.getvalue())

  def test_a_bad_typename_map_is_an_error_not_a_traceback(self):
    self._init_default_db()
    for value in ("{not json", '["a"]', '{"builder": 3}'):
      with self.subTest(value):
        exit_code, out = self._main(["next", f"--typename-map={value}"])
        self.assertEqual(exit_code, 1)
        self.assertIn("--typename-map", out["message"])

  def test_a_plain_tier_starts_a_node_but_declares_nothing(self):
    self._init_default_db()
    path = self._write_json(
        "old.json",
        [
            {"symbol": "Leaf", "source_file": "s.cc", "tier": 1},
            {"symbol": "Caller", "source_file": "s.cc", "tier": 0},
        ],
    )
    self._run_cli(["batch-import-symbols", f"--file={path}"])
    self._run_cli([
        "register-symbol",
        "--symbol=Flag",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
        "--tier=3",
    ])

    exit_code, _ = self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Caller"]
    )
    conn = fractal_rewrite_cli.get_db()
    tiers = dict(
        conn.execute("SELECT source_symbol, tier FROM nodes").fetchall()
    )
    conn.close()

    self.assertEqual(exit_code, 0)
    self.assertEqual(tiers, {"Leaf": 1, "Caller": 0, "Flag": 3})
    for symbol in ("Leaf", "Caller", "Flag"):
      self.assertIsNone(self._declared_tier(symbol))

  def test_a_retired_name_holder_is_cleared_by_running_the_advice(self):
    self._init_default_db()
    bad_id = self._insert_old_row("Bad\nRow")
    self._unmapped("Bad Row", "Leaf")
    self._main(
        ["add-edge", "--dependency-symbol=Leaf", "--dependent-symbol=Bad\nRow"]
    )
    self._main(["retire-symbol", f"--symbol-id={self._symbol_id('Bad Row')}"])

    remedy = self._run_cli(["next"])["unusable_symbols"][0]["remedy"]
    rename_exit, renamed = self._run_printed(remedy, 0)
    commands = re.findall(r"(`+) ?(.+?) ?\1(?!`)", renamed["message"])
    register_exit, _ = self._run_printed(renamed["message"], 0)
    retire_exit, retired = self._run_printed(renamed["message"], 1)

    self.assertEqual((rename_exit, register_exit, retire_exit), (1, 0, 0))
    # Runnable as printed: each carries the script and state.db path.
    for _, body in commands:
      self.assertTrue(body.startswith("python3 "), body)
      self.assertIn(f"--db-path={self.db_path}", body)
    self.assertIn("was retired", renamed["message"])
    self.assertIn(f"--symbol-id={bad_id}", renamed["message"])
    self.assertEqual(self._raw_edges(), [("Leaf", "Bad Row")])
    self.assertEqual(retired["into_symbol"], "Bad Row")

  def test_a_refusal_reads_one_snapshot_of_the_graph(self):
    self._init_default_db()
    self._import_symbols({"A": 1, "B": None, "C": 0})
    self._main(["add-edge", "--dependency-symbol=C", "--dependent-symbol=B"])
    self._main(["add-edge", "--dependency-symbol=B", "--dependent-symbol=A"])
    real_dependents = fractal_rewrite_cli._dependents  # pylint: disable=protected-access

    def retire_b_after_reading(*args):
      result = real_dependents(*args)
      other = fractal_rewrite_cli.sqlite3.connect(self.db_path)
      other.execute("DELETE FROM nodes WHERE source_symbol = 'B'")
      other.commit()
      other.close()
      return result

    with mock.patch.object(
        fractal_rewrite_cli, "_dependents", retire_b_after_reading
    ):
      exit_code, out = self._main(
          ["add-edge", "--dependency-symbol=A", "--dependent-symbol=C"]
      )

    # The path is named from the graph the search read, not a later one.
    self.assertEqual(exit_code, 1)
    self.assertIn("'C' -> 'B' -> 'A'", out["message"])
    self.assertNotIn("(a retired symbol)", out["message"])

  def test_reset_takes_a_claimed_node_and_a_forced_bug(self):
    node_id = self._register_single_node()
    self._set_status(node_id, "IN_PROGRESS")
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "INSERT INTO triage_queue (test_name, error_signature, failing_tier,"
        " status) VALUES ('t', 'e', 0, 'RESOLVED')"
    )
    conn.commit()
    conn.close()

    node_exit, node = self._main(["reset-node", f"--node-id={node_id}"])
    bug_exit, bug = self._main(["reset-bug", "--bug-id=1", "--force"])

    self.assertEqual((node_exit, bug_exit), (0, 0))
    self.assertEqual(node["new_status"], "PENDING")
    self.assertEqual(bug["status"], "reset")

  def test_init_creates_the_gate_indexes_itself(self):
    self._init_default_db()

    # A raw connection: `get_db` would create them while migrating.
    conn = fractal_rewrite_cli.sqlite3.connect(self.db_path)
    names = {
        r[0]
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'index'"
        )
    }
    conn.close()

    self.assertLessEqual({"edges_child", "nodes_scc"}, names)

  def test_triage_tests_keeps_the_exception_ending_a_traceback(self):
    self._init_default_db()
    cases = {
        "plain": (
            (
                "Error: cache miss, retrying\n"
                "Traceback (most recent call last):\n"
                '  File "x.py", line 3, in f\n'
                "    raise Exception('boom')\n"
                "Exception: boom\n"
            ),
            "Exception: boom",
        ),
        "bare": (
            (
                "Traceback (most recent call last):\n"
                '  File "x.py", line 3, in f\n'
                "    next(it)\n"
                "StopIteration\n"
            ),
            "StopIteration",
        ),
        "chained": (
            (
                "Traceback (most recent call last):\n"
                '  File "x.py", line 2, in f\n'
                "KeyError: 'k'\n\n"
                "During handling of the above exception, another exception"
                " occurred:\n\n"
                "Traceback (most recent call last):\n"
                '  File "x.py", line 4, in f\n'
                "ValueError: bad token\n"
            ),
            "ValueError: bad token",
        ),
        "doctest": (
            (
                'File "lexer.txt", line 4, in lexer.txt\n'
                "Failed example:\n"
                "    parse('x')\n"
                "Exception raised:\n"
                "    Traceback (most recent call last):\n"
                '      File "<doctest>", line 1, in <module>\n'
                "    ValueError: bad token 'x'\n"
                "**********************************************************\n"
            ),
            "ValueError: bad token 'x'",
        ),
        "separator": (
            (
                "Traceback (most recent call last):\n"
                '  File "x.py", line 4, in f\n'
                "ValueError: one\n"
                "----------------------------------------\n"
                "Ran 3 tests\n"
            ),
            "ValueError: one",
        ),
        "star separator": (
            (
                "Traceback (most recent call last):\n"
                '  File "x.py", line 4, in f\n'
                "ValueError: two\n"
                "****************************************\n"
                "Ran 3 tests\n"
            ),
            "ValueError: two",
        ),
        "less indented": (
            (
                "Exception raised:\n"
                "    Traceback (most recent call last):\n"
                '      File "<doctest>", line 1, in <module>\n'
                "    ValueError: three\n"
                "Expected nothing\n"
            ),
            "ValueError: three",
        ),
        "chained head": (
            (
                "Traceback (most recent call last):\n"
                '  File "x.py", line 2, in f\n'
                "KeyError: 'k'\n"
                "The above exception was the direct cause of the following"
                " exception:\n"
                "summary\n"
            ),
            "KeyError: 'k'",
        ),
        "multi-line": (
            (
                "Traceback (most recent call last):\n"
                '  File "x.py", line 4, in f\n'
                "AssertionError: Lists differ:\n"
                "- [1, 2]\n"
                "+ [1, 3]\n\n"
                "----------------------------------------\n"
            ),
            "AssertionError: Lists differ:\n- [1, 2]\n+ [1, 3]",
        ),
    }
    for name, (log, expected) in cases.items():
      with self.subTest(name):
        # As a runner prints it: a blank line after the traceback, then its
        # summary.
        signature = fractal_rewrite_cli._error_signature(  # pylint: disable=protected-access
            log + "\n" + "summary line\n" * 40
        )
        self.assertTrue(signature.startswith(expected + "\n...\n"), signature)

  def test_triage_tests_keeps_a_unittest_failure_line(self):
    self._init_default_db()
    log = (
        "...F.\n"
        + "=" * 70
        + "\nFAIL: test_parse_subnormal (lexer_test.LexerTest)\n"
        + "-" * 70
        + "\nTraceback (most recent call last):\n"
        '  File "lexer_test.py", line 42, in test_parse_subnormal\n'
        "    self.assertEqual(parse('1e-310'), 1e-310)\n"
        "AssertionError: 0.0 != 1e-310\n\n"
        + "-" * 70
        + "\nRan 5 tests in 0.010s\n\n"
        + "FAILED (failures=1)\n" * 20
    )
    fake_stdin = io.StringIO(log)
    fake_stdin.isatty = lambda: False
    with mock.patch.object(fractal_rewrite_cli.sys, "stdin", fake_stdin):
      out = self._run_cli(["triage-tests", "--test-target=//expr:lexer_test"])

    self.assertTrue(
        out["error_signature"].startswith("AssertionError: 0.0 != 1e-310\n"),
        out["error_signature"],
    )

  def test_a_builder_may_pass_on_any_unwritten_member_of_its_cycle(self):
    # A -> B -> C -> A at --limit=1, so the cycle goes out one member a wave.
    # The second builder's target also fails on calls among members it does
    # not call, and `cycle-peers` tells it which are not written yet.
    self._init_default_db()
    path = self._write_json(
        "cycle.json",
        [
            {
                "symbol": name,
                "source_file": "s.cc",
                "target_symbol": f"{name.lower()}_rs",
                "target_file": f"{name.lower()}.rs",
            }
            for name in ("A", "B", "C")
        ],
    )
    self._run_cli(["batch-import-symbols", f"--file={path}"])
    for dependency, dependent in (("A", "B"), ("B", "C"), ("C", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()

    def builder(wave):
      prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]
      node_id = int(re.search(r"pass-node --node-id=(\d+)", prompt).group(1))
      return prompt, node_id

    _, first_id = builder(self._run_cli(["next", "--limit=1"]))
    self._run_cli(["pass-node", f"--node-id={first_id}"])
    prompt, second_id = builder(self._run_cli(["next", "--limit=1"]))
    _, peers = self._run_printed(prompt, 0)
    _, unwritten = self._run_printed(prompt, 1)
    ghost_exit, _ = self._main(["cycle-peers", "--node-id=999"])

    self.assertIn("members of this cycle that are not written yet", prompt)
    self.assertIn("`cycle-peers` lists as not written", prompt)
    self.assertEqual(peers["node_id"], second_id)
    self.assertEqual((peers["member_count"], peers["peer_count"]), (3, 2))
    written = {p["node_id"]: p["written"] for p in peers["peers"]}
    self.assertTrue(written.pop(first_id))
    self.assertEqual(list(written.values()), [False])
    names = {s: f"{s.lower()}_rs" for s in ("A", "B", "C")}
    for peer in peers["peers"]:
      self.assertEqual(peer["target_symbol"], names[peer["source_symbol"]])
    self.assertEqual(unwritten["peer_count"], 1)
    self.assertNotIn(first_id, [p["node_id"] for p in unwritten["peers"]])
    self.assertEqual(ghost_exit, 1)

  def test_cycle_peers_is_capped_and_looks_up_one_symbol(self):
    self._init_default_db()
    names = [f"P{i}" for i in range(5)]
    self._import_symbols({"X": None, **{name: None for name in names}})
    for name in names:
      self._main(
          ["add-edge", f"--dependency-symbol={name}", "--dependent-symbol=X"]
      )
      self._main(
          ["add-edge", "--dependency-symbol=X", f"--dependent-symbol={name}"]
      )
    self._run_cli(["compute-topology"])
    x_id = self._node_id("X")

    _, capped = self._main(["cycle-peers", f"--node-id={x_id}", "--max=2"])
    _, one = self._main(["cycle-peers", f"--node-id={x_id}", "--symbol=P3"])

    self.assertEqual((capped["peer_count"], len(capped["peers"])), (5, 2))
    self.assertEqual([p["source_symbol"] for p in one["peers"]], ["P3"])
    _, uncapped = self._main(["cycle-peers", f"--node-id={x_id}"])
    self.assertLen(uncapped["peers"], uncapped["peer_count"])

  def test_an_oversized_cycle_waits_for_a_wave_without_other_builders(self):
    # A 4-member cycle at --limit=3: it does not start beside Y, which comes
    # first; with no other builder taken it starts in the room reviewers
    # leave, and once started its PENDING members get room ahead of them.
    self._init_default_db()
    names = [f"C{i}" for i in range(4)]
    self._import_symbols(
        {"Y": None, "R1": None, "R2": None, **{n: None for n in names}}
    )
    for dependency, dependent in zip(names, names[1:] + names[:1]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    for name in ("R1", "R2"):
      self._set_status(self._node_id(name), "COMPLETED")

    def builders(wave):
      return [
          re.search(r"Translate `(\w+)`", sub["Prompt"]).group(1)
          for sub in wave["dispatch_payload"]["Subagents"]
          if "Builder" in sub["Role"]
      ]

    # Y is unblocked too and sorts first: only `not chosen` holds the cycle.
    first = self._run_cli(["next", "--limit=3"])
    for name in ("R1", "R2"):
      self._set_status(self._node_id(name), "PROGRESSIVE_REVIEW")
    # Two reviewers ready, Y running: one slot left, and the cycle starts.
    second = self._run_cli(["next", "--limit=3"])
    # The reviewers' nodes go back to review; the started cycle's three
    # PENDING members take the whole wave ahead of them.
    for name in ("R1", "R2"):
      self._set_status(self._node_id(name), "PROGRESSIVE_REVIEW")
    third = self._run_cli(["next", "--limit=3"])

    self.assertEqual(builders(first), ["Y"])
    self.assertEqual(second["dispatched_count"], 3)
    self.assertLen(builders(second), 1)
    self.assertIn(builders(second)[0], names)
    self.assertLen(builders(third), 3)
    self.assertEqual(third["dispatched_count"], 3)
    self.assertLessEqual(set(builders(third)), set(names))

  def test_a_started_small_cycle_takes_its_room_ahead_of_a_reviewer(self):
    # A started 3-member cycle (C2 written, C0 and C1 PENDING) beside a ready
    # reviewer at --limit=2: s35's admission, which took a cycle only when it
    # fit the room reviewers left, would have sent the reviewer and split
    # nothing; now the cycle's two PENDING members take the wave.
    self._init_default_db()
    names = [f"C{i}" for i in range(3)]
    self._import_symbols({"R": None, **{n: None for n in names}})
    for dependency, dependent in zip(names, names[1:] + names[:1]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    self._set_status(self._node_id("C2"), "PROGRESSIVE_REVIEW")
    self._set_status(self._node_id("R"), "PROGRESSIVE_REVIEW")

    wave = self._run_cli(["next", "--limit=2"])
    roles = sorted(
        (
            sub["Role"].split(" (")[0],
            re.search(r"(?:Translate|for) `(\w+)`", sub["Prompt"]).group(1),
        )
        for sub in wave["dispatch_payload"]["Subagents"]
    )

    self.assertEqual(
        roles, [("Topological Builder", "C0"), ("Topological Builder", "C1")]
    )

  def test_two_started_cycles_leave_no_room_to_a_singleton(self):
    # Two started cycles, each with two PENDING members, a ready reviewer and
    # a lone Y at --limit=3: the started cycles come first and take the room
    # they need, whole or in part; Y gets none of it.
    self._init_default_db()
    self._import_symbols({
        "R": None,
        "Y": None,
        **{n: None for n in ("A0", "A1", "A2", "B0", "B1", "B2")},
    })
    for cycle in (("A0", "A1", "A2"), ("B0", "B1", "B2")):
      for dependency, dependent in zip(cycle, cycle[1:] + cycle[:1]):
        self._main([
            "add-edge",
            f"--dependency-symbol={dependency}",
            f"--dependent-symbol={dependent}",
        ])
    self._to_stage_3()
    for name in ("A0", "B0", "R"):
      self._set_status(self._node_id(name), "PROGRESSIVE_REVIEW")

    wave = self._run_cli(["next", "--limit=3"])
    symbols = [
        re.search(r"(?:Translate|for) `(\w+)`", sub["Prompt"]).group(1)
        for sub in wave["dispatch_payload"]["Subagents"]
    ]

    self.assertLen(symbols, 3)
    self.assertNotIn("Y", symbols)
    self.assertNotIn("R", symbols)
    self.assertLessEqual(set(symbols), {"A1", "A2", "B1", "B2"})

  def test_a_started_cycle_competes_beside_a_reviewer_and_another_builder(
      self,
  ):
    # A started 5-member cycle (one written, four PENDING) at --limit=3, with
    # a reviewer ready and Y unblocked: the cycle's members take the whole
    # wave, ahead of both.
    self._init_default_db()
    names = [f"C{i}" for i in range(5)]
    self._import_symbols({"R": None, "Y": None, **{n: None for n in names}})
    for dependency, dependent in zip(names, names[1:] + names[:1]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    self._set_status(self._node_id("C0"), "PROGRESSIVE_REVIEW")
    self._set_status(self._node_id("R"), "PROGRESSIVE_REVIEW")

    wave = self._run_cli(["next", "--limit=3"])
    roles = [
        (
            sub["Role"],
            re.search(r"(?:Translate|for) `(\w+)`", sub["Prompt"]).group(1),
        )
        for sub in wave["dispatch_payload"]["Subagents"]
    ]

    self.assertLen(roles, 3)
    for role, symbol in roles:
      self.assertIn("Builder", role)
      self.assertIn(symbol, names)

  def test_cycles_being_written_are_named_in_other_prompts(self):
    # The cycle C0..C2 is being written (C0 written, C1 and C2 running). The
    # singleton S shares the cycle's target file: its builder gets the note
    # and the gate for code outside it, never the cycle-member gate.
    self._init_default_db()
    names = [f"C{i}" for i in range(3)]
    self._import_symbols({"S": None, "Z": None, **{n: None for n in names}})
    for dependency, dependent in zip(names, names[1:] + names[:1]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET target_file = 'shared.rs' WHERE source_symbol LIKE"
        " 'C%' OR source_symbol = 'S'"
    )
    conn.execute(
        "UPDATE nodes SET status = 'IN_PROGRESS' WHERE source_symbol IN"
        " ('C1', 'C2')"
    )
    conn.commit()
    conn.close()
    self._set_status(self._node_id("C0"), "PROGRESSIVE_REVIEW")
    self._set_status(self._node_id("Z"), "PROGRESSIVE_REVIEW")

    wave = self._run_cli(["next", "--limit=2"])
    prompts = {
        re.search(r"(?:Translate|for) `(\w+)`", sub["Prompt"]).group(1): sub[
            "Prompt"
        ]
        for sub in wave["dispatch_payload"]["Subagents"]
    }

    for name in ("S", "Z"):
      self.assertIn("Cycles being written", prompts[name])
      self.assertIn("`shared.rs`", prompts[name])
      self.assertIn(
          "any other failure in this symbol's own code is", prompts[name]
      )
    self.assertNotIn("members of this cycle", prompts["S"])
    self.assertIn("never in this symbol's own code", prompts["S"])
    self.assertIn("for failures only in their code", prompts["Z"])

  def test_the_wave_that_starts_a_cycle_names_it_in_other_prompts(self):
    # A 3-member cycle and a singleton S in one target file go out in the
    # same wave: S's prompt names the cycle the wave starts.
    self._init_default_db()
    names = [f"C{i}" for i in range(3)]
    self._import_symbols({"S": None, **{n: None for n in names}})
    for dependency, dependent in zip(names, names[1:] + names[:1]):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET target_file = 'shared.rs'")
    conn.commit()
    conn.close()

    wave = self._run_cli(["next", "--limit=4"])
    prompts = {
        re.search(r"Translate `(\w+)`", sub["Prompt"]).group(1): sub["Prompt"]
        for sub in wave["dispatch_payload"]["Subagents"]
    }

    self.assertEqual(set(prompts), {"S", *names})
    self.assertIn("Cycles being written", prompts["S"])
    self.assertIn("`shared.rs`", prompts["S"])
    self.assertNotIn("Cycles being written", prompts["C0"])

  def test_a_cycle_members_gate_allows_its_own_calls_to_unwritten_peers(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "S": None})
    for dependency, dependent in (("A", "B"), ("B", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()

    prompts = {
        re.search(r"Translate `(\w+)`", sub["Prompt"]).group(1): sub["Prompt"]
        for sub in self._run_cli(["next", "--limit=3"])["dispatch_payload"][
            "Subagents"
        ]
    }

    gate = prompts["A"][prompts["A"].index("3. **Verification Gate**") :]
    gate = gate[: gate.index("4. **")]
    self.assertIn("this symbol's own calls to them", gate)
    self.assertIn(
        "Everything else in this symbol's own code must compile", gate
    )
    self.assertNotIn("never in this symbol's own code", gate)
    # S, outside the cycle, keeps the singleton gate: failures in the code of
    # the cycle this wave starts are allowed, never its own.
    plain = prompts["S"][prompts["S"].index("3. **Verification Gate**") :]
    plain = plain[: plain.index("4. **")]
    self.assertNotIn("members of this cycle", plain)
    self.assertIn("never in this symbol's own code", plain)

  def test_open_cycles_need_a_member_past_pending_and_are_capped(self):
    self._init_default_db()
    cycles = [[f"{c}{i}" for i in range(2)] for c in "ABC"]
    members = sum(cycles, [])
    self._import_symbols(dict.fromkeys(["S", *members]))
    for cyc in cycles:
      for dependency, dependent in ((cyc[0], cyc[1]), (cyc[1], cyc[0])):
        self._main([
            "add-edge",
            f"--dependency-symbol={dependency}",
            f"--dependent-symbol={dependent}",
        ])
    self._to_stage_3()
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET target_file = source_symbol || '.rs'")
    # A and B running (no member written); C untouched.
    conn.execute(
        "UPDATE nodes SET status = 'IN_PROGRESS' WHERE source_symbol LIKE 'A%'"
        " OR source_symbol LIKE 'B%'"
    )
    conn.commit()
    conn.close()

    with mock.patch.object(fractal_rewrite_cli, "MAX_LISTED_OPEN_CYCLES", 1):
      prompt = self._run_cli(["next", "--limit=1"])["dispatch_payload"][
          "Subagents"
      ][0]["Prompt"]

    note = prompt[prompt.index("Cycles being written") :]
    note = note[: note.index("\n")]
    # A and B count though none of their members is written; C, all PENDING,
    # does not. The cap shows one cycle's files and counts the other.
    self.assertIn("2 other cycle(s)", note)
    self.assertIn("and the files of 1 more cycles", note)
    self.assertNotIn("`C0.rs`", note)

  def test_a_cycle_member_is_told_of_other_cycles_not_its_own(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "X": None, "Y": None})
    for dependency, dependent in (
        ("A", "B"),
        ("B", "A"),
        ("X", "Y"),
        ("Y", "X"),
    ):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    conn = fractal_rewrite_cli.get_db()
    conn.execute("UPDATE nodes SET target_file = source_symbol || '.rs'")
    conn.commit()
    conn.close()
    self._set_status(self._node_id("X"), "PROGRESSIVE_REVIEW")

    wave = self._run_cli(["next", "--limit=1"])
    prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]

    # Y, the PENDING member of the started cycle {X, Y}, goes first.
    self.assertIn("Translate `Y`", prompt)
    self.assertNotIn("Cycles being written", prompt)
    with mock.patch.object(fractal_rewrite_cli, "MAX_LISTED_OPEN_FILES", 1):
      self._set_status(self._node_id("A"), "PROGRESSIVE_REVIEW")
      self._set_status(self._node_id("Y"), "PENDING")
      conn = fractal_rewrite_cli.get_db()
      conn.execute(
          "UPDATE nodes SET status = 'IN_PROGRESS' WHERE source_symbol = 'B'"
      )
      conn.commit()
      conn.close()
      prompt = self._run_cli(["next", "--limit=1"])["dispatch_payload"][
          "Subagents"
      ][0]["Prompt"]
    self.assertIn("Translate `Y`", prompt)
    note = prompt[prompt.index("Cycles being written") :]
    note = note[: note.index("\n")]
    # The other open cycle {A, B}, capped to one file; not its own {X, Y}.
    self.assertIn("`A.rs` and 1 more", note)
    self.assertNotIn("`X.rs`", note)
    gate = prompt[prompt.index("3. **Verification Gate**") :]
    gate = gate[: gate.index("4. **")]
    self.assertIn(
        "and failures in code of the other cycles being written", gate
    )

  def test_a_line_breaking_target_file_is_not_printed_in_the_note(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "S": None})
    for dependency, dependent in (("A", "B"), ("B", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET target_file = 'bad\nline.rs' WHERE source_symbol"
        " = 'A'"
    )
    conn.execute(
        "UPDATE nodes SET status = 'IN_PROGRESS' WHERE source_symbol = 'B'"
    )
    conn.commit()
    conn.close()
    self._set_status(self._node_id("A"), "PROGRESSIVE_REVIEW")

    prompt = self._run_cli(["next", "--limit=1"])["dispatch_payload"][
        "Subagents"
    ][0]["Prompt"]

    self.assertIn("Cycles being written", prompt)
    self.assertNotIn("bad\nline.rs", prompt)
    self.assertIn("and 1 more", prompt)

  def test_prompt_commands_survive_a_backtick_in_the_db_path(self):
    db = os.path.join(self.temp_dir.name, "a`b", "state.db")
    os.makedirs(os.path.dirname(db))
    with mock.patch.dict(os.environ, {"FRACTAL_DB_PATH": db}):
      node_id = self._register_single_node()
      self._to_stage_3()
      prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
          "Prompt"
      ]
    spans = re.findall(r"(`+) ?(.+?) ?\1(?!`)", prompt)
    commands = [body for _, body in spans if "fractal_rewrite_cli.py" in body]
    passing = next(c for c in commands if " pass-node " in c)
    # Run as printed, the db path included, in a fresh environment.
    words = shlex.split(passing)
    self.assertEqual(words[2], f"--db-path={db}")
    with mock.patch.dict(os.environ, {"FRACTAL_DB_PATH": "/nonexistent/x.db"}):
      exit_code, out = self._main(words[2:])

    self.assertEqual(exit_code, 0)
    self.assertEqual(out["node_id"], node_id)
    for command in commands:
      self.assertIn(f"--db-path={db}", shlex.split(command))

  def test_stage_4_prompts_span_names_and_commands(self):
    self._init_default_db()
    self._to_stage_4()
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "INSERT INTO test_oracles (oracle_name, oracle_type, test_command,"
        " target_tier) VALUES ('o`1', 'fuzz', 'run `x`', 0)"
    )
    conn.commit()
    conn.close()
    runner = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]
    self._run_cli(["triage-tests", "--test-target=t`1", "--error-signature=e"])
    debugger = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("``o`1``: `` run `x` ``", runner)
    self.assertIn("``t`1``", debugger)

  def test_blocked_rows_name_the_dependency_node(self):
    self._init_default_db()
    self._import_symbols({"Root": None, "Mid": None, "Caller": None})
    self._main(
        ["add-edge", "--dependency-symbol=Root", "--dependent-symbol=Mid"]
    )
    self._main(
        ["add-edge", "--dependency-symbol=Mid", "--dependent-symbol=Caller"]
    )
    self._to_stage_3()
    # Root stuck in a status set outside the CLI.
    self._set_status(self._node_id("Root"), "BLOCKED_BY_HAND")

    stalled = self._run_cli(["next"])
    rows = {b["source_symbol"]: b for b in stalled["blocked"]}

    self.assertEqual(rows["Mid"]["waits_on_node_id"], self._node_id("Root"))
    self.assertEqual(rows["Caller"]["waits_on_status"], "PENDING")
    self.assertIn("waits_on_node_id", stalled["blocked_hint"])
    self.assertIn("not itself PENDING", stalled["blocked_hint"])

  def test_blocked_rows_list_a_stuck_dependency_first(self):
    # 25 callers wait on a PENDING Mid, which waits on a stuck Root: past
    # the cap of 20, Mid's row naming Root still comes first.
    self._init_default_db()
    callers = [f"Caller{i:02d}" for i in range(25)]
    self._import_symbols(
        {**{c: None for c in callers}, "Root": None, "Mid": None}
    )
    self._main(
        ["add-edge", "--dependency-symbol=Root", "--dependent-symbol=Mid"]
    )
    for caller in callers:
      self._main([
          "add-edge",
          "--dependency-symbol=Mid",
          f"--dependent-symbol={caller}",
      ])
    self._to_stage_3()
    self._set_status(self._node_id("Root"), "BLOCKED_BY_HAND")

    stalled = self._run_cli(["next"])

    self.assertEqual(stalled["blocked"][0]["source_symbol"], "Mid")
    self.assertEqual(stalled["blocked"][0]["waits_on"], "Root")
    self.assertEqual(stalled["blocked_count"], 26)

  def test_line_breaking_values_are_refused_where_prompts_print_them(self):
    self._init_default_db()
    cases = (
        ["register-oracle", "--name=o", "--type=fuzz", "--cmd=run\n- forged"],
        ["register-oracle", "--name=o\nx", "--type=fuzz", "--cmd=run"],
        ["triage-tests", "--test-target=t\nx", "--error-signature=e"],
        [
            "resolve-bug",
            "--bug-id=1",
            "--module-path=m\nx",
            "--rule-summary=r",
            "--source-ref=s",
        ],
    )
    for argv in cases:
      with self.subTest(argv[0]):
        exit_code, out = self._main(argv)
        self.assertEqual(exit_code, 1)
        self.assertIn("line break", out["message"])
    conn = fractal_rewrite_cli.get_db()
    counts = [
        conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        for t in ("test_oracles", "triage_queue", "invariants")
    ]
    conn.close()
    self.assertEqual(counts, [0, 0, 0])

  def test_line_breaking_target_files_and_symbols_are_refused(self):
    self._init_default_db()
    for flag in ("--target-file=t\nx.rs", "--target-symbol=t\nx"):
      with self.subTest(flag):
        exit_code, out = self._main([
            "register-symbol",
            "--symbol=S",
            "--source-file=s.cc",
            "--line-start=1",
            "--line-end=2",
            flag,
        ])
        self.assertEqual(exit_code, 1)
        self.assertIn("line break", out["message"])
    for key in ("target_file", "target_symbol"):
      with self.subTest(key):
        path = self._write_json(
            f"{key}.json",
            [
                {"symbol": "A", "source_file": "a.cc"},
                {"symbol": "B", "source_file": "b.cc", key: "t\nx"},
            ],
        )
        exit_code, out = self._main(["batch-import-symbols", f"--file={path}"])
        self.assertEqual(exit_code, 1)
        self.assertIn("line break", out["message"])
    conn = fractal_rewrite_cli.get_db()
    count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    conn.close()
    self.assertEqual(count, 0)

  def test_recorded_invariants_are_printed_in_spans(self):
    self._init_default_db()
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "INSERT INTO invariants (module_path, rule_summary, source_reference)"
        " VALUES ('a`b.rs', 'keep order', 'x`.cc:1')"
    )
    conn.commit()
    conn.close()
    self._import_symbols({"S": None})
    self._to_stage_3()

    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("[``a`b.rs``] (``x`.cc:1``): keep order", prompt)

  def test_review_prompts_span_the_symbol_and_files(self):
    self._init_default_db()
    self._import_symbols({"S": None})
    self._to_stage_3()
    conn = fractal_rewrite_cli.get_db()
    conn.execute(
        "UPDATE nodes SET status = 'PROGRESSIVE_REVIEW', source_symbol = 'S`x',"
        " source_file = 's`1.cc', target_file = 't`1.rs'"
    )
    conn.commit()
    conn.close()

    prompt = self._run_cli(["next"])["dispatch_payload"]["Subagents"][0][
        "Prompt"
    ]

    self.assertIn("Review for ``S`x`` (Pass 1 of 2)", prompt)
    self.assertIn("legacy source ``s`1.cc:", prompt)
    self.assertIn("rewritten target ``t`1.rs``.", prompt)

  def test_cycle_peers_reads_one_snapshot(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None})
    for dependency, dependent in (("A", "B"), ("B", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._run_cli(["compute-topology"])
    a_id = self._node_id("A")
    sqlite = fractal_rewrite_cli.sqlite3
    real_connect = sqlite.connect
    db_path = self.db_path
    renumbered = []

    class Renumbering(sqlite.Cursor):
      """Renumbers the groups right after the node's group is read."""

      def execute(self, sql, *args):
        result = super().execute(sql, *args)
        if not renumbered and sql.startswith(
            "SELECT scc_id FROM nodes WHERE node_id"
        ):
          other = real_connect(db_path)
          other.execute("UPDATE nodes SET scc_id = scc_id + 100")
          other.commit()
          other.close()
          renumbered.append(True)
        return result

    class Connection(sqlite.Connection):
      """Hands out renumbering cursors, whatever factory is asked for."""

      def cursor(self, *unused_args):
        return super().cursor(Renumbering)

    def connect(*args, **kwargs):
      return real_connect(*args, factory=Connection, **kwargs)

    with mock.patch.object(sqlite, "connect", connect):
      _, out = self._main(["cycle-peers", f"--node-id={a_id}"])

    # Read in one snapshot, the peer is still in the node's old group.
    self.assertTrue(renumbered)
    self.assertEqual(out["peer_count"], 1)

  def test_a_cycle_that_fits_a_wave_waits_rather_than_split(self):
    # A reviewer holds one of the three slots; the 3-member cycle fits a full
    # wave, so it waits for one rather than going out in parts.
    self._init_default_db()
    self._import_symbols({"R": None, "A": None, "B": None, "C": None})
    for dependency, dependent in (("A", "B"), ("B", "C"), ("C", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    self._set_status(self._node_id("R"), "PROGRESSIVE_REVIEW")

    wave = self._run_cli(["next", "--limit=3"])
    roles = [sub["Role"] for sub in wave["dispatch_payload"]["Subagents"]]

    self.assertLen(roles, 1)
    self.assertIn("Reviewer", roles[0])

  def test_a_split_cycle_holds_its_written_members_from_review(self):
    self._init_default_db()
    self._import_symbols({"A": None, "B": None, "C": None})
    for dependency, dependent in (("A", "B"), ("B", "C"), ("C", "A")):
      self._main([
          "add-edge",
          f"--dependency-symbol={dependency}",
          f"--dependent-symbol={dependent}",
      ])
    self._to_stage_3()
    first = self._run_cli(["next", "--limit=2"])
    for sub in first["dispatch_payload"]["Subagents"]:
      node_id = re.search(r"pass-node --node-id=(\d+)", sub["Prompt"]).group(1)
      self._run_cli(["pass-node", f"--node-id={node_id}"])

    second = self._run_cli(["next", "--limit=2"])

    # The third member is still PENDING, so its two written peers wait; only
    # its builder goes out.
    self.assertEqual(second["dispatched_count"], 1)
    self.assertIn("Builder", second["dispatch_payload"]["Subagents"][0]["Role"])

  def test_peers_past_the_cap_are_counted_and_point_to_cycle_peers(self):
    self._init_default_db()
    names = [f"P{i}" for i in range(4)]
    self._import_symbols({"X": None, **{name: None for name in names}})
    for name in names:
      self._main(
          ["add-edge", f"--dependency-symbol={name}", "--dependent-symbol=X"]
      )
      self._main(
          ["add-edge", "--dependency-symbol=X", f"--dependent-symbol={name}"]
      )
    self._to_stage_3()

    with mock.patch.object(fractal_rewrite_cli, "MAX_LISTED_PEERS", 2):
      prompts = [
          sub["Prompt"]
          for sub in self._run_cli(["next"])["dispatch_payload"]["Subagents"]
      ]

    x_prompt = next(p for p in prompts if "Translate `X`" in p)
    self.assertIn("and 2 more, which `cycle-peers` lists", x_prompt)
    self.assertEqual(x_prompt.count("(its builder starts in this wave)"), 2)

  def test_a_handed_back_node_returns_to_review_when_reset(self):
    node_id = self._register_single_node()
    self._to_stage_3()
    self._run_cli(["pass-node", f"--node-id={node_id}"])
    for _ in range(fractal_rewrite_cli.MAX_HAND_BACKS):
      self._run_cli(["next"])
      self._main(["hand-back", f"--node-id={node_id}", "--reason=no build"])

    failed = self._run_cli(["next"])
    _, reset = self._main(["reset-node", f"--node-id={node_id}"])

    self.assertEqual(
        failed["failed_blockers"][0]["hand_backs"],
        fractal_rewrite_cli.MAX_HAND_BACKS,
    )
    self.assertIn("returns to review", failed["recovery_hint"])
    self.assertEqual(reset["new_status"], "PROGRESSIVE_REVIEW")

  def test_a_migrated_database_runs_hand_back(self):
    self._init_default_db()
    conn = fractal_rewrite_cli.get_db()
    conn.executescript("""
        DROP TABLE nodes;
        CREATE TABLE nodes (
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
            last_error TEXT
        );
        INSERT INTO nodes (stage, source_symbol, source_file,
            source_line_start, source_line_end, target_file, status,
            verification_cmd)
        VALUES (3, 'S', 's.cc', 1, 2, 'TBD', 'IN_REVIEW', 'true');
    """)
    conn.close()

    exit_code, out = self._main(["hand-back", "--node-id=1", "--reason=x"])

    self.assertEqual(exit_code, 0)
    self.assertEqual(out["hand_backs"], 1)

  def test_reregistering_with_a_start_tier_moves_the_stored_tier(self):
    self._init_default_db()
    register = [
        "register-symbol",
        "--symbol=S",
        "--source-file=s.cc",
        "--line-start=1",
        "--line-end=2",
    ]
    self._run_cli(register)
    self._run_cli(register + ["--tier=4"])

    conn = fractal_rewrite_cli.get_db()
    tier = conn.execute("SELECT tier FROM nodes").fetchone()[0]
    conn.close()

    self.assertEqual((tier, self._declared_tier("S")), (4, None))

  def test_batch_import_refuses_a_non_integer_declared_tier(self):
    self._init_default_db()
    path = self._write_json(
        "bad.json",
        [{"symbol": "S", "source_file": "s.cc", "declared_tier": "1"}],
    )

    exit_code, out = self._main(["batch-import-symbols", f"--file={path}"])

    self.assertEqual(exit_code, 1)
    self.assertIn("`declared_tier`", out["message"])

  def test_batch_import_edges_refusal_reads_one_snapshot(self):
    self._init_default_db()
    self._import_symbols({"A": 1, "B": None, "C": 0})
    self._main(["add-edge", "--dependency-symbol=C", "--dependent-symbol=B"])
    self._main(["add-edge", "--dependency-symbol=B", "--dependent-symbol=A"])
    real_dependents = fractal_rewrite_cli._dependents  # pylint: disable=protected-access

    def retire_b_after_reading(*args):
      result = real_dependents(*args)
      other = fractal_rewrite_cli.sqlite3.connect(self.db_path)
      other.execute("DELETE FROM nodes WHERE source_symbol = 'B'")
      other.commit()
      other.close()
      return result

    with mock.patch.object(
        fractal_rewrite_cli, "_dependents", retire_b_after_reading
    ):
      exit_code, out = self._import_edges(
          [{"dependency_symbol": "A", "dependent_symbol": "C"}]
      )

    self.assertEqual(exit_code, 1)
    self.assertIn("'C' -> 'B' -> 'A'", out["message"])

  def test_every_integer_flag_checks_the_sqlite_range(self):
    parsers = []
    real_parse = fractal_rewrite_cli.argparse.ArgumentParser.parse_args

    def keep(parser, *args, **kwargs):
      parsers.append(parser)
      return real_parse(parser, *args, **kwargs)

    self._init_default_db()
    with mock.patch.object(
        fractal_rewrite_cli.argparse.ArgumentParser, "parse_args", keep
    ):
      with contextlib.redirect_stdout(io.StringIO()):
        fractal_rewrite_cli.main(["status"])

    # Every action of every subcommand, those in argument groups included.
    actions = []
    for sub in parsers[0]._subparsers._group_actions[0].choices.values():  # pylint: disable=protected-access
      actions.extend(sub._actions)  # pylint: disable=protected-access
    kinds = [a.type for a in actions if a.type is not None]
    self.assertNotIn(int, kinds)
    self.assertIn(fractal_rewrite_cli.sqlite_int, kinds)
    tier = [
        a
        for a in (
            parsers[0]
            ._subparsers._group_actions[0]  # pylint: disable=protected-access
            .choices["declare-tier"]
            ._actions
        )  # pylint: disable=protected-access
        if "--tier" in a.option_strings
    ]
    self.assertEqual(tier[0].type, fractal_rewrite_cli.sqlite_int)

  def test_next_refuses_a_limit_below_one(self):
    self._init_default_db()
    for value in ("0", "-1"):
      with self.subTest(value):
        err = io.StringIO()
        with (
            contextlib.redirect_stderr(err),
            self.assertRaises(SystemExit) as e,
        ):
          fractal_rewrite_cli.main(["next", f"--limit={value}"])
        self.assertEqual(e.exception.code, 2)
        self.assertIn("at least 1", err.getvalue())

  def test_dispatch_next_normalizes_domain_prompt_trailing_newline(self):
    self._run_cli([
        "init",
        "--prompt=Test",
        "--source-target=eval.cc",
        "--target-lang=rust",
        "--verification-cmd=cargo test",
        "--domain-prompt=Custom domain constraint without newline",
    ])
    self._run_cli([
        "register-symbol",
        "--symbol=expr::TokenType",
        "--source-file=eval.h",
        "--line-start=1",
        "--line-end=5",
        "--status=mapped",
    ])
    self._run_cli(["advance-stage"])
    self._run_cli([
        "register-oracle",
        "--name=diff_oracle",
        "--type=black_box_cli",
        "--cmd=python3 diff_oracle.py",
        "--tier=0",
    ])
    self._run_cli(["advance-stage"])
    wave = self._run_cli(["next", "--limit=1"])
    prompt = wave["dispatch_payload"]["Subagents"][0]["Prompt"]
    self.assertIn(
        "Custom domain constraint without newline\n3. **Verification Gate**:",
        prompt,
    )

  def test_cli_prefix_uses_env_override_or_console_script_name(self):
    db_path = os.path.join(self.temp_dir.name, "state.db")
    with mock.patch.dict(
        os.environ, {"FRACTAL_REWRITE_CLI_CMD": "fractal_rewrite_cli"}
    ):
      prefix = fractal_rewrite_cli._cli_prefix(db_path)
    self.assertTrue(
        prefix.startswith("fractal_rewrite_cli --db-path="),
        prefix,
    )
    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("FRACTAL_REWRITE_CLI_CMD", None)
      with mock.patch.object(
          sys, "argv", ["/usr/local/bin/fractal_rewrite_cli", "next"]
      ):
        self.assertTrue(
            fractal_rewrite_cli._cli_prefix(db_path).startswith(
                "fractal_rewrite_cli --db-path="
            )
        )
      with mock.patch.object(
          sys, "argv", ["C:/bin/fractal_rewrite_cli.exe", "next"]
      ):
        self.assertTrue(
            fractal_rewrite_cli._cli_prefix(db_path).startswith(
                "fractal_rewrite_cli --db-path="
            )
        )
    with mock.patch.dict(
        os.environ, {"FRACTAL_REWRITE_CLI_CMD": "bad\ncmd"}
    ):
      with self.assertRaises(ValueError):
        fractal_rewrite_cli._cli_prefix(db_path)


if __name__ == "__main__":
  unittest.main()
