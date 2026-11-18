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

import contextlib
import io
import json
import os
import tempfile
from unittest import mock

import unittest

from fractal_rewrite_tools import fractal_rewrite_cli


class FractalRewriteCliTest(unittest.TestCase):
  def assertLen(self, container, expected_len):
    self.assertEqual(len(container), expected_len)

  def assertEmpty(self, container):
    self.assertEqual(len(container), 0)

  def assertNotEmpty(self, container):
    self.assertGreater(len(container), 0)
  """Comprehensive test suite for all 19 subcommands of fractal_rewrite_cli."""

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
        "--cmd=pytest foo:oracle_test",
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
        "--cmd=pytest foo:parse_test",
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
                "test_command": "pytest foo:parse_test",
            }],
        },
    )

  def test_advance_stage_exit_gate_failures_and_terminal_completion(self):
    self._init_default_db()
    err1 = self._run_cli(["advance-stage"])
    self.assertIn("error", err1)

    self._run_cli([
        "register-symbol",
        "--symbol=sym::Unmapped",
        "--source-file=u.cc",
        "--line-start=1",
        "--line-end=5",
        "--status=unmapped",
    ])
    err2 = self._run_cli(["advance-stage"])
    self.assertIn("error", err2)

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
    self.assertIn("error", err_s2)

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
    self.assertIn("error", err_s3)

    self._run_cli(["record-review", f"--node-id={nid}", "--status=CLEAN"])
    adv3 = self._run_cli(["advance-stage"])
    self.assertEqual(adv3["active_stage"], 4)

    # Stage 4 with empty triage_queue cannot advance until triaged
    err_s4_empty = self._run_cli(["advance-stage"])
    self.assertIn("error", err_s4_empty)

    self._run_cli([
        "triage-tests",
        "--test-target=//foo:gate_test",
        "--error-signature=Gate failure",
    ])
    err_s4 = self._run_cli(["advance-stage"])
    self.assertIn("error", err_s4)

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

    next_all = self._run_cli(["next", "--limit=5"])
    subagents_all = next_all["dispatch_payload"]["Subagents"]
    self.assertLen(subagents_all, 2)
    self.assertEqual(
        subagents_all[0]["Role"], "Progressive Rewrite Reviewer (Pass 1/2)"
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
    self.assertIn("error", missing_rev)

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
        "--cmd=pytest old:cmd",
        "--tier=0",
    ])
    self._run_cli([
        "register-oracle",
        "--name=diff_oracle",
        "--type=ffi_micro_oracle",
        "--cmd=pytest new:cmd",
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
    self.assertEqual(row["test_command"], "pytest new:cmd")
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
        "--verification-cmd=pytest new/target:all",
        "--domain-prompt=Use zero-allocation slice views",
    ])
    self.assertEqual(conf["status"], "configured")

    conn = fractal_rewrite_cli.get_db()
    cur = conn.cursor()
    self.assertEqual(
        fractal_rewrite_cli.get_metadata(cur, "verification_cmd"),
        "pytest new/target:all",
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
        "--cmd=pytest foo:oracle",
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


if __name__ == "__main__":
  unittest.main()
