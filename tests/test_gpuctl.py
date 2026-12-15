"""Kiểm thử gpuctl không cần GPU: bộ đọc, bộ lập kế hoạch, và trọn luồng up/status/down trên máy giả.

Chạy: python -m unittest discover -s tests -v
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gpuctl import cli  # noqa: E402
from gpuctl.discover import discover, parse_lgip, parse_list, parse_query  # noqa: E402
from gpuctl.executor import CI_CREATED, GI_CREATED, docker_run_args, preview_commands  # noqa: E402
from gpuctl.planner import make_plan  # noqa: E402
from gpuctl.simulator import SimShell  # noqa: E402
from gpuctl.spec import SpecError, load_spec, parse_spec  # noqa: E402
from gpuctl.units import parse_fraction, parse_memory  # noqa: E402

# Mẫu đầu ra theo tài liệu MIG của NVIDIA (A100 40GB)
LGIP_SAMPLE = """\
+-----------------------------------------------------------------------------+
| GPU instance profiles:                                                      |
| GPU   Name             ID    Instances   Memory     P2P    SM    DEC   ENC  |
|                              Free/Total   GiB              CE    JPEG  OFA  |
|=============================================================================|
|   0  MIG 1g.5gb        19     7/7        4.75       No     14     0     0   |
|                                                             1     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 1g.5gb+me     20     1/1        4.75       No     14     1     0   |
|                                                             1     1     1   |
+-----------------------------------------------------------------------------+
|   0  MIG 2g.10gb       14     3/3        9.75       No     28     1     0   |
|                                                             2     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 3g.20gb        9     2/2        19.62      No     42     2     0   |
|                                                             3     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 4g.20gb        5     1/1        19.62      No     56     2     0   |
|                                                             4     0     0   |
+-----------------------------------------------------------------------------+
|   0  MIG 7g.40gb        0     1/1        39.50      No     98     5     0   |
|                                                             7     1     1   |
+-----------------------------------------------------------------------------+
"""
LIST_SAMPLE = """\
GPU 0: NVIDIA H100 80GB HBM3 (UUID: GPU-c08d91cb-e324-655c-71ba-7570956445bc)
  MIG 1c.3g.40gb  Device  0: (UUID: MIG-c788539f-c1ea-5a36-8b4d-9b07d024b1bb)
  MIG 1c.3g.40gb  Device  1: (UUID: MIG-405bbda1-6b05-535f-9702-f95e8cd170ce)
GPU 1: A100-SXM4-40GB (UUID: GPU-5d5ba0d6-d33d-2b2c-524d-9e3d8d2b8a77)
    MIG 1g.5gb      Device  0: (UUID: MIG-c6d4f1ef-42e4-5de3-91c7-45d71c87eb3f)
GPU 2: NVIDIA L4 (UUID: GPU-3a23c669-1f69-c64e-cf85-44e9b07e7a2a)
"""
CGI_SAMPLE = ("Successfully created GPU instance ID  2 on GPU  0 using profile MIG 3g.20gb (ID  9)\n"
              "Successfully created compute instance ID  0 on GPU  0 GPU instance ID  2 using profile "
              "MIG 3g.20gb (ID  2)\n")
QUERY_SAMPLE = ("0, GPU-aaa, NVIDIA A100-SXM4-80GB, 81920, Enabled, Enabled\n"
                "1, GPU-bbb, NVIDIA GeForce RTX 4090, 24564, [N/A], [N/A]\n")


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()):
        code = fn(*args, **kwargs)
    return code, out.getvalue()


def sim_inventory(preset, tmp, enable_mig=()):
    shell = SimShell(preset, tmp, echo=lambda *_: None)
    for index in enable_mig:
        shell.run(["nvidia-smi", "-i", str(index), "-mig", "1"], mutate=True)
    return discover(shell)


def spec_of(services, **opts):
    return parse_spec({"name": "t", "x-gpuctl": opts, "services": services}, base_dir=".")


class UnitsTest(unittest.TestCase):
    def test_memory(self):
        self.assertEqual(parse_memory("8GiB"), 8 * 2**30)
        self.assertEqual(parse_memory("512m"), 512 * 2**20)
        self.assertEqual(parse_memory(1024), 1024)
        for bad in ("abc", 0, "-1g", "5 parsecs"):
            with self.assertRaises(ValueError):
                parse_memory(bad)

    def test_fraction(self):
        self.assertAlmostEqual(parse_fraction("30%"), 0.3)
        self.assertAlmostEqual(parse_fraction(30), 0.3)
        self.assertAlmostEqual(parse_fraction(0.3), 0.3)
        self.assertEqual(parse_fraction("1"), 1.0)
        for bad in (0, "150%", "x"):
            with self.assertRaises(ValueError):
                parse_fraction(bad)


class ParserTest(unittest.TestCase):
    def test_lgip(self):
        profiles = parse_lgip(LGIP_SAMPLE)[0]
        self.assertEqual([p.name for p in profiles],
                         ["1g.5gb", "1g.5gb+me", "2g.10gb", "3g.20gb", "4g.20gb", "7g.40gb"])
        p = profiles[3]
        self.assertEqual((p.id, p.slices, p.sm_count, p.free, p.total), (9, 3, 42, 2, 2))
        self.assertAlmostEqual(p.memory / 2**30, 19.62)

    def test_list(self):
        devices = parse_list(LIST_SAMPLE)
        self.assertEqual([d.name for d in devices[0]], ["1c.3g.40gb", "1c.3g.40gb"])
        self.assertEqual(devices[1][0].uuid, "MIG-c6d4f1ef-42e4-5de3-91c7-45d71c87eb3f")
        self.assertEqual(devices[2], [])

    def test_query_and_create_output(self):
        a100, rtx = parse_query(QUERY_SAMPLE)
        self.assertTrue(a100.mig_capable and a100.mig_enabled)
        self.assertFalse(rtx.mig_capable)
        self.assertEqual(rtx.memory, 24564 * 2**20)
        self.assertEqual((GI_CREATED.search(CGI_SAMPLE).group(1), CI_CREATED.search(CGI_SAMPLE).group(1)),
                         ("2", "0"))


class SpecTest(unittest.TestCase):
    def test_errors(self):
        with self.assertRaises(SpecError):
            spec_of({"a": {"image": "x", "gpu": {"isolation": "medium"}}})
        with self.assertRaises(SpecError):
            spec_of({"a": {"image": "x", "gpu": {"sm": "200%"}}})
        with self.assertRaises(SpecError):
            spec_of({"a": {"gpu": {}}})

    def test_examples_load(self):
        for path in (ROOT / "examples").glob("*.yml"):
            spec = load_spec(path)
            self.assertTrue(spec.services, path.name)


class PlannerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def test_mixed_machine(self):
        inv = sim_inventory("a100-80gb,rtx4090", self.tmp.name, enable_mig=[0])
        plan = make_plan(load_spec(ROOT / "examples/mixed-a100-4090.yml"), inv)
        self.assertEqual(plan.errors, [])
        a = plan.assignments
        self.assertEqual((a["train"].mode, plan.slot(a["train"].slot).profile_name), ("mig", "3g.40gb"))
        self.assertEqual((a["infer-big"].mode, a["infer-big"].slot, a["infer-big"].sm_percent), ("mps", "gpu1", 60))
        self.assertEqual(a["infer-small"].mem_limit_mib, 8192)
        self.assertEqual(a["notebook"].mode, "timeslice")
        self.assertNotIn("monitor", a)

    def test_mig_disabled_is_deferred(self):
        inv = sim_inventory("a100-80gb", self.tmp.name)
        plan = make_plan(spec_of({"a": {"image": "x", "gpu": {"isolation": "hard"}}}), inv)
        self.assertTrue(plan.deferred)
        self.assertEqual(plan.enable_mig, [0])

    def test_pool_counts_total_demand(self):
        """Bốn worker 25% trên A100 bật MIG phải vào một instance đủ 100%, không chen nhau trong 2g."""
        inv = sim_inventory("a100-80gb", self.tmp.name, enable_mig=[0])
        worker = {"image": "x", "gpu": {"sm": "25%", "memory": "4GiB", "isolation": "soft"}}
        plan = make_plan(spec_of({f"w{i}": worker for i in range(4)}), inv)
        self.assertEqual(plan.errors, [])
        slots = {a.slot for a in plan.assignments.values()}
        self.assertEqual(len(slots), 1)
        slot = plan.slot(slots.pop())
        self.assertEqual(slot.profile_name, "7g.80gb")
        self.assertEqual({a.sm_percent for a in plan.assignments.values()}, {25})
        self.assertFalse(any("vượt" in w for w in plan.warnings))

    def test_laptop_falls_back_to_timeslice(self):
        inv = sim_inventory("laptop-wsl", self.tmp.name)
        spec = load_spec(ROOT / "examples/laptop.yml")
        plan = make_plan(spec, inv)
        self.assertEqual(plan.errors, [])
        self.assertEqual({a.mode for a in plan.assignments.values()}, {"timeslice"})
        self.assertTrue(any("MPS" in w for w in plan.warnings))
        # Docker trên WSL chỉ nhận --gpus all
        self.assertTrue(all("--gpus all" in c for c in preview_commands(spec, plan)))

    def test_hard_without_mig_takes_whole_gpu_or_fails(self):
        inv = sim_inventory("laptop-wsl", self.tmp.name)
        hard = {"image": "x", "gpu": {"isolation": "hard"}}
        plan = make_plan(spec_of({"a": hard}), inv)
        self.assertEqual(plan.assignments["a"].mode, "gpu")
        plan = make_plan(spec_of({"a": hard, "b": hard}), inv)
        self.assertEqual(len(plan.errors), 1)
        plan = make_plan(spec_of({"a": hard, "b": hard}, allow_degrade=True), inv)
        self.assertTrue(any("hạ xuống soft" in w for w in plan.warnings))
        self.assertEqual(len(plan.errors), 1)  # b được hạ cấp, nhưng GPU duy nhất đã bị a giữ riêng
        self.assertTrue(plan.errors[0].startswith("b:"))

    def test_too_much_memory(self):
        inv = sim_inventory("rtx4090", self.tmp.name)
        plan = make_plan(spec_of({"a": {"image": "x", "gpu": {"memory": "40GiB"}}}), inv)
        self.assertTrue(plan.errors)

    def test_mps_client_args(self):
        inv = sim_inventory("rtx4090", self.tmp.name)
        spec = spec_of({"a": {"image": "img", "environment": {"CUDA_VISIBLE_DEVICES": "0"},
                              "gpu": {"sm": "30%", "memory": "2GiB"}}})
        plan = make_plan(spec, inv)
        args = docker_run_args("t", spec.services["a"], plan.assignments["a"], inv.gpus[0].uuid, "/p")
        joined = " ".join(args)
        for part in ("--ipc=host", "-v /p:/p", "CUDA_MPS_PIPE_DIRECTORY=/p",
                     "CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=30", "CUDA_MPS_PINNED_DEVICE_MEM_LIMIT=0=2048MB"):
            self.assertIn(part, joined)
        self.assertNotIn("CUDA_VISIBLE_DEVICES", joined)


class EndToEndTest(unittest.TestCase):
    """Chạy đúng lệnh người dùng gõ, trên máy giả, rồi kiểm tra máy được dọn sạch."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, src):
        path = self.dir / name
        path.write_text((ROOT / "examples" / src).read_text(encoding="utf-8"), encoding="utf-8")
        return str(path)

    def machine(self):
        return json.loads((self.dir / ".gpuctl/sim-machine.json").read_text(encoding="utf-8"))

    def test_up_status_down(self):
        f = self.write("stack.yml", "mixed-a100-4090.yml")
        sim = ["--simulate", "a100-80gb,rtx4090"]
        code, out = quiet(cli.main, sim + ["up", "-f", f])  # thiếu --enable-mig
        self.assertEqual(code, 2, out)
        code, out = quiet(cli.main, sim + ["up", "-f", f, "--enable-mig", "--yes"])
        self.assertEqual(code, 0, out)
        m = self.machine()
        self.assertEqual(len(m["containers"]), 5)
        self.assertEqual(len(m["mps_daemons"]), 1)
        self.assertEqual(len(m["gpus"][0]["instances"]), 1)
        code, out = quiet(cli.main, sim + ["up", "-f", f, "--yes"])  # dựng lần hai phải bị chặn
        self.assertEqual(code, 1)
        code, out = quiet(cli.main, sim + ["status", "-f", f])
        self.assertEqual(code, 0)
        self.assertIn("3g.40gb", json.dumps(self.machine()))
        code, out = quiet(cli.main, sim + ["down", "-f", f])
        self.assertEqual(code, 0, out)
        m = self.machine()
        self.assertEqual((m["containers"], m["mps_daemons"], m["gpus"][0]["instances"], m["gpus"][0]["mig_enabled"]),
                         ({}, {}, [], False))
        self.assertFalse((self.dir / ".gpuctl/mixed.json").exists())

    def test_laptop_up_down(self):
        f = self.write("stack.yml", "laptop.yml")
        sim = ["--simulate", "laptop-wsl"]
        code, out = quiet(cli.main, sim + ["up", "-f", f, "--yes"])
        self.assertEqual(code, 0, out)
        self.assertEqual({c["device"] for c in self.machine()["containers"].values()}, {"all"})
        code, out = quiet(cli.main, sim + ["down", "-f", f])
        self.assertEqual((code, self.machine()["containers"]), (0, {}))

    def test_failure_midway_is_cleaned_by_down(self):
        f = self.write("stack.yml", "four-workers.yml")
        sim = ["--simulate", "rtx4090"]
        shell = SimShell("rtx4090", self.dir, echo=lambda *_: None)
        shell.run(["docker", "run", "-d", "--name", "workers-worker2", "img"], mutate=True)  # tên bị chiếm sẵn
        code, out = quiet(cli.main, sim + ["up", "-f", f, "--yes"])
        self.assertEqual(code, 1)
        self.assertIn("Conflict", out)
        state = json.loads((self.dir / ".gpuctl/workers.json").read_text(encoding="utf-8"))
        self.assertEqual([c["service"] for c in state["containers"]], ["worker0", "worker1"])
        code, out = quiet(cli.main, sim + ["down", "-f", f])
        self.assertEqual(code, 0, out)
        names = set(self.machine()["containers"])
        self.assertEqual(names, {"workers-worker2"})  # chỉ còn container không phải của gpuctl
        self.assertEqual(self.machine()["mps_daemons"], {})


if __name__ == "__main__":
    unittest.main()
