"""Exercise the Linux RISC-V CPU target through the public JIT APIs."""
import math
import os
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from numba import cfunc, njit, prange
from numba.core import codegen, config


@njit(cache=True, parallel=True)
def parallel_sum(values):
    total = 0.0
    for i in prange(values.size):
        total += values[i]
    return total


@unittest.skipUnless(
    sys.platform == "linux" and platform.machine() == "riscv64",
    "requires Linux riscv64",
)
class TestRISCV(unittest.TestCase):
    def test_float_abi_and_exceptions(self):
        @njit(boundscheck=True, nogil=True, debug=True)
        def at_sin(values, index):
            return math.sin(values[index])

        values = np.array([0.75])
        self.assertAlmostEqual(at_sin(values, 0), math.sin(0.75))
        with self.assertRaises(IndexError):
            at_sin(values, 1)

        @cfunc("float64(float64)")
        def double(value):
            return value * 2.0

        self.assertEqual(double.ctypes(2.5), 5.0)

    def test_blas(self):
        try:
            import scipy.linalg  # noqa: F401
        except ImportError:
            self.skipTest("requires SciPy")

        @njit
        def dot(left, right):
            return np.dot(left, right)

        values = np.arange(64, dtype=np.float64)
        self.assertAlmostEqual(dot(values, values * 0.125),
                               np.dot(values, values * 0.125))

    def test_parallel_cache_in_new_process(self):
        # A fresh process must reconstruct the scheduler symbol references
        # and call the loaded native object through its new entry point.
        code = """
import numpy as np
from numba import threading_layer
from numba.tests.test_riscv import parallel_sum

assert parallel_sum(np.arange(1003, dtype=np.float64)) == 502503.0
print(threading_layer(), sum(parallel_sum.stats.cache_hits.values()))
"""
        with tempfile.TemporaryDirectory() as cache_dir:
            env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir)
            layers = ("omp", "tbb", "workqueue")
            requested_layer = env.get("NUMBA_THREADING_LAYER")
            for expected_hits in (0, 1):
                result = subprocess.check_output(
                    [sys.executable, "-c", code], env=env, text=True,
                )
                layer, hits = result.splitlines()[-1].split()
                self.assertIn(layer, layers)
                if requested_layer in layers:
                    self.assertEqual(layer, requested_layer)
                self.assertEqual(int(hits), expected_hits)

    def test_rvv_loop_and_tail(self):
        @njit
        def add(out, a, b):
            for i in range(out.size):
                out[i] = a[i] + b[i]

        for size in (0, 1, 7, 127, 1003):
            a = np.arange(size, dtype=np.float64)
            b = a * 0.5
            out = np.empty_like(a)
            add(out, a, b)
            np.testing.assert_array_equal(out, a + b)

        features = config.CPU_FEATURES
        if features is None:
            features = codegen._get_riscv64_host_features()
        asm = add.inspect_asm(add.signatures[0])
        vectorize = config.LOOP_VECTORIZE and config.OPT
        if "+v" in features.split(",") and vectorize:
            self.assertRegex(asm, r"\bvseti?vli\b")
            self.assertRegex(asm, r"\bvfadd\.vv\b")
        elif config.CPU_NAME == "generic" and not config.CPU_FEATURES:
            self.assertNotRegex(asm, r"\b(vseti?vli|vfadd\.vv)\b")
            self.assertRegex(asm, r"\bfadd\.d\b")

    def test_aot_links_scalar_helpers(self):
        code = """if 1:
            import sys
            import tempfile
            import numpy as np
            from numba import njit
            from numba.extending import overload
            from numba.pycc import CC

            def helper(a): pass

            @overload(helper)
            def ol_helper(a):
                def impl(a):
                    for i in range(len(a)):
                        a[i] += 1
                return impl

            def use_helper(a):
                helper(a)

            njit(use_helper)(np.zeros(3))
            for cpu in sys.argv[2:]:
                cc = CC("aot_helper")
                cc.target_cpu = cpu
                cc.output_dir = tempfile.mkdtemp(dir=sys.argv[1])
                cc.export("use_helper", "void(f8[::1])")(use_helper)
                cc.compile()
            sys.path.insert(0, cc.output_dir)
            import aot_helper
            a = np.zeros(100)
            aot_helper.use_helper(a)
            assert a.sum() == 100
            """
        with tempfile.TemporaryDirectory() as tmpdir:
            def run(*cpus):
                return subprocess.run([sys.executable, "-c", code, tmpdir,
                                       *cpus], capture_output=True, text=True,
                                      timeout=300)

            for cpu in "generic", "host":
                result = run(cpu)
                self.assertEqual(result.returncode, 0, result.stderr)
            features = codegen._get_riscv64_host_features().split(",")
            if "+v" in features and config.CPU_FEATURES is None:
                result = run("host", "generic")
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn("Compile the module in a new process",
                              result.stderr)


class TestHybridCPU(unittest.TestCase):
    def setUp(self):
        self.addCleanup(codegen._is_hybrid_riscv64.cache_clear)

    def mock_cpus(self, *uarchs):
        cpuinfo = "".join(f"processor\t: {i}\nuarch\t\t: {uarch}\n"
                          for i, uarch in enumerate(uarchs))
        codegen._is_hybrid_riscv64.cache_clear()
        return mock.patch("builtins.open", mock.mock_open(read_data=cpuinfo))

    def test_cpu_name(self):
        with mock.patch.object(codegen.ll, "get_host_cpu_name",
                               return_value="vendor-a"):
            with self.mock_cpus("vendor,a", "vendor,a"):
                self.assertEqual(codegen._get_riscv64_cpu_name(),
                                 "vendor-a")
            with self.mock_cpus("vendor,a", "vendor,b"):
                self.assertEqual(codegen._get_riscv64_cpu_name(),
                                 "generic-rv64")
        self.assertEqual(codegen._get_riscv64_cpu_name("vendor-a"),
                         "vendor-a")

    def test_vector_length(self):
        def host_features():
            return codegen.ll.FeatureMap(v=True, zba=True, zvl1024b=True)

        with mock.patch.object(codegen.ll, "get_host_cpu_features",
                               side_effect=host_features):
            with self.mock_cpus("vendor,b", "vendor,b"):
                self.assertEqual(codegen._get_riscv64_host_features(),
                                 "+v,+zba,+zvl1024b")
            with self.mock_cpus("vendor,a", "vendor,b"):
                self.assertEqual(codegen._get_riscv64_host_features(),
                                 "+v,+zba")

    def test_parts_of_extensions(self):
        # Linux 6.6 reports A, C and V, but not what they consist of.
        def host_features():
            return codegen.ll.FeatureMap(
                a=True, zaamo=False, zalrsc=False, zacas=False,
                c=True, zca=False, zcd=False, zcb=False,
                v=True, zve32x=False, zve64d=False, zvbb=False)

        with mock.patch.object(codegen.ll, "get_host_cpu_features",
                               side_effect=host_features):
            self.assertEqual(codegen._get_riscv64_host_features(),
                             "+a,+c,+v,-zacas,-zcb,-zvbb")

    def test_unsupported_feature(self):
        for value in (True, False):
            features = codegen.ll.FeatureMap(v=True, zicfiss=value)
            with mock.patch.object(codegen.ll, "get_host_cpu_features",
                                   return_value=features):
                self.assertEqual(codegen._get_riscv64_host_features(), "+v")


if __name__ == "__main__":
    unittest.main()
