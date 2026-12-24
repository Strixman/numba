import os
import unittest

from numba.tests.support import TestCase, run_in_subprocess

try:
    from numba.np.ufunc import omppool
except ImportError:
    omppool = None

_has_cpu_groups = hasattr(omppool, 'set_cpu_group')
_cpus = (sorted(os.sched_getaffinity(0))
         if hasattr(os, 'sched_getaffinity') else [])

_prelude = """if 1:
    import ctypes
    import threading
    import numpy as np
    import numba
    from numba import (cpu_group, get_cpu_group, get_cpu_groups,
                       get_num_threads, get_thread_id, guvectorize, njit,
                       objmode, prange, set_cpu_group, set_num_threads,
                       vectorize)

    LEFT, RIGHT = {left}, {right}
    sched_getcpu = ctypes.CDLL(None).sched_getcpu
    sched_getcpu.argtypes = ()

    @njit(parallel=True, nogil=True)
    def cpus(n):
        seen = np.full(n, -1)
        ids = np.full(n, -1)
        for i in prange(n):
            seen[i] = sched_getcpu()
            ids[i] = get_thread_id()
        return seen, ids

    def check_runs_on(group, nthreads=None):
        seen, ids = cpus(1000)
        assert set(seen) <= set(group), (set(seen), group)
        expected = len(group) if nthreads is None else nthreads
        assert set(ids) == set(range(expected)), set(ids)
        assert get_num_threads() == expected
"""


@unittest.skipUnless(_has_cpu_groups and len(_cpus) >= 4,
                     "requires OpenMP CPU groups and 4 CPUs")
class TestCPUGroups(TestCase):
    # The groups need to be defined before the process starts.
    _numba_parallel_test_ = False

    left, right = _cpus[1:2], _cpus[2:4]

    def run_code(self, code, **envvars):
        groups = ';'.join(f"{name}:{','.join(map(str, cpus))}" for name, cpus
                          in (('left', self.left), ('right', self.right)))
        env = dict(os.environ,
                   LIBOMPTARGET_HOST_CPU_GROUPS=groups,
                   NUMBA_THREADING_LAYER='omp',
                   NUMBA_NUM_THREADS=str(len(_cpus)))
        env.pop('NUMBA_CPU_GROUP', None)
        env.update(envvars)
        prelude = _prelude.format(left=self.left, right=self.right)
        return run_in_subprocess(prelude + code, env=env, timeout=300)

    def test_selection(self):
        self.run_code("""
    assert get_cpu_groups() == ('left', 'right')
    assert get_cpu_group() is None
    total = get_num_threads()
    check_runs_on(range(1024), total)
    with cpu_group('left'):
        check_runs_on(LEFT)
        with cpu_group('right'):
            assert get_cpu_group() == 'right'
            check_runs_on(RIGHT)
            set_num_threads(1)
            check_runs_on(RIGHT, 1)
            set_num_threads(total)
            with cpu_group(None):
                check_runs_on(range(1024), total)
        assert get_cpu_group() == 'left'
        check_runs_on(LEFT)
    assert get_cpu_group() is None
    check_runs_on(range(1024), total)
        """)

    def test_default_group(self):
        self.run_code("""
    assert get_cpu_group() == 'right'
    check_runs_on(RIGHT)
    thread = threading.Thread(target=check_runs_on, args=(RIGHT,))
    thread.start()
    thread.join()
    set_cpu_group(None)
    check_runs_on(range(1024), numba.config.NUMBA_NUM_THREADS)
        """, NUMBA_CPU_GROUP='right')

    def test_errors(self):
        self.run_code("""
    for name in ('other', '', 'left;right'):
        try:
            set_cpu_group(name)
        except ValueError as e:
            assert 'available groups: left, right' in str(e)
        else:
            raise AssertionError(name)
    assert get_cpu_group() is None

    def try_select():
        try:
            set_cpu_group('left')
        except RuntimeError:
            return True
        return False

    @njit(parallel=True)
    def select():
        failed = np.zeros(4, np.bool_)
        for i in prange(4):
            with objmode(result='boolean'):
                result = try_select()
            failed[i] = result
        return failed

    assert select().all()
    with cpu_group('right'):
        assert select().all()
        check_runs_on(RIGHT)
        """)

    def test_wrong_threading_layer(self):
        self.run_code("""
    assert get_cpu_groups() == ()
    assert get_cpu_group() is None
    set_cpu_group(None)
    try:
        set_cpu_group('left')
    except RuntimeError as e:
        assert "'omp' threading layer" in str(e)
    else:
        raise AssertionError
        """, NUMBA_THREADING_LAYER='workqueue')

    def test_undefined_groups(self):
        self.run_code("""
    assert get_cpu_groups() == ()
    try:
        set_cpu_group('left')
    except ValueError as e:
        assert 'available groups: none' in str(e)
    else:
        raise AssertionError
    check_runs_on(range(1024), numba.config.NUMBA_NUM_THREADS)
        """, LIBOMPTARGET_HOST_CPU_GROUPS='')

    def test_results(self):
        self.run_code("""
    @njit(parallel=True)
    def reduce(a):
        total = 0.
        low = np.inf
        for i in prange(a.shape[0]):
            total += a[i].sum()
            low = min(low, a[i].min())
        return total, low, np.sqrt(a) + a * 2

    @njit(parallel=True)
    def nested(n):
        out = np.zeros((n, n))
        for i in prange(n):
            for j in prange(n):
                out[i, j] = i * n + j
            out[i] += np.ones(n)
        return out

    @njit(parallel=True)
    def inner(out, cpu, i):
        for j in prange(len(out)):
            out[j] = i + j
            cpu[j] = sched_getcpu()

    @njit(parallel=True)
    def outer(n):
        out = np.zeros((n, n))
        cpu = np.zeros((n, n), np.int64)
        for i in prange(n):
            inner(out[i], cpu[i], i)
        return out, cpu

    @njit(parallel=True)
    def fail(n):
        for i in prange(n):
            if i == n - 1:
                raise ValueError(i)

    @vectorize(['float64(float64, float64)'], target='parallel')
    def add(x, y):
        return x + y

    @guvectorize(['void(float64[:], float64[:])'], '(n)->(n)',
                 target='parallel', nopython=True)
    def cumulate(x, out):
        total = 0.
        for i in range(len(x)):
            total += x[i]
            out[i] = total

    a = np.random.RandomState(0).rand(101, 37)
    total, low, combined = reduce.py_func(a)
    grid = np.arange(23.)
    for name, group in (('left', LEFT), ('right', RIGHT)):
        with cpu_group(name):
            res = reduce(a)
            np.testing.assert_allclose(res[0], total)
            assert res[1] == low
            np.testing.assert_allclose(res[2], combined)
            np.testing.assert_array_equal(nested(23), nested.py_func(23))
            out, cpu = outer(23)
            np.testing.assert_array_equal(out, grid[:, None] + grid)
            assert set(cpu.ravel()) <= set(group)
            np.testing.assert_array_equal(add(a, a), a + a)
            np.testing.assert_allclose(cumulate(a), a.cumsum(axis=1))
            try:
                fail(10)
            except ValueError as e:
                assert e.args == (9,)
            else:
                raise AssertionError
            check_runs_on(group)
        """)

    def test_nested_threads(self):
        self.run_code("""
    @njit(parallel=True)
    def inner(nthreads):
        set_num_threads(nthreads)
        return cpus(1000)

    @njit(parallel=True)
    def outer(n, nthreads):
        seen = np.zeros((n, 1000), np.int64)
        ids = np.zeros((n, 1000), np.int64)
        for i in prange(n):
            seen[i], ids[i] = inner(nthreads)
        return seen, ids

    for name, group in ((None, range(1024)), ('left', LEFT), ('right', RIGHT)):
        with cpu_group(name):
            for nthreads in (1, 2, 3):
                for _ in range(5):
                    seen, ids = outer(4, nthreads)
                    used = set(seen.ravel())
                    assert used <= set(group), (name, used)
                    for row in ids:
                        used = set(row)
                        assert used == set(range(nthreads)), (name, used)
            check_runs_on(group, None if name else get_num_threads())
        """)

    def test_concurrent_groups(self):
        self.run_code("""
    cpus(1)
    errors = []

    def work(name, group):
        try:
            with cpu_group(name):
                for _ in range(200):
                    check_runs_on(group)
        except BaseException as e:
            errors.append(e)

    # Two threads share each group.
    threads = [threading.Thread(target=work, args=args)
               for args in (('left', LEFT), ('right', RIGHT)) * 2]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise errors[0]
    assert get_cpu_group() is None
        """)


if __name__ == '__main__':
    unittest.main()
