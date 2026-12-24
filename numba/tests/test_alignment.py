# See also numba.cuda.tests.test_alignment

import unittest

import numpy as np
from numba import from_dtype, njit
from numba.tests.support import TestCase, _is_armv7l


class TestAlignment(TestCase):

    def test_record_alignment(self):
        rec_dtype = np.dtype([('a', 'int32'), ('b', 'float64')], align=True)
        rec = from_dtype(rec_dtype)

        @njit((rec[:],))
        def foo(a):
            for i in range(a.size):
                a[i].a = a[i].b

        a_recarray = np.recarray(3, dtype=rec_dtype)
        for i in range(a_recarray.size):
            a_rec = a_recarray[i]
            a_rec.a = 0
            a_rec.b = (i + 1) * 123

        foo(a_recarray)
        np.testing.assert_equal(a_recarray.a, a_recarray.b)

    def test_record_misaligned(self):
        rec_dtype = np.dtype([('a', 'int32'), ('b', 'float64')])
        rec = from_dtype(rec_dtype)

        # Unlike the CUDA target, this will not generate an error
        @njit((rec[:],))
        def foo(a):
            for i in range(a.size):
                a[i].a = a[i].b

    @unittest.skipIf(_is_armv7l, "Unaligned loads unsupported")
    def test_misaligned_arrays(self):
        @njit
        def ufunc(a):
            return np.add(a, 1)

        @njit
        def strided_copy(a):
            return a[::2].copy()

        @njit
        def unify(a, b, cond):
            return a if cond else b

        dtype = np.dtype([('a', 'int32'), ('b', 'float64')], align=True)
        for dt in (np.dtype('int16'), np.dtype('float64'),
                   np.dtype('complex128'), dtype):
            aligned = np.zeros(129, dtype=dt)
            aligned['b' if dt.names else ...] = np.arange(129)
            misaligned = np.ndarray(aligned.shape, dtype=dt,
                                    buffer=bytearray(aligned.nbytes + 1),
                                    offset=1)
            misaligned[:] = aligned
            for writeable in (True, False):
                for a in (aligned, misaligned):
                    a = a[:]
                    a.flags.writeable = writeable
                    np.testing.assert_array_equal(strided_copy(a), a[::2])
                    if not dt.names:
                        np.testing.assert_array_equal(ufunc(a), a + 1)
            a, b = aligned[:], misaligned[:]
            np.testing.assert_array_equal(unify(a, b, True), a)
            np.testing.assert_array_equal(unify(a, b, False), b)

        # Each array layout has specializations for both kinds of alignment.
        self.assertEqual([sig[0].aligned for sig in ufunc.signatures],
                         [True, False] * 6)


if __name__ == '__main__':
    unittest.main()
