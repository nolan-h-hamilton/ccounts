from libc.math cimport INFINITY, fmin
from libc.stdint cimport INT64_MIN, UINT64_MAX

cdef extern from "<float.h>":
    double DBL_MAX
    enum:
        DBL_MAX_EXP
        DBL_MIN_EXP
        DBL_MANT_DIG

cdef extern from *:
    ctypedef long long wideInt "__int128"

ctypedef fused count_t:
    cnp.int8_t
    cnp.int16_t
    cnp.int32_t
    cnp.int64_t
    cnp.uint8_t
    cnp.uint16_t
    cnp.uint32_t
    cnp.uint64_t


def _integerWindows(const count_t[:, :] xMat not None, bint mean):
    cdef Py_ssize_t row, i, width = xMat.shape[1]
    cdef wideInt total, exactLimit = <wideInt>1 << DBL_MANT_DIG
    cdef wideInt minimum, maximum
    cdef uint64_t[::1] sumsVec
    cdef double[::1] meansVec
    cdef object numerator
    if width == 0:
        raise InputError(kind="region", context="window")
    if mean:
        meansVec = np.empty(xMat.shape[0], dtype=np.float64)
    else:
        if (<count_t>-1) < 0:
            minimum, maximum = INT64_MIN, INT64_MAX
            dtype = np.int64
        else:
            minimum, maximum = 0, UINT64_MAX
            dtype = np.uint64
        resultVec = np.empty(xMat.shape[0], dtype=dtype)
        sumsVec = resultVec.view(np.uint64)
    with nogil:
        for row in range(xMat.shape[0]):
            total = 0
            for i in range(width):
                total += xMat[row, i]
            if not mean:
                if not minimum <= total <= maximum:
                    with gil:
                        raise NumericalError(context="window")
                sumsVec[row] = <uint64_t>total
            elif -exactLimit <= total <= exactLimit:
                meansVec[row] = <double>total / width
            else:
                with gil:
                    numerator = (int(<int64_t>(total >> 64)) << 64) + int(<uint64_t>total)
                    meansVec[row] = numerator / width
    return meansVec.base if mean else resultVec


cdef inline double _twoSum(double *total, double x) noexcept nogil:
    cdef double y = total[0], high = x + y, part = high - x
    total[0] = high
    return (x - (high - part)) + (y - part)


cdef inline int _addPartial(double *partialVec, int count, double x) except -1 nogil:
    cdef int i, kept = 0
    cdef double low
    if x == 0:
        return count
    for i in range(count):
        low = _twoSum(&x, partialVec[i])
        if low != 0:
            partialVec[kept] = low
            kept += 1
    if not isfinite(x):
        with gil:
            raise NumericalError(context="window")
    if x != 0:
        partialVec[kept] = x
        kept += 1
    return kept


cdef inline double _roundedSum(const double *partialVec, int count) noexcept nogil:
    cdef double high, low, total, correction
    if count == 0:
        return 0
    count -= 1
    total = partialVec[count]
    if count == 1:
        return total + partialVec[0]
    while count:
        count -= 1
        high = total + partialVec[count]
        low = partialVec[count] - (high - total)
        total = high
        if low != 0:
            if count and (low > 0) == (partialVec[count - 1] > 0):
                correction = 2 * low
                if (total + correction) - total == correction:
                    total += correction
            break
    return total


def _evenMAD(const real_t[:, :] xMat not None):
    cdef Py_ssize_t i, col, n = xMat.shape[0], m = n // 2, rank, ties
    cdef double a, b, x, d, low, high, error, lowError, highError
    cdef double partialVec[6]
    cdef int count
    cdef double[::1] resultVec
    cdef double[:, :] distanceMat, middleMat
    if m == 0 or n % 2:
        raise InputError(kind="array")
    workMat = np.asarray(xMat).astype(np.float64, order="F")
    workMat.partition((m - 1, m), axis=0)
    pairMat = workMat[m - 1:m + 1].copy()
    with np.errstate(over="ignore"):
        np.subtract(pairMat[0], workMat[:m], out=workMat[:m])
        workMat[m:] -= pairMat[1]
    workMat.partition((m - 1, m), axis=0)
    distanceMat, middleMat = workMat, pairMat
    resultVec = np.empty(xMat.shape[1])
    with nogil:
        for col in range(xMat.shape[1]):
            a, b = middleMat[0, col], middleMat[1, col]
            low, high = distanceMat[m - 1, col], distanceMat[m, col]
            lowError, highError = -INFINITY, INFINITY
            ties, rank = 0, m - 1
            for i in range(n):
                x = xMat[i, col]
                d = fmax(a - x, x - b)
                if low == high:
                    rank -= d < low
                if d == low or d == high:
                    d = a if x <= a else x
                    error = _twoSum(&d, -x if x <= a else -b)
                    if d == low:
                        lowError = fmax(lowError, error)
                    if d == high:
                        highError = fmin(highError, error)
                    if low == high:
                        distanceMat[ties, col] = error
                        ties += 1
            if low == high and lowError != highError:
                with gil:
                    errorVec = np.asarray(distanceMat[:ties, col])
                    errorVec.partition((rank, rank + 1))
                    lowError, highError = errorVec[rank], errorVec[rank + 1]
            if b - a > DBL_MAX / 4 or high > DBL_MAX / 4:
                with gil:
                    from fractions import Fraction
                    terms = (b, -a, low, high, lowError, highError)
                    resultVec[col] = float(sum(map(Fraction, terms)) / 2)
                continue
            count = _addPartial(partialVec, 0, b)
            count = _addPartial(partialVec, count, -a)
            count = _addPartial(partialVec, count, lowError)
            count = _addPartial(partialVec, count, highError)
            count = _addPartial(partialVec, count, low)
            count = _addPartial(partialVec, count, high)
            resultVec[col] = _roundedSum(partialVec, count) / 2
    return resultVec.base


def _floatingWindows(const real_t[:, :] xMat not None, bint mean):
    cdef double partialVec[DBL_MAX_EXP - DBL_MIN_EXP + DBL_MANT_DIG]
    cdef Py_ssize_t row, i, n = xMat.shape[1]
    cdef double total, residual, error
    cdef int count
    cdef bint exact = True
    cdef double[::1] resultVec
    if n == 0:
        raise InputError(kind="region", context="window")
    resultVec = np.empty(xMat.shape[0], dtype=np.float64)
    with nogil:
        for row in range(xMat.shape[0]):
            total, residual, count = 0, 0, 0
            i = 0
            while exact and i < n:
                residual = _twoSum(&total, xMat[row, i])
                i += 1
                if residual != 0:
                    exact = False
            for i in range(i, n):
                error = _twoSum(&residual, _twoSum(&total, xMat[row, i]))
                if error != 0:
                    count = _addPartial(partialVec, count, error)
            if count:
                count = _addPartial(partialVec, count, residual)
                count = _addPartial(partialVec, count, total)
                total = _roundedSum(partialVec, count)
            else:
                total += residual
            if not isfinite(total):
                with gil:
                    raise NumericalError(context="window")
            resultVec[row] = total / n if mean else total
    return resultVec.base
