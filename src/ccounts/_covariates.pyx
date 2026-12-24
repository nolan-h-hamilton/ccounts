# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
import numpy as np
cimport numpy as cnp
from libc.math cimport NAN, fmax, sqrt
from libc.stdint cimport int64_t, uint8_t, uint32_t, uint64_t
from libc.string cimport memcpy, memset, strcmp

from ._checks cimport _checkIntervalBuffers, _checkTrackBuffers, _isContiguousBuffer
from .exceptions import InputError, NativeError, OperationError, SourceError

cdef extern from "native/sequenceIndex.h":
    ctypedef struct ccSequenceIndex:
        int64_t length
        size_t wordCount
        size_t blockCount
        uint64_t *validWords
        uint64_t *highWords
        uint64_t *lowWords
        uint32_t *blockCounts

    void ccSequenceIndexInitView(ccSequenceIndex *index, int64_t length,
                                 uint64_t *validWords, uint64_t *highWords,
                                 uint64_t *lowWords, uint32_t *blockCounts) noexcept nogil
    void ccSequenceIndexDestroy(ccSequenceIndex *index) noexcept nogil
    void ccSequencePrefix(const ccSequenceIndex *index, int64_t position,
                          uint8_t baseMask, int64_t *matchOut, int64_t *validOut) noexcept nogil


cdef extern from "native/twoBit.h":
    ctypedef struct ccTwoBit:
        pass

    int ccTwoBitOpen(const char *path, ccTwoBit **out, const char **error) noexcept nogil
    void ccTwoBitClose(ccTwoBit *handle) noexcept nogil
    size_t ccTwoBitSeqCount(const ccTwoBit *handle) noexcept nogil
    const char *ccTwoBitSeqName(const ccTwoBit *handle, size_t index) noexcept nogil
    int64_t ccTwoBitSeqLength(const ccTwoBit *handle, size_t index) noexcept nogil
    int ccTwoBitLoadIndex(ccTwoBit *handle, const char *chromosome,
                          ccSequenceIndex *out, const char **error) noexcept nogil


cdef struct _RunTable:
    const int64_t *starts
    const int64_t *ends
    const int64_t *totals
    const int64_t *moments
    Py_ssize_t count
    int64_t chromosomeEnd


cdef struct _ScoreCursor:
    Py_ssize_t index
    Py_ssize_t shiftedIndex
    int64_t position
    int64_t prefix


cdef struct _TrackTable:
    const int64_t *starts
    const int64_t *ends
    const double *values
    const int64_t *coveredTotals
    const double *shiftSums
    const double *shiftSumSq
    double shift
    Py_ssize_t count
    int64_t chromosomeEnd


cdef struct _TrackCursor:
    Py_ssize_t index
    int64_t position
    int64_t covered
    double deltaSum
    double deltaSumSq


cdef struct _StridedPair:
    const char *startData
    const char *endData
    const cnp.npy_intp *shape
    const cnp.npy_intp *startStrides
    const cnp.npy_intp *endStrides
    cnp.npy_intp coordinates[cnp.NPY_MAXDIMS]
    Py_ssize_t rowLength
    Py_ssize_t rowCount
    Py_ssize_t startOffset
    Py_ssize_t endOffset
    Py_ssize_t startStride
    Py_ssize_t endStride
    int outer


cnp.import_array()


cdef inline void _initStridedPair(_StridedPair *pair, cnp.ndarray queryStarts,
                                  cnp.ndarray queryEnds, Py_ssize_t count,
                                  int dimensions) noexcept:
    pair.startData = cnp.PyArray_BYTES(queryStarts)
    pair.endData = cnp.PyArray_BYTES(queryEnds)
    pair.shape = cnp.PyArray_DIMS(queryStarts)
    pair.startStrides = cnp.PyArray_STRIDES(queryStarts)
    pair.endStrides = cnp.PyArray_STRIDES(queryEnds)
    pair.rowLength = count
    pair.rowCount = 1
    pair.startOffset = 0
    pair.endOffset = 0
    pair.startStride = sizeof(int64_t)
    pair.endStride = sizeof(int64_t)
    pair.outer = 0
    if not (cnp.PyArray_ISCONTIGUOUS(queryStarts) and cnp.PyArray_ISCONTIGUOUS(queryEnds)):
        pair.outer = dimensions - 1
        pair.rowLength = pair.shape[pair.outer]
        pair.rowCount = count // pair.rowLength
        pair.startStride = pair.startStrides[pair.outer]
        pair.endStride = pair.endStrides[pair.outer]
        memset(pair.coordinates, 0, sizeof(pair.coordinates))


cdef inline void _stepStridedPair(_StridedPair *pair) noexcept nogil:
    cdef int axis
    # step through multidimensional arrays without copying
    for axis in range(pair.outer - 1, -1, -1):
        pair.coordinates[axis] += 1
        if pair.coordinates[axis] < pair.shape[axis]:
            pair.startOffset += pair.startStrides[axis]
            pair.endOffset += pair.endStrides[axis]
            break
        pair.coordinates[axis] = 0
        pair.startOffset -= (pair.shape[axis] - 1) * pair.startStrides[axis]
        pair.endOffset -= (pair.shape[axis] - 1) * pair.endStrides[axis]


cdef _RunTable _runTable(cnp.ndarray starts, cnp.ndarray ends, cnp.ndarray totals,
                         cnp.ndarray moments, cnp.ndarray positions=None) except *:
    """Store a chromosome run table with cumulative counts and first moments."""
    cdef _RunTable runs
    runs.count = _checkIntervalBuffers(positions, starts, ends, totals, moments)
    runs.starts = <const int64_t *>cnp.PyArray_DATA(starts)
    runs.ends = <const int64_t *>cnp.PyArray_DATA(ends)
    runs.totals = <const int64_t *>cnp.PyArray_DATA(totals)
    runs.moments = NULL
    if moments is not None:
        runs.moments = <const int64_t *>cnp.PyArray_DATA(moments)
    runs.chromosomeEnd = runs.starts[runs.count]
    return runs


cdef inline Py_ssize_t _searchRun(const int64_t *ends, int64_t query,
                                  Py_ssize_t lower, Py_ssize_t upper) noexcept nogil:
    """Find the smallest run index where end > query."""
    cdef Py_ssize_t middle
    while lower < upper:
        middle = lower + (upper - lower) // 2
        if ends[middle] <= query:
            lower = middle + 1
        else:
            upper = middle
    return lower


cdef inline int64_t _prefixAt(const _RunTable *runs, int64_t query,
                              Py_ssize_t index) noexcept nogil:
    cdef int64_t start = runs.starts[index]
    cdef int64_t width = max(0, min(query, runs.chromosomeEnd) - start)
    cdef int64_t count = runs.totals[index] + width
    if runs.moments == NULL:
        return count
    return query * count - (runs.moments[index] + width * (2 * start + width - 1) // 2)


def _intervalPrefix(cnp.ndarray positions not None, cnp.ndarray starts not None,
                    cnp.ndarray ends not None, cnp.ndarray totals not None,
                    cnp.ndarray moments=None):
    """Compute cumulative base counts or moments to the left of each query position."""
    cdef cnp.ndarray result
    cdef Py_ssize_t queryCount = cnp.PyArray_SIZE(positions), queryIndex, index
    cdef const int64_t *queryData
    cdef int64_t *resultData
    cdef int64_t query
    cdef _RunTable runs

    positions = cnp.PyArray_GETCONTIGUOUS(positions)
    runs = _runTable(starts, ends, totals, moments, positions)
    result = np.empty_like(positions, order="C", subok=False)
    queryData = <const int64_t *>cnp.PyArray_DATA(positions)
    resultData = <int64_t *>cnp.PyArray_DATA(result)

    with nogil:
        for queryIndex in range(queryCount):
            query = queryData[queryIndex]
            index = _searchRun(runs.ends, query, 0, runs.count)
            resultData[queryIndex] = _prefixAt(&runs, query, index)
    return result


cdef inline Py_ssize_t _seekRun(const _RunTable *runs, int64_t query,
                                Py_ssize_t index, Py_ssize_t first) noexcept nogil:
    if first and (first == runs.count or query < runs.ends[first]):
        return first

    # advance one run or binary search longer jumps
    if index >= first and (not index or query >= runs.ends[index - 1]):
        if index == runs.count or query < runs.ends[index]:
            return index
        if index + 1 == runs.count or query < runs.ends[index + 1]:
            return index + 1
    return _searchRun(runs.ends, query, first, runs.count)


cdef inline void _seekPrefix(const _RunTable *runs, int64_t position, int64_t k,
                             _ScoreCursor *cursor, const _ScoreCursor *lower) noexcept nogil:
    cdef Py_ssize_t first
    if position != cursor.position:
        cursor.position = position
        first = 0 if lower == NULL else lower.index
        cursor.index = _seekRun(runs, position, cursor.index, first)
        cursor.prefix = _prefixAt(runs, position, cursor.index)
        if runs.moments != NULL:
            first = 0 if lower == NULL else lower.shiftedIndex
            cursor.shiftedIndex = _seekRun(runs, position - k, cursor.shiftedIndex, first)
            cursor.prefix -= _prefixAt(runs, position - k, cursor.shiftedIndex)


def _scoreIntervals(cnp.ndarray queryStarts not None, cnp.ndarray queryEnds not None,
                    cnp.ndarray starts not None, cnp.ndarray ends not None,
                    cnp.ndarray totals not None, int64_t startShift=0,
                    cnp.ndarray moments=None, int64_t k=0,
                    int64_t flankBP=0, int returnMode=0):
    """Compute interval mappability or mask statistics over sorted run tables."""
    cdef _RunTable runs = _runTable(starts, ends, totals, moments)
    cdef _ScoreCursor left, right
    cdef _StridedPair pair
    cdef cnp.ndarray result
    cdef Py_ssize_t count = cnp.PyArray_SIZE(queryStarts), row, column
    cdef int dimensions = cnp.PyArray_NDIM(queryStarts)
    cdef int64_t start, end, width, delta
    cdef double *floatOut = NULL
    cdef int64_t *intOut = NULL
    cdef uint8_t *boolOut = NULL

    if (
        queryStarts.dtype != np.dtype(np.int64)
        or queryEnds.dtype != np.dtype(np.int64)
        or not cnp.PyArray_SAMESHAPE(queryStarts, queryEnds)
        or startShift < 0
        or (moments is not None and k <= 0)
        or flankBP < 0
        or returnMode < 0
        or returnMode > 2
        or (returnMode != 0 and (startShift != 0 or moments is not None))
    ):
        raise InputError(kind="array")

    if returnMode == 0:
        result = np.empty_like(queryStarts, dtype=np.float64, order="C", subok=False)
        floatOut = <double *>cnp.PyArray_DATA(result)
    elif returnMode == 1:
        result = np.empty_like(queryStarts, dtype=np.int64, order="C", subok=False)
        intOut = <int64_t *>cnp.PyArray_DATA(result)
    else:
        result = np.empty_like(queryStarts, dtype=np.bool_, order="C", subok=False)
        boolOut = <uint8_t *>cnp.PyArray_DATA(result)
    if not count:
        return result

    memset(&left, 0, sizeof(left))
    memset(&right, 0, sizeof(right))
    _initStridedPair(&pair, queryStarts, queryEnds, count, dimensions)

    with nogil:
        for row in range(pair.rowCount):
            for column in range(pair.rowLength):
                memcpy(&start, pair.startData + pair.startOffset + column * pair.startStride, sizeof(start))
                memcpy(&end, pair.endData + pair.endOffset + column * pair.endStride, sizeof(end))
                if flankBP > 0:
                    # expand interval by flankBP within [0, chromosomeEnd]
                    start = start - flankBP if start > flankBP else 0
                    end = end + flankBP if runs.chromosomeEnd - end > flankBP else runs.chromosomeEnd
                width = end - start + startShift
                start -= startShift
                # use previous right position when adjacent bins share an edge
                if start == right.position:
                    left = right
                else:
                    _seekPrefix(&runs, start, k, &left, NULL)
                _seekPrefix(&runs, end, k, &right, &left)
                delta = right.prefix - left.prefix
                if returnMode == 0:
                    if runs.moments != NULL:
                        width *= k
                    floatOut[0] = <double>delta / width
                    floatOut += 1
                elif returnMode == 1:
                    intOut[0] = delta
                    intOut += 1
                else:
                    boolOut[0] = 1 if delta > 0 else 0
                    boolOut += 1
            _stepStridedPair(&pair)

    return result if dimensions else result[()]


cdef inline Py_ssize_t _seekTrack(const _TrackTable *table, int64_t query,
                                  Py_ssize_t index, Py_ssize_t first) noexcept nogil:
    """Locate the track interval containing query using binary search.

    See ref: Press et al., 2007: Section 3.1
    """
    if first and (first == table.count or query < table.ends[first]):
        return first
    if index >= first and (not index or query >= table.ends[index - 1]):
        if index == table.count or query < table.ends[index]:
            return index
        if index + 1 == table.count or query < table.ends[index + 1]:
            return index + 1
    return _searchRun(table.ends, query, first, table.count)


cdef inline void _trackPrefixAt(const _TrackTable *table, int64_t position,
                                Py_ssize_t index, _TrackCursor *cursor) noexcept nogil:
    cdef int64_t start = table.starts[index]
    cdef int64_t bounded = position if position < table.chromosomeEnd else table.chromosomeEnd
    cdef int64_t partial = bounded - start
    cdef double delta
    cursor.index = index
    cursor.position = position
    if partial > 0:
        # add partial run overlap for query inside [start, end)
        delta = table.values[index] - table.shift
        cursor.covered = table.coveredTotals[index] + partial
        cursor.deltaSum = table.shiftSums[index] + partial * delta
        cursor.deltaSumSq = table.shiftSumSq[index] + partial * delta * delta
    else:
        cursor.covered = table.coveredTotals[index]
        cursor.deltaSum = table.shiftSums[index]
        cursor.deltaSumSq = table.shiftSumSq[index]


cdef inline void _seekTrackPrefix(const _TrackTable *table, int64_t position,
                                  _TrackCursor *cursor, const _TrackCursor *lower) noexcept nogil:
    cdef Py_ssize_t first
    if position != cursor.position:
        first = 0 if lower == NULL else lower.index
        cursor.index = _seekTrack(table, position, cursor.index, first)
        _trackPrefixAt(table, position, cursor.index, cursor)


def _scoreTrackIntervals(
    cnp.ndarray queryStarts not None, cnp.ndarray queryEnds not None,
    cnp.ndarray starts not None, cnp.ndarray ends not None,
    cnp.ndarray values not None, cnp.ndarray coveredTotals not None,
    cnp.ndarray shiftSums not None, cnp.ndarray shiftSumSq not None,
    double shift,
    cnp.ndarray invalidStarts not None, cnp.ndarray invalidEnds not None,
    cnp.ndarray invalidTotals not None,
    int statMode, bint hasFill, double fillValue, int64_t flankBP=0,
):
    """Compute overlap-weighted interval stats over track segments.

    See ref: Press et al., 2007: Eq. 14.1.8 (Corrected two-pass variance)
    """
    cdef _TrackTable table
    cdef _RunTable invalidRuns
    cdef _TrackCursor left, right
    cdef _ScoreCursor invLeft, invRight
    cdef _StridedPair pair
    cdef Py_ssize_t count = cnp.PyArray_SIZE(queryStarts), row, column
    cdef int dimensions = cnp.PyArray_NDIM(queryStarts)
    cdef int64_t start, end, totalBP, covered, uncovered, invalidBP
    cdef double deltaSum, deltaSumSq, fillDelta, totDelta, totDeltaSq, meanDelta, variance
    cdef cnp.ndarray result, weightedSum, weightedSumSquares, coveredBP, invalidMask
    cdef double *floatOut = NULL
    cdef double *sumOut = NULL
    cdef double *sumSqOut = NULL
    cdef int64_t *covOut = NULL
    cdef uint8_t *invOut = NULL

    table.count = _checkTrackBuffers(
        starts, ends, values, coveredTotals, shiftSums, shiftSumSq,
        invalidStarts, invalidEnds, invalidTotals,
    )
    table.starts = <const int64_t *>cnp.PyArray_DATA(starts)
    table.ends = <const int64_t *>cnp.PyArray_DATA(ends)
    table.values = <const double *>cnp.PyArray_DATA(values)
    table.coveredTotals = <const int64_t *>cnp.PyArray_DATA(coveredTotals)
    table.shiftSums = <const double *>cnp.PyArray_DATA(shiftSums)
    table.shiftSumSq = <const double *>cnp.PyArray_DATA(shiftSumSq)
    table.shift = shift
    table.chromosomeEnd = table.starts[table.count]

    invalidRuns.count = cnp.PyArray_SIZE(invalidEnds)
    invalidRuns.starts = <const int64_t *>cnp.PyArray_DATA(invalidStarts)
    invalidRuns.ends = <const int64_t *>cnp.PyArray_DATA(invalidEnds)
    invalidRuns.totals = <const int64_t *>cnp.PyArray_DATA(invalidTotals)
    invalidRuns.moments = NULL
    invalidRuns.chromosomeEnd = invalidRuns.starts[invalidRuns.count]

    if (
        queryStarts.dtype != np.dtype(np.int64)
        or queryEnds.dtype != np.dtype(np.int64)
        or not cnp.PyArray_SAMESHAPE(queryStarts, queryEnds)
        or flankBP < 0
        or statMode < 0
        or statMode > 4
        or table.chromosomeEnd != invalidRuns.chromosomeEnd
    ):
        raise InputError(kind="array")

    if statMode == 4:
        weightedSum = np.empty_like(queryStarts, dtype=np.float64, order="C", subok=False)
        weightedSumSquares = np.empty_like(queryStarts, dtype=np.float64, order="C", subok=False)
        coveredBP = np.empty_like(queryStarts, dtype=np.int64, order="C", subok=False)
        invalidMask = np.empty_like(queryStarts, dtype=np.bool_, order="C", subok=False)
        if not count:
            return weightedSum, weightedSumSquares, coveredBP, invalidMask
        sumOut = <double *>cnp.PyArray_DATA(weightedSum)
        sumSqOut = <double *>cnp.PyArray_DATA(weightedSumSquares)
        covOut = <int64_t *>cnp.PyArray_DATA(coveredBP)
        invOut = <uint8_t *>cnp.PyArray_DATA(invalidMask)
    else:
        result = np.empty_like(queryStarts, dtype=np.float64, order="C", subok=False)
        if not count:
            return result
        floatOut = <double *>cnp.PyArray_DATA(result)

    memset(&left, 0, sizeof(left))
    memset(&right, 0, sizeof(right))
    memset(&invLeft, 0, sizeof(invLeft))
    memset(&invRight, 0, sizeof(invRight))
    _initStridedPair(&pair, queryStarts, queryEnds, count, dimensions)

    with nogil:
        for row in range(pair.rowCount):
            for column in range(pair.rowLength):
                memcpy(&start, pair.startData + pair.startOffset + column * pair.startStride, sizeof(start))
                memcpy(&end, pair.endData + pair.endOffset + column * pair.endStride, sizeof(end))
                if flankBP > 0:
                    start = start - flankBP if start > flankBP else 0
                    end = end + flankBP if table.chromosomeEnd - end > flankBP else table.chromosomeEnd
                totalBP = end - start

                if start == right.position:
                    left = right
                else:
                    _seekTrackPrefix(&table, start, &left, NULL)
                _seekTrackPrefix(&table, end, &right, &left)
                covered = right.covered - left.covered
                deltaSum = right.deltaSum - left.deltaSum
                deltaSumSq = right.deltaSumSq - left.deltaSumSq

                if invalidRuns.count:
                    if start == invRight.position:
                        invLeft = invRight
                    else:
                        _seekPrefix(&invalidRuns, start, 0, &invLeft, NULL)
                    _seekPrefix(&invalidRuns, end, 0, &invRight, &invLeft)
                    invalidBP = invRight.prefix - invLeft.prefix
                else:
                    invalidBP = 0

                if statMode == 4:
                    # reconstruct raw weighted sums from shifted prefix differences
                    sumOut[0] = deltaSum + shift * covered
                    sumSqOut[0] = deltaSumSq + 2.0 * shift * deltaSum + shift * shift * covered
                    covOut[0] = covered
                    # mark interval invalid when any NaN or Inf span overlaps
                    invOut[0] = 1 if invalidBP > 0 else 0
                    sumOut += 1
                    sumSqOut += 1
                    covOut += 1
                    invOut += 1
                elif statMode == 3:
                    floatOut[0] = <double>covered / <double>totalBP
                    floatOut += 1
                else:
                    if invalidBP > 0:
                        floatOut[0] = NAN
                    elif hasFill:
                        # add fill value across missing bases when supplied
                        uncovered = totalBP - covered
                        fillDelta = fillValue - shift
                        totDelta = deltaSum + fillDelta * uncovered
                        totDeltaSq = deltaSumSq + fillDelta * fillDelta * uncovered
                        # shift values by c to reduce variance cancellation
                        meanDelta = totDelta / totalBP
                        if statMode == 0:
                            floatOut[0] = shift + meanDelta
                        else:
                            variance = fmax(0.0, totDeltaSq / totalBP - meanDelta * meanDelta)
                            floatOut[0] = variance if statMode == 1 else sqrt(variance)
                    elif covered == 0:
                        floatOut[0] = NAN
                    else:
                        meanDelta = deltaSum / covered
                        if statMode == 0:
                            floatOut[0] = shift + meanDelta
                        else:
                            variance = fmax(0.0, deltaSumSq / covered - meanDelta * meanDelta)
                            floatOut[0] = variance if statMode == 1 else sqrt(variance)
                    floatOut += 1
            _stepStridedPair(&pair)

    if statMode == 4:
        if dimensions:
            return weightedSum, weightedSumSquares, coveredBP, invalidMask
        return weightedSum[()], weightedSumSquares[()], coveredBP[()], invalidMask[()]
    return result if dimensions else result[()]


cdef class _SequenceTable:
    """Store a chromosome sequence as three 1-bit planes with 256-bp rank checkpoints.

    See ref: Vigna, 2008: Broadword Implementation of Rank/Select Queries (WEA 2008)
    """
    cdef ccSequenceIndex _index
    cdef bint _ownsIndex
    cdef object _validRef
    cdef object _highRef
    cdef object _lowRef
    cdef object _blockRef

    def __cinit__(self):
        memset(&self._index, 0, sizeof(self._index))
        self._ownsIndex = False
        self._validRef = None
        self._highRef = None
        self._lowRef = None
        self._blockRef = None

    def __dealloc__(self):
        if self._ownsIndex:
            ccSequenceIndexDestroy(&self._index)
            self._ownsIndex = False

    @property
    def length(self):
        return int(self._index.length)

    @staticmethod
    def fromBitplanes(
        int64_t length, cnp.ndarray validWords not None, cnp.ndarray highWords not None,
        cnp.ndarray lowWords not None, cnp.ndarray blockCounts not None,
    ):
        cdef cnp.ndarray array
        cdef Py_ssize_t wordCount, blockCount
        cdef _SequenceTable table
        cdef uint64_t *validPtr = NULL
        cdef uint64_t *highPtr = NULL
        cdef uint64_t *lowPtr = NULL
        cdef uint32_t *blockPtr

        if length < 0:
            raise InputError(kind="array")
        wordCount = (length + 63) // 64
        blockCount = length // 256 + 1
        for array in (validWords, highWords, lowWords):
            if (
                not _isContiguousBuffer(array)
                or cnp.PyArray_TYPE(array) != cnp.NPY_UINT64
                or array.ndim != 1
                or array.size != wordCount
            ):
                raise InputError(kind="array")
        if (
            not _isContiguousBuffer(blockCounts)
            or cnp.PyArray_TYPE(blockCounts) != cnp.NPY_UINT32
            or blockCounts.ndim != 1
            or blockCounts.size != 4 * blockCount
        ):
            raise InputError(kind="array")
        if wordCount > 0:
            validPtr = <uint64_t *>cnp.PyArray_DATA(validWords)
            highPtr = <uint64_t *>cnp.PyArray_DATA(highWords)
            lowPtr = <uint64_t *>cnp.PyArray_DATA(lowWords)
        blockPtr = <uint32_t *>cnp.PyArray_DATA(blockCounts)

        table = _SequenceTable()
        ccSequenceIndexInitView(
            &table._index, length, validPtr, highPtr, lowPtr, blockPtr
        )
        table._ownsIndex = False
        table._validRef = validWords
        table._highRef = highWords
        table._lowRef = lowWords
        table._blockRef = blockCounts
        return table

    def score(
        self, cnp.ndarray queryStarts not None, cnp.ndarray queryEnds not None,
        int baseMask, int denominatorMode, bint countMode, int64_t flankBP=0,
    ):
        cdef _StridedPair pair
        cdef cnp.ndarray result
        cdef Py_ssize_t count = cnp.PyArray_SIZE(queryStarts), row, column
        cdef int dimensions = cnp.PyArray_NDIM(queryStarts)
        cdef int64_t start, end, seqLength = self._index.length
        cdef int64_t prevEnd = 0, prevMatch = 0, prevValid = 0
        cdef int64_t leftMatch = 0, leftValid = 0, rightMatch = 0, rightValid = 0
        cdef int64_t matchCount, validCount, denom
        cdef uint8_t mask = <uint8_t>baseMask
        cdef double *floatOut = NULL
        cdef int64_t *intOut = NULL

        if (
            queryStarts.dtype != np.dtype(np.int64)
            or queryEnds.dtype != np.dtype(np.int64)
            or not cnp.PyArray_SAMESHAPE(queryStarts, queryEnds)
            or baseMask < 1
            or baseMask > 15
            or denominatorMode < 0
            or denominatorMode > 1
            or flankBP < 0
        ):
            raise InputError(kind="array")

        if countMode:
            result = np.empty_like(queryStarts, dtype=np.int64, order="C", subok=False)
            intOut = <int64_t *>cnp.PyArray_DATA(result)
        else:
            result = np.empty_like(queryStarts, dtype=np.float64, order="C", subok=False)
            floatOut = <double *>cnp.PyArray_DATA(result)
        if not count:
            return result
        _initStridedPair(&pair, queryStarts, queryEnds, count, dimensions)

        with nogil:
            for row in range(pair.rowCount):
                for column in range(pair.rowLength):
                    memcpy(&start, pair.startData + pair.startOffset + column * pair.startStride, sizeof(start))
                    memcpy(&end, pair.endData + pair.endOffset + column * pair.endStride, sizeof(end))
                    if flankBP > 0:
                        start = start - flankBP if start > flankBP else 0
                        end = end + flankBP if seqLength - end > flankBP else seqLength
                    if start == prevEnd:
                        leftMatch = prevMatch
                        leftValid = prevValid
                    else:
                        ccSequencePrefix(&self._index, start, mask, &leftMatch, &leftValid)
                    if end == prevEnd:
                        rightMatch = prevMatch
                        rightValid = prevValid
                    else:
                        ccSequencePrefix(&self._index, end, mask, &rightMatch, &rightValid)
                        prevEnd = end
                        prevMatch = rightMatch
                        prevValid = rightValid
                    matchCount = rightMatch - leftMatch
                    validCount = rightValid - leftValid
                    if countMode:
                        intOut[0] = matchCount
                        intOut += 1
                    else:
                        denom = validCount if denominatorMode == 0 else (end - start)
                        floatOut[0] = (<double>matchCount / <double>denom) if denom > 0 else NAN
                        floatOut += 1
                _stepStridedPair(&pair)

        return result if dimensions else result[()]


cdef class _TwoBitFile:
    """Read sequence lengths and chromosome bitplanes from a UCSC .2bit"""
    cdef ccTwoBit *_handle
    cdef public str path
    cdef public dict chromosomeSizes

    def __cinit__(self):
        self._handle = NULL

    def __init__(self, path):
        cdef bytes pathBytes = str(path).encode("utf-8")
        cdef const char *pathPtr = pathBytes
        cdef const char *error = NULL
        cdef int status
        cdef size_t i, count
        cdef const char *name
        cdef int64_t length

        self.path = str(path)
        self.chromosomeSizes = {}
        with nogil:
            status = ccTwoBitOpen(pathPtr, &self._handle, &error)
        if status != 0:
            if error != NULL:
                raise NativeError((<bytes>error).decode("utf-8"))
            raise OperationError()

        count = ccTwoBitSeqCount(self._handle)
        for i in range(count):
            name = ccTwoBitSeqName(self._handle, i)
            length = ccTwoBitSeqLength(self._handle, i)
            self.chromosomeSizes[(<bytes>name).decode("utf-8")] = int(length)

    def close(self):
        if self._handle != NULL:
            with nogil:
                ccTwoBitClose(self._handle)
            self._handle = NULL

    def __dealloc__(self):
        if self._handle != NULL:
            ccTwoBitClose(self._handle)
            self._handle = NULL

    def loadChromosome(self, str chromosome):
        cdef bytes chromBytes
        cdef const char *chromPtr
        cdef const char *error = NULL
        cdef int status
        cdef _SequenceTable table

        if self._handle == NULL:
            raise SourceError(kind="closed")
        chromBytes = chromosome.encode("utf-8")
        chromPtr = chromBytes
        table = _SequenceTable()
        with nogil:
            status = ccTwoBitLoadIndex(self._handle, chromPtr, &table._index, &error)
        if status != 0:
            if error != NULL and strcmp(error, "Unknown source or chromosome") == 0:
                raise SourceError(kind="missing", context=chromosome)
            if error != NULL:
                raise NativeError((<bytes>error).decode("utf-8"))
            raise OperationError()
        table._ownsIndex = True
        return table
