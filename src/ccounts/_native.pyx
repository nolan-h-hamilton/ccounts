# cython: language_level=3, boundscheck=False, wraparound=False, initializedcheck=False, cdivision=True
import numpy as np
from .exceptions import (
    AllocationError,
    CountError,
    EstimateWarning,
    InputError,
    NativeError,
    NegativeBedGraphError,
    NumericalError,
    OperationError,
    OutputExistsError,
    SourceError,
)
from pathlib import Path
from time import perf_counter
cimport numpy as cnp
from cpython.pyport cimport PY_SSIZE_T_MAX
from ._checks cimport _checkLogValues
from libc.stdint cimport int64_t, uint64_t, uint8_t, uint16_t, uint32_t
from libc.math cimport log, log1p, fabs, fmax
from libc.stdlib cimport calloc, free
from libc.string cimport memcpy, strcmp

cdef extern from "native/countsBackend.h":
    ctypedef struct ccSource:
        pass
    ctypedef struct ccOptions:
        int countMode
        int bamInputMode
        uint16_t flagExclude
        int minMappingQuality
        int64_t minTemplateLengthBP
        int64_t maxTemplateLengthBP
        int64_t shiftForward5p
        int64_t shiftReverse5p
        int64_t extendFrom5pBP
        int fragmentsUseReadSupport
    ctypedef struct ccTotals:
        uint64_t scannedRecords
        double eventMass
        double spanBP
        int64_t rangeStart
        int64_t rangeEnd
    ctypedef struct ccFragmentTarget:
        ccSource *source
        ccOptions options
        const char *error
    ctypedef struct ccBedGraphTarget:
        const char *chromosome
        int64_t length
        double *weightedSum
        double *weightedSumSquares
        int64_t *coveredBP
        uint8_t *invalidMask
    int ccReadBedGraphMoments(const char *, const char *, ccBedGraphTarget *, size_t,
                              int64_t, int, int, int, size_t *, int64_t *, double *,
                              const char **) nogil
    int ccOpen(const char *, int, const char *, const char *, int, ccSource **, const char **) nogil
    void ccClose(ccSource *) noexcept nogil
    int ccChromosomeCount(ccSource *) nogil
    const char *ccChromosomeName(ccSource *, int) nogil
    int64_t ccChromosomeLength(ccSource *, int) nogil
    int ccCount(ccSource *, const char *, int64_t, int64_t, int64_t, int64_t,
                const ccOptions *, double *, double *, size_t,
                int64_t *, int64_t *, const char **) nogil
    int ccRegionTotals(ccSource *, const char *, int64_t, int64_t, int64_t,
                       const ccOptions *, ccTotals *, const char **) nogil
    int ccFragmentsBatch(ccFragmentTarget *, size_t, const char *, int64_t,
                         int64_t, int64_t, int64_t, size_t, double *, double *,
                         ccTotals *, int64_t *, int64_t *, const char **) nogil
    int ccRegionEndpointTotal(ccSource *, const char *, int64_t, const int64_t *,
                              size_t, const ccOptions *, double *, const char **) nogil
    int ccInspect(ccSource *, const ccOptions *, int, int *, const char **) nogil
    int ccReadLength(ccSource *, const ccOptions *, uint32_t *, const char **) nogil
    int ccSourceRange(ccSource *, const char *, uint64_t, uint16_t, uint64_t *, uint64_t *, const char **) nogil
    int ccChromRange(ccSource *, const char *, int64_t, const ccOptions *, int64_t *, int64_t *, const char **) nogil
    int ccChromosomeCorrelations(ccSource *, const char *, const ccOptions *, size_t,
                                 double *, uint64_t *, const char **) nogil
    int ccBuildIndex(const char *, int, const char *, int, const char **) nogil

cdef extern from "native/fastaIndex.h":
    ctypedef struct ccFasta:
        pass
    int ccFastaOpen(const char *path, ccFasta **out, const char **error) noexcept nogil
    void ccFastaClose(ccFasta *handle) noexcept nogil
    int ccFastaSeqCount(const ccFasta *handle) noexcept nogil
    const char *ccFastaSeqName(const ccFasta *handle, int index) noexcept nogil
    int64_t ccFastaSeqLength(const ccFasta *handle, int index) noexcept nogil
    int ccFastaLoadBitplanes(ccFasta *handle, const char *chromosome,
                             int64_t expectedLength, uint64_t *validWords,
                             uint64_t *highWords, uint64_t *lowWords,
                             uint32_t *blockCounts, const char **error) noexcept nogil

cdef extern from "native/covariateIO.h":
    ctypedef struct ccIntervalData:
        int64_t *starts
        int64_t *ends
        double *values
        size_t count
        int64_t *invalidStarts
        int64_t *invalidEnds
        size_t invalidCount
    ctypedef struct ccParseSpec:
        int chromCol
        int startCol
        int endCol
        int valueCol
        char delimiter
        char commentChar
        int skipLines
        int oneBased
        int strict
        int isMask
    int ccReadIntervalsForChrom(const char *path, const char *indexPath,
                                const char *chromosome, int64_t chromLength,
                                const ccParseSpec *spec, ccIntervalData *out,
                                const char **error) noexcept nogil
    int ccReadAllIntervals(const char *path, const char *const *chromNames,
                           const int64_t *chromLengths, size_t chromCount,
                           const ccParseSpec *spec, ccIntervalData *outs,
                           const char **error) noexcept nogil
    void ccIntervalDataDestroy(ccIntervalData *data) noexcept nogil

# numeric codes passed to countsBackend
cdef enum:
    sourceBAM = 0
    sourceFragments = 1
    sourceBedGraph = 2
    sourceFasta = 3

    modeCoverage = 0
    modeConservedFractionalOverlap = 1
    modeCenter = 2
    modeFivePrime = 3
    modeFFP = 4
    modeBinOverlap = 5

    inputReads = 0
    inputFragments = 1
    inputRead1 = 2

cdef enum:
    pairedInspectSampleSize = 1000

# log2(x) = log(x) * log2E
cdef const double log2E = 1.4426950408889634074
cdef const double log1pRatioLimit = 0.5
cdef const double safeDifferenceMagnitude = 8.988465674311578e307
cdef const double minNormalDouble = 2.2250738585072014e-308

cnp.import_array()

include "pairedFragmentLength.pxi"
include "lengthScale.pxi"
include "mappabilityCorrection.pxi"
include "h5ad.pxi"

cdef int _kind(str kind) except -1:
    if kind == "BAM": return sourceBAM
    if kind == "FRAGMENTS": return sourceFragments
    if kind == "BEDGRAPH": return sourceBedGraph
    if kind == "FASTA": return sourceFasta
    raise SourceError()

cdef ccOptions _options(object options) except *:
    cdef ccOptions out
    cdef str mode = options.countMode
    cdef str bamMode = options.bamInputMode
    if mode == "coverage": out.countMode = modeCoverage
    elif mode == "conservedFractionalOverlap": out.countMode = modeConservedFractionalOverlap
    elif mode == "center": out.countMode = modeCenter
    elif mode == "fiveprime": out.countMode = modeFivePrime
    elif mode == "ffp": out.countMode = modeFFP
    elif mode == "binOverlap": out.countMode = modeBinOverlap
    else: raise InputError(kind="option", context="countMode")
    if bamMode in ("reads", "auto"): out.bamInputMode = inputReads
    elif bamMode == "fragments": out.bamInputMode = inputFragments
    elif bamMode == "read1": out.bamInputMode = inputRead1
    else: raise InputError(kind="option", context="bamInputMode")
    out.flagExclude = options.flagExclude
    out.minMappingQuality = options.minMappingQuality
    out.minTemplateLengthBP = options.minTemplateLengthBP
    out.maxTemplateLengthBP = 0 if options.maxTemplateLengthBP is None else options.maxTemplateLengthBP
    out.shiftForward5p = options.shiftForward5p
    out.shiftReverse5p = options.shiftReverse5p
    out.extendFrom5pBP = 0 if options.extendFrom5pBP is None else options.extendFrom5pBP
    out.fragmentsUseReadSupport = options.fragmentsUseReadSupport
    return out

cdef void _raise(int status, const char *error) except *:
    if status != 0:
        if error != NULL:
            raise NativeError((<bytes>error).decode("utf-8"))
        raise OperationError()

def _readBedGraphMoments(path, index, grid, tuple chromosomes not None,
                         bint requireNonnegative, bint strict, int threads):
    from .counting import BedGraphMoments

    cdef bytes pathBytes = path.encode("utf-8")
    cdef bytes indexBytes
    cdef const char *pathPointer = pathBytes
    cdef const char *indexPointer = NULL
    cdef const char *error = NULL
    cdef int64_t binSize = grid.binSizeBP, length
    cdef size_t negativeTarget = 0
    cdef int64_t negativeRow = 0
    cdef double negativeValue = 0.0
    cdef Py_ssize_t i, count, n = len(chromosomes)
    cdef int status
    cdef ccBedGraphTarget *targets
    cdef cnp.ndarray values, squares, coverage, invalid
    if index is not None:
        indexBytes = index.encode("utf-8")
        indexPointer = indexBytes
    if binSize <= 0 or not n:
        raise InputError(kind="grid")
    names = [chrom.encode("utf-8") for chrom in chromosomes]
    result = {}
    targets = <ccBedGraphTarget *>calloc(n, sizeof(ccBedGraphTarget))
    if targets == NULL:
        raise AllocationError()
    try:
        for i in range(n):
            chrom = chromosomes[i]
            length = grid.chromosomeSizes[chrom]
            if length <= 0 or chrom in result:
                raise InputError(kind="grid")
            count = 1 + (length - 1) // binSize
            values = np.zeros(count, dtype=np.float64)
            squares = np.zeros(count, dtype=np.float64)
            coverage = np.zeros(count, dtype=np.int64)
            invalid = np.zeros(count, dtype=np.bool_)
            result[chrom] = BedGraphMoments(values, squares, coverage, invalid)
            targets[i].chromosome = names[i]
            targets[i].length = length
            targets[i].weightedSum = <double *>values.data
            targets[i].weightedSumSquares = <double *>squares.data
            targets[i].coveredBP = <int64_t *>coverage.data
            targets[i].invalidMask = <uint8_t *>invalid.data
        with nogil:
            status = ccReadBedGraphMoments(
                pathPointer, indexPointer, targets, n, binSize, requireNonnegative,
                strict, threads, &negativeTarget, &negativeRow, &negativeValue, &error)
        if negativeRow:
            raise NegativeBedGraphError(path, negativeRow, negativeValue,
                                        chromosomes[negativeTarget], index is not None)
        _raise(status, error)
        return result
    finally:
        free(targets)


cdef class NativeSource:
    cdef ccSource *_source
    cdef dict _sizes
    cdef str _barcodeAllowListFile
    cdef str _barcodeTag
    cdef int _threads
    cdef public tuple chromosomeNames
    cdef public dict chromosomeSizes
    cdef public str path
    cdef public str sourceKind

    def __cinit__(self):
        self._source = NULL

    def __init__(self, path, sourceKind, chromosomeSizes, *, barcodeAllowListFile="", barcodeTag="CB", threads=1):
        cdef bytes pathBytes = str(path).encode("utf-8")
        cdef bytes allowBytes = str(barcodeAllowListFile).encode("utf-8")
        cdef bytes tagBytes = barcodeTag.encode("utf-8")
        cdef const char *pathPointer = pathBytes
        cdef const char *allowPointer = allowBytes
        cdef const char *tagPointer = tagBytes
        cdef int kind = _kind(sourceKind)
        cdef int threadCount = threads
        cdef int status, i, n
        cdef const char *error = NULL
        cdef const char *name
        cdef int64_t length
        if kind == sourceFasta: raise SourceError()
        if threadCount < 1: raise InputError(kind="integer", context="threads")
        self.path = str(path)
        self._barcodeAllowListFile = str(barcodeAllowListFile)
        self._barcodeTag = str(barcodeTag)
        self._threads = threadCount
        self.sourceKind = sourceKind
        self._sizes = dict(chromosomeSizes)
        with nogil:
            status = ccOpen(pathPointer, kind, allowPointer, tagPointer, threadCount, &self._source, &error)
        _raise(status, error)
        self.chromosomeSizes = {}
        n = ccChromosomeCount(self._source)
        names = []
        for i in range(n):
            name = ccChromosomeName(self._source, i)
            chromosome = (<bytes>name).decode("utf-8")
            names.append(chromosome)
            length = ccChromosomeLength(self._source, i)
            if length >= 0:
                self.chromosomeSizes[chromosome] = int(length)
                if chromosome in self._sizes and self._sizes[chromosome] != length:
                    self.close()
                    raise InputError(kind="grid")
        self.chromosomeNames = tuple(names)

    def __dealloc__(self):
        if self._source != NULL:
            ccClose(self._source)
            self._source = NULL

    cdef void _checkOpen(self) except *:
        if self._source == NULL: raise SourceError(kind="closed")

    def close(self):
        if self._source != NULL:
            with nogil:
                ccClose(self._source)
            self._source = NULL

    def countRegion(self, chromosome, int64_t start, int64_t end, int64_t binSizeBP, options, returnRawNoiseMass=False, bint returnRange=False):
        cdef bytes name = chromosome.encode("utf-8")
        cdef const char *namePointer = name
        cdef int64_t length
        cdef int64_t rangeStart = 0, rangeEnd = 0
        cdef int64_t *rangeStartPointer = &rangeStart if returnRange else NULL
        cdef int64_t *rangeEndPointer = &rangeEnd if returnRange else NULL
        cdef Py_ssize_t count
        cdef ccOptions parsed = _options(options)
        cdef int status
        cdef const char *error = NULL
        cdef cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] values
        cdef cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] mass
        cdef double *massPointer = NULL
        self._checkOpen()
        length = self._sizes[chromosome]
        if start < 0 or end <= start or end > length or binSizeBP <= 0 or start % binSizeBP or (end != length and end % binSizeBP):
            raise InputError(kind="region")
        count = (end - start + binSizeBP - 1) // binSizeBP
        values = np.zeros(count, dtype=np.float64)
        if returnRawNoiseMass:
            mass = np.zeros(count, dtype=np.float64)
            massPointer = <double *>mass.data
        with nogil:
            status = ccCount(self._source, namePointer, length, start, end, binSizeBP, &parsed,
                             <double *>values.data, massPointer, count,
                             rangeStartPointer, rangeEndPointer, &error)
        _raise(status, error)
        if returnRange:
            return values, (mass if returnRawNoiseMass else None), (int(rangeStart), int(rangeEnd))
        return values, mass if returnRawNoiseMass else None

    def totalsRegion(self, chromosome, int64_t start, int64_t end, options):
        cdef bytes name = chromosome.encode("utf-8")
        cdef const char *namePointer = name
        cdef int64_t length
        cdef ccOptions parsed = _options(options)
        cdef ccTotals totals
        cdef int status
        cdef const char *error = NULL
        self._checkOpen()
        length = self._sizes[chromosome]
        if start < 0 or end <= start or end > length: raise InputError(kind="region")
        with nogil:
            status = ccRegionTotals(self._source, namePointer, length, start, end, &parsed, &totals, &error)
        _raise(status, error)
        return {
            "scannedRecords": int(totals.scannedRecords),
            "eventMass": totals.eventMass,
            "spanBP": totals.spanBP,
            "rangeStart": int(totals.rangeStart),
            "rangeEnd": int(totals.rangeEnd),
        }

    def regionEndpointTotal(self, chromosome,
                            cnp.ndarray[cnp.int64_t, ndim=2, mode="c"] intervals not None,
                            options):
        cdef bytes name = chromosome.encode("utf-8")
        cdef const char *namePointer = name
        cdef int64_t length
        cdef size_t count = intervals.shape[0]
        cdef ccOptions parsed = _options(options)
        cdef double total
        cdef int status
        cdef const char *error = NULL
        self._checkOpen()
        length = self._sizes[chromosome]
        if not count or intervals.shape[1] != 2 or not intervals.flags.aligned:
            raise InputError(kind="region")
        with nogil:
            status = ccRegionEndpointTotal(
                self._source, namePointer, length, <const int64_t *>intervals.data,
                count, &parsed, &total, &error)
        _raise(status, error)
        return total

    def pairedEnd(self, options):
        cdef ccOptions parsed = _options(options)
        cdef int paired, status
        cdef const char *error = NULL
        self._checkOpen()
        with nogil:
            status = ccInspect(self._source, &parsed, pairedInspectSampleSize, &paired, &error)
        _raise(status, error)
        return bool(paired)

    def readLength(self, options):
        cdef ccOptions parsed = _options(options)
        cdef uint32_t length
        cdef int status
        cdef const char *error = NULL
        self._checkOpen()
        with nogil:
            status = ccReadLength(self._source, &parsed, &length, &error)
        _raise(status, error)
        return int(length)

    def sourceRange(self, chromosome, uint16_t flagExclude):
        cdef bytes name = chromosome.encode("utf-8")
        cdef const char *namePointer = name
        cdef uint64_t length = self._sizes[chromosome]
        cdef uint64_t start, end
        cdef int status
        cdef const char *error = NULL
        self._checkOpen()
        with nogil:
            status = ccSourceRange(self._source, namePointer, length, flagExclude, &start, &end, &error)
        _raise(status, error)
        return int(start), int(end)

    def chromRange(self, chromosome, options):
        cdef ccOptions parsed = _options(options)
        cdef bytes name = chromosome.encode("utf-8")
        cdef const char *namePointer = name
        cdef int64_t length = self._sizes[chromosome]
        cdef int64_t start, end
        cdef int status
        cdef const char *error = NULL
        self._checkOpen()
        with nogil:
            status = ccChromRange(self._source, namePointer, length, &parsed, &start, &end, &error)
        _raise(status, error)
        return int(start), int(end)

    def chromosomeCorrelations(self, chromosome, options, Py_ssize_t maxLengthBP):
        cdef bytes name = chromosome.encode("utf-8")
        cdef const char *namePointer = name
        cdef ccOptions parsed = _options(options)
        cdef uint64_t readCounts[2]
        cdef int status
        cdef const char *error = NULL
        cdef cnp.ndarray[cnp.float64_t, ndim=1, mode="c"] curve
        self._checkOpen()
        if maxLengthBP <= 0 or maxLengthBP == PY_SSIZE_T_MAX:
            raise InputError(kind="option", context="maxLengthBP")
        curve = np.empty(maxLengthBP + 1, dtype=np.float64)
        with nogil:
            status = ccChromosomeCorrelations(
                self._source, namePointer, &parsed, maxLengthBP,
                <double *>curve.data, readCounts, &error)
        _raise(status, error)
        return curve, readCounts[0], readCounts[1]

    def estimateFragmentLength(self, options, fragmentLengthOptions, int singleEndThreads=1):
        cdef ccOptions parsed = _options(options)

        cdef NativeSource scanSource = self

        self._checkOpen()
        if self.sourceKind != "BAM":
            raise SourceError()
        if options.bamInputMode == "fragments" or self.pairedEnd(options):
            started = perf_counter()
            result = _pairedFragmentLength(
                self.path, self._threads, parsed.flagExclude,
                parsed.minMappingQuality, parsed.minTemplateLengthBP, parsed.maxTemplateLengthBP,
                self._barcodeAllowListFile, self._barcodeTag)
            result.update({"method": "pairedTemplateMedian", "warnings": [],
                           "runtimeSeconds": perf_counter() - started})
            if result["status"] == "insufficientData":
                result["warnings"].append(EstimateWarning.variants["fewFragments"])
            return result
        from .fragmentLength import _estimateSingleEnd
        if singleEndThreads > self._threads:
            scanSource = NativeSource(
                self.path, self.sourceKind, self._sizes,
                barcodeAllowListFile=self._barcodeAllowListFile,
                barcodeTag=self._barcodeTag, threads=singleEndThreads)
        try:
            result = _estimateSingleEnd(scanSource, options, fragmentLengthOptions)
            result["settings"]["threads"] = scanSource._threads
            return result
        finally:
            if scanSource is not self:
                scanSource.close()


def _fragmentsBatch(tuple sources not None, tuple options not None, chromosome, int64_t start,
                    int64_t end, int64_t binSizeBP=0, bint returnRawNoiseMass=False, bint returnRange=False):
    cdef Py_ssize_t rowCount = len(sources), count = 0, row
    cdef NativeSource first, source
    cdef int64_t length
    cdef bytes name = chromosome.encode("utf-8")
    cdef const char *namePointer = name
    cdef const char *error = NULL
    cdef ccFragmentTarget *targets = NULL
    cdef ccTotals *totals = NULL
    cdef int64_t *rangeStarts = NULL
    cdef int64_t *rangeEnds = NULL
    cdef cnp.ndarray values, mass
    cdef double *valuesPointer = NULL
    cdef double *massPointer = NULL
    cdef int status

    if not rowCount or len(options) != rowCount:
        raise InputError(kind="array")
    first = sources[0]
    if first is None:
        raise InputError(kind="array")
    length = first._sizes[chromosome]
    if start < 0 or end <= start or end > length or binSizeBP < 0 or (
        binSizeBP and (start % binSizeBP or (end != length and end % binSizeBP))
    ):
        raise InputError(kind="region")

    try:
        targets = <ccFragmentTarget *>calloc(rowCount, sizeof(ccFragmentTarget))
        if targets == NULL:
            raise AllocationError()
        for row in range(rowCount):
            source = sources[row]
            if (source is None or source.sourceKind != "FRAGMENTS" or
                    source.path != first.path or source._sizes[chromosome] != length):
                raise InputError(kind="array")
            source._checkOpen()
            targets[row].source = source._source
            targets[row].options = _options(options[row])

        if binSizeBP:
            count = (end - start - 1) // binSizeBP + 1
            values = np.zeros((rowCount, count), dtype=np.float64)
            valuesPointer = <double *>values.data
            if returnRawNoiseMass:
                mass = np.zeros_like(values)
                massPointer = <double *>mass.data
            if returnRange:
                rangeStarts = <int64_t *>calloc(rowCount, sizeof(int64_t))
                rangeEnds = <int64_t *>calloc(rowCount, sizeof(int64_t))
                if rangeStarts == NULL or rangeEnds == NULL:
                    raise AllocationError()
        else:
            totals = <ccTotals *>calloc(rowCount, sizeof(ccTotals))
            if totals == NULL:
                raise AllocationError()

        with nogil:
            status = ccFragmentsBatch(targets, rowCount, namePointer, length, start, end,
                                      binSizeBP, count, valuesPointer, massPointer,
                                      totals, rangeStarts, rangeEnds, &error)
        _raise(status, error)

        output = []
        for row in range(rowCount):
            if targets[row].error != NULL:
                output.append(NativeError((<bytes>targets[row].error).decode("utf-8")))
            elif totals != NULL:
                output.append({
                    "scannedRecords": int(totals[row].scannedRecords),
                    "eventMass": totals[row].eventMass,
                    "spanBP": totals[row].spanBP,
                    "rangeStart": int(totals[row].rangeStart),
                    "rangeEnd": int(totals[row].rangeEnd),
                })
            elif returnRange:
                output.append((
                    values[row],
                    mass[row] if massPointer != NULL else None,
                    (int(rangeStarts[row]), int(rangeEnds[row])),
                ))
            else:
                output.append((values[row], mass[row] if massPointer != NULL else None))
        return output
    finally:
        free(rangeEnds)
        free(rangeStarts)
        free(totals)
        free(targets)


def checkIndex(path, sourceKind, *, threads=1):
    source = NativeSource(path, sourceKind, {}, threads=threads)
    source.close()
    return True


def indexSource(path, sourceKind, *, targetPath=None, threads=1):
    cdef bytes pathBytes = str(path).encode("utf-8")
    cdef bytes targetBytes
    cdef const char *pathPointer = pathBytes
    cdef const char *targetPointer
    cdef int kind = _kind(sourceKind)
    cdef int threadCount = threads
    cdef int status
    cdef const char *error = NULL
    if threadCount < 1: raise InputError(kind="integer", context="threads")
    if kind == sourceBedGraph and (targetPath is None or str(targetPath) == str(path)):
        raise InputError(kind="option", context="targetPath")
    if kind == sourceBedGraph and Path(targetPath).exists():
        raise OutputExistsError()
    if kind != sourceBedGraph and targetPath is not None:
        raise InputError(kind="option", context="targetPath")
    targetBytes = b"" if targetPath is None else str(targetPath).encode("utf-8")
    targetPointer = targetBytes
    with nogil:
        status = ccBuildIndex(pathPointer, kind, targetPointer, threadCount, &error)
    _raise(status, error)
    return str(path) if kind != sourceBedGraph else str(targetPath)


cdef class _FastaSource:
    """Read sequence lengths and chromosome bitplanes from an indexed FASTA file."""
    cdef ccFasta *_handle
    cdef public str path
    cdef public dict chromosomeSizes

    def __cinit__(self):
        self._handle = NULL

    def __init__(self, path):
        cdef bytes pathBytes = str(path).encode("utf-8")
        cdef const char *pathPtr = pathBytes
        cdef const char *error = NULL
        cdef int status, i, count
        cdef const char *name
        cdef int64_t length

        self.path = str(path)
        self.chromosomeSizes = {}
        with nogil:
            status = ccFastaOpen(pathPtr, &self._handle, &error)
        if status != 0:
            if error != NULL and strcmp(error, "Source index required") == 0:
                raise SourceError(kind="index", context=str(path))
            _raise(status, error)

        count = ccFastaSeqCount(self._handle)
        for i in range(count):
            name = ccFastaSeqName(self._handle, i)
            length = ccFastaSeqLength(self._handle, i)
            self.chromosomeSizes[(<bytes>name).decode("utf-8")] = int(length)

    def close(self):
        if self._handle != NULL:
            with nogil:
                ccFastaClose(self._handle)
            self._handle = NULL

    def __dealloc__(self):
        if self._handle != NULL:
            ccFastaClose(self._handle)
            self._handle = NULL

    def loadBitplanes(self, str chromosome, int64_t expectedLength):
        cdef bytes chromBytes
        cdef const char *chromPtr
        cdef const char *error = NULL
        cdef int status
        cdef Py_ssize_t wordCount, blockCount
        cdef cnp.ndarray validWords, highWords, lowWords, blockCounts
        cdef uint64_t *validPtr = NULL
        cdef uint64_t *highPtr = NULL
        cdef uint64_t *lowPtr = NULL
        cdef uint32_t *blockPtr

        if self._handle == NULL:
            raise SourceError(kind="closed")
        if expectedLength < 0:
            raise InputError(kind="integer", context="expectedLength")
        chromBytes = chromosome.encode("utf-8")
        chromPtr = chromBytes

        wordCount = (expectedLength + 63) // 64
        blockCount = expectedLength // 256 + 1
        # allocate contiguous bitplane and checkpoint arrays owned by NumPy
        validWords = np.empty(wordCount, dtype=np.uint64)
        highWords = np.empty(wordCount, dtype=np.uint64)
        lowWords = np.empty(wordCount, dtype=np.uint64)
        blockCounts = np.empty(4 * blockCount, dtype=np.uint32)
        if wordCount > 0:
            validPtr = <uint64_t *>cnp.PyArray_DATA(validWords)
            highPtr = <uint64_t *>cnp.PyArray_DATA(highWords)
            lowPtr = <uint64_t *>cnp.PyArray_DATA(lowWords)
        blockPtr = <uint32_t *>cnp.PyArray_DATA(blockCounts)

        with nogil:
            status = ccFastaLoadBitplanes(
                self._handle, chromPtr, expectedLength,
                validPtr, highPtr, lowPtr, blockPtr, &error
            )
        if status != 0:
            if error != NULL and strcmp(error, "Unknown source or chromosome") == 0:
                raise SourceError(kind="missing", context=chromosome)
            _raise(status, error)
        return validWords, highWords, lowWords, blockCounts


cdef ccParseSpec _makeParseSpec(
    int chromCol, int startCol, int endCol, int valueCol,
    object delimiter, object commentChar, int skipLines,
    bint oneBased, bint strict, bint isMask,
) except *:
    cdef ccParseSpec spec
    cdef int delimCode = 0, commentCode = 0
    if delimiter is not None:
        if not isinstance(delimiter, str) or len(delimiter) != 1 or ord(delimiter) > 127:
            raise InputError(kind="option", context="delimiter")
        delimCode = ord(delimiter)
    if commentChar is not None and commentChar != "":
        if not isinstance(commentChar, str) or len(commentChar) != 1 or ord(commentChar) > 127:
            raise InputError(kind="option", context="commentChar")
        commentCode = ord(commentChar)
    if skipLines < 0:
        raise InputError(kind="integer", context="skipLines")
    spec.chromCol = chromCol
    spec.startCol = startCol
    spec.endCol = endCol
    spec.valueCol = valueCol
    spec.delimiter = <char>delimCode
    spec.commentChar = <char>commentCode
    spec.skipLines = skipLines
    spec.oneBased = 1 if oneBased else 0
    spec.strict = 1 if strict else 0
    spec.isMask = 1 if isMask else 0
    return spec


cdef tuple _copyIntervalData(const ccIntervalData *data, bint isMask):
    cdef cnp.ndarray starts, ends, invalidStarts, invalidEnds
    cdef cnp.ndarray valuesArray
    cdef object values = None
    # copy native interval buffers into NumPy arrays before freeing
    starts = np.empty(data.count, dtype=np.int64)
    ends = np.empty(data.count, dtype=np.int64)
    if data.count > 0:
        memcpy(cnp.PyArray_DATA(starts), data.starts, data.count * sizeof(int64_t))
        memcpy(cnp.PyArray_DATA(ends), data.ends, data.count * sizeof(int64_t))
    if not isMask:
        valuesArray = np.empty(data.count, dtype=np.float64)
        if data.count > 0:
            memcpy(cnp.PyArray_DATA(valuesArray), data.values, data.count * sizeof(double))
        values = valuesArray
    invalidStarts = np.empty(data.invalidCount, dtype=np.int64)
    invalidEnds = np.empty(data.invalidCount, dtype=np.int64)
    if data.invalidCount > 0:
        memcpy(cnp.PyArray_DATA(invalidStarts), data.invalidStarts, data.invalidCount * sizeof(int64_t))
        memcpy(cnp.PyArray_DATA(invalidEnds), data.invalidEnds, data.invalidCount * sizeof(int64_t))
    return starts, ends, values, invalidStarts, invalidEnds


def _readTrackIntervals(
    path, indexPath, chromosome, int64_t chromLength,
    int chromCol, int startCol, int endCol, int valueCol,
    delimiter, commentChar, int skipLines,
    bint oneBased, bint strict, bint isMask,
):
    """Load sorted track intervals and invalid spans using htslib."""
    cdef bytes pathBytes = str(path).encode("utf-8")
    cdef bytes indexBytes
    cdef bytes chromBytes = str(chromosome).encode("utf-8")
    cdef const char *pathPtr = pathBytes
    cdef const char *indexPtr = NULL
    cdef const char *chromPtr = chromBytes
    cdef const char *error = NULL
    cdef ccParseSpec spec = _makeParseSpec(
        chromCol, startCol, endCol, valueCol,
        delimiter, commentChar, skipLines, oneBased, strict, isMask,
    )
    cdef ccIntervalData data
    cdef int status

    if indexPath is not None:
        indexBytes = str(indexPath).encode("utf-8")
        indexPtr = indexBytes
    data.starts = NULL
    data.ends = NULL
    data.values = NULL
    data.count = 0
    data.invalidStarts = NULL
    data.invalidEnds = NULL
    data.invalidCount = 0

    try:
        with nogil:
            status = ccReadIntervalsForChrom(
                pathPtr, indexPtr, chromPtr, chromLength, &spec, &data, &error
            )
        _raise(status, error)
        return _copyIntervalData(&data, isMask)
    finally:
        # release native interval arrays on both success and error paths
        ccIntervalDataDestroy(&data)


def _readAllTrackIntervals(
    path, chromSizes,
    int chromCol, int startCol, int endCol, int valueCol,
    delimiter, commentChar, int skipLines,
    bint oneBased, bint strict, bint isMask,
):
    """Load sorted track intervals and invalid spans using htslib."""
    cdef bytes pathBytes = str(path).encode("utf-8")
    cdef const char *pathPtr = pathBytes
    cdef const char *error = NULL
    cdef ccParseSpec spec = _makeParseSpec(
        chromCol, startCol, endCol, valueCol,
        delimiter, commentChar, skipLines, oneBased, strict, isMask,
    )
    cdef list items = list(chromSizes.items())
    cdef Py_ssize_t i, n = len(items)
    cdef list chromNames = [item[0] for item in items]
    cdef list encodedNames = [str(name).encode("utf-8") for name in chromNames]
    cdef const char **namePtrs = NULL
    cdef int64_t *lengths = NULL
    cdef ccIntervalData *outs = NULL
    cdef int status

    if n == 0:
        return {}

    try:
        namePtrs = <const char **>calloc(n, sizeof(const char *))
        lengths = <int64_t *>calloc(n, sizeof(int64_t))
        outs = <ccIntervalData *>calloc(n, sizeof(ccIntervalData))
        if namePtrs == NULL or lengths == NULL or outs == NULL:
            raise AllocationError()
        for i in range(n):
            namePtrs[i] = <const char *><bytes>encodedNames[i]
            lengths[i] = <int64_t>items[i][1]
        with nogil:
            status = ccReadAllIntervals(
                pathPtr, namePtrs, lengths, <size_t>n, &spec, outs, &error
            )
        _raise(status, error)
        result = {}
        for i in range(n):
            result[chromNames[i]] = _copyIntervalData(&outs[i], isMask)
        return result
    finally:
        if outs != NULL:
            for i in range(n):
                ccIntervalDataDestroy(&outs[i])
            free(outs)
        free(lengths)
        free(namePtrs)

ctypedef fused real_t:
    cnp.float32_t
    cnp.float64_t

include "null.pxi"

cdef inline double _logSum(double x, double p) noexcept nogil:
    cdef double high, low, total, removed, residual
    if x > 0:
        high = fmax(x, p)
        low = x if p > x else p
        return (log(high) + log1p(low / high)) * log2E
    total = p + x
    removed = total - p
    residual = (p - (total - removed)) + (x - removed)
    return (log(total) + log1p(residual / total)) * log2E

cdef void _logLoop(const real_t *values, const real_t *reference, real_t *out,
                    Py_ssize_t count, double pseudocount) noexcept nogil:
    cdef Py_ssize_t i
    cdef double x, r, scale, scaledX, scaledR, delta, ratio
    for i in range(count):
        x = values[i]
        if reference == NULL:
            out[i] = <real_t>_logSum(x, pseudocount)
        else:
            r = reference[i]
            scale = fmax(fmax(fabs(x), fabs(r)), pseudocount)
            scaledR = (r + pseudocount) / scale if r < 0 else r / scale + pseudocount / scale
            delta = x / scale - r / scale
            if scaledR > 0 and fabs(delta) <= log1pRatioLimit * scaledR:
                if (x >= 0 and r >= 0) or (x <= 0 and r <= 0) or (fabs(x) <= safeDifferenceMagnitude and fabs(r) <= safeDifferenceMagnitude):
                    delta = (x - r) / scale
                ratio = delta / scaledR
                out[i] = <real_t>(log1p(ratio) * log2E)
            else:
                scaledX = (x + pseudocount) / scale if x < 0 else x / scale + pseudocount / scale
                if scaledX >= minNormalDouble and scaledR >= minNormalDouble:
                    out[i] = <real_t>(log(scaledX / scaledR) * log2E)
                else:
                    out[i] = <real_t>(_logSum(x, pseudocount) - _logSum(r, pseudocount))


def logValues(values, reference, double pseudocount, out):
    cdef cnp.ndarray valuesArray
    cdef cnp.ndarray outArray
    cdef cnp.ndarray referenceArray
    cdef Py_ssize_t count = _checkLogValues(values, reference, pseudocount, out)
    cdef const cnp.float32_t *reference32 = NULL
    cdef const cnp.float64_t *reference64 = NULL
    valuesArray = values
    outArray = out
    if reference is not None:
        referenceArray = reference
        if cnp.PyArray_TYPE(valuesArray) == cnp.NPY_FLOAT32: reference32 = <const cnp.float32_t *>referenceArray.data
        else: reference64 = <const cnp.float64_t *>referenceArray.data
    if cnp.PyArray_TYPE(valuesArray) == cnp.NPY_FLOAT32:
        with nogil:
            _logLoop(<const cnp.float32_t *>valuesArray.data, reference32, <cnp.float32_t *>outArray.data, count, pseudocount)
    else:
        with nogil:
            _logLoop(<const cnp.float64_t *>valuesArray.data, reference64, <cnp.float64_t *>outArray.data, count, pseudocount)
    return out
