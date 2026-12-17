import math
from dataclasses import dataclass, replace

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .checks import checkedInteger
from .counting import CountBlock
from .exceptions import EstimateError, InputError, NumericalError
from .lengthScale import _lengthScaleExclusions


@dataclass(frozen=True)
class NullOptions:
    method: str = "circularShift"
    blockSizeBins: int = 64
    drawCount: int = 999
    randomSeed: int = 42

    def __post_init__(self):
        methods = ("circularShift", "blockBootstrap")
        if type(self.method) is not str or self.method not in methods:
            raise InputError(kind="option", context="method")
        for name in ("blockSizeBins", "drawCount"):
            object.__setattr__(self, name, checkedInteger(getattr(self, name), name, 1))
        seed = checkedInteger(self.randomSeed, "randomSeed", 0, 2**64 - 1)
        object.__setattr__(self, "randomSeed", seed)


def _directTail(x, value, alternative):
    if alternative == "greater":
        return np.mean(x >= value, axis=0)
    if alternative == "less":
        return np.mean(x <= value, axis=0)
    lower = np.mean(x <= value, axis=0)
    upper = np.mean(x >= value, axis=0)
    return np.minimum(1.0, 2 * np.minimum(lower, upper))


@dataclass(frozen=True)
class EmpiricalNull:
    # index draws on axis 0 and separate regions on axis 1 when present
    replicates: np.ndarray
    regions: tuple = ()
    sampleIDs: tuple = ()

    def __post_init__(self):
        x = np.asarray(self.replicates)
        if x.ndim == 0 or not x.size or x.dtype.kind not in "iuf":
            raise InputError(kind="array", context="replicates")
        if x.dtype.kind == "f" and not np.isfinite(x).all():
            raise NumericalError(context="replicates")
        object.__setattr__(self, "replicates", x)

    @property
    def median(self):
        return self._median(deviation=False)

    @property
    def MAD(self):
        return self._median(deviation=True)

    def _median(self, deviation):
        x = self.replicates
        low, high = (len(x) - 1) // 2, len(x) // 2
        if not deviation and low == high and x.dtype.kind in "iu":
            return np.partition(x, low, axis=0)[low].copy()
        if (
            x.dtype.kind in "iu"
            and x.dtype.itemsize == 8
            and (x.min() < -(2**51) or x.max() > 2**51)
        ):
            workArr = np.partition(x, (low, high), axis=0)
            twiceMedian = workArr[low].astype(object) + workArr[high].astype(object)
            if not deviation:
                return np.asarray(twiceMedian, dtype=float) / 2
            workArr = workArr.astype(object)
            workArr *= 2
            workArr -= twiceMedian
            np.abs(workArr, out=workArr)
            workArr.partition((low, high), axis=0)
            return np.asarray(workArr[low] + workArr[high], dtype=float) / 4
        if deviation and low != high and x.dtype.kind == "f" and x.itemsize <= 8:
            from ._native import _evenMAD

            dtype = np.float32 if x.itemsize <= 4 else np.float64
            valuesMat = np.asarray(x, dtype=dtype).reshape(len(x), -1)
            return _evenMAD(valuesMat).reshape(x.shape[1:])[()]
        workArr = x.astype(np.result_type(x, np.float64), order="F")
        workArr.partition((low, high), axis=0)
        left, right = workArr[low].copy(), workArr[high].copy()
        with np.errstate(over="ignore"):
            if deviation:
                np.subtract(left, workArr[:high], out=workArr[:high])
                workArr[high:] -= right
                workArr.partition((low, high), axis=0)
                total = (right - left) + (workArr[low] + workArr[high])
            else:
                total = left + right
        finite = np.isfinite(total)
        if finite.all():
            return total / 2
        if deviation:
            half = (right / 2 - left / 2) + (workArr[low] / 2 + workArr[high] / 2)
        else:
            half = left / 2 + right / 2
        return np.where(finite, total / 2, half)[()]

    def quantile(self, q):
        q = np.asarray(q)
        if q.dtype.kind == "c":
            raise TypeError("Quantiles must be real")
        if not ((q >= 0) & (q <= 1)).all():
            raise ValueError("Quantiles must be in the range [0, 1]")
        x = self.replicates
        probabilityVec = np.arange(1, len(x) + 1, dtype=float)
        probabilityVec /= len(x)
        ranks = np.searchsorted(probabilityVec, q, side="left")
        if ranks.size <= len(x).bit_length():
            ordered = np.partition(x, np.ravel(ranks), axis=0)
        else:
            ordered = np.sort(x, axis=0)
        return np.take(ordered, ranks, axis=0)

    def cdf(self, value):
        return self.tailProbability(value, alternative="less")

    def tailProbability(self, value, *, alternative="greater"):
        x = self.replicates
        supplied = value
        value = np.asarray(value)
        if value.dtype.kind not in "iuf" or (
            value.dtype.kind == "f" and not np.isfinite(value).all()
        ):
            raise InputError(kind="values")
        if alternative not in ("greater", "less", "twoSided"):
            raise InputError(kind="option", context="alternative")
        # Include ties in both tails. Avoid a draws x query bins comparison array.
        shape = np.broadcast_shapes(value.shape, x.shape[1:])
        direct = shape == x.shape[1:]
        usePython = False
        if (
            isinstance(supplied, (list, tuple))
            and value.dtype.kind == "f"
            and value.itemsize <= 8
            and value.size
            and (value.min() <= -(2**53) or value.max() >= 2**53)
        ):
            value = np.asarray(supplied, dtype=object)
            for i, v in enumerate(value.flat):
                if isinstance(v, np.floating):
                    value.flat[i] = float(v)
                elif isinstance(v, np.integer):
                    value.flat[i] = int(v)
            usePython = True
        elif (x.dtype.kind == "f") != (value.dtype.kind == "f"):
            integers = value if x.dtype.kind == "f" else x
            usePython = (
                integers.dtype.itemsize == 8
                and np.result_type(x, value).itemsize <= 8
                and integers.size > 0
                and (integers.min() < -(2**53) or integers.max() > 2**53)
            )
        if usePython and x.dtype.type is np.longdouble and x.itemsize == 8:
            x = np.asarray(x, dtype=float)
        if usePython and value.dtype.type is np.longdouble:
            value = np.asarray(value, dtype=float)
        if direct and not usePython:
            return _directTail(x, value, alternative)
        outside = None
        if (
            x.dtype.kind in "iu"
            and value.dtype.kind in "iu"
            and np.result_type(x, value).kind == "f"
        ):
            if x.dtype.kind == "u":
                outside, tail = value < 0, "greater"
            else:
                outside, tail = value > np.iinfo(x.dtype).max, "less"
            value = value.astype(x.dtype)
        query = np.broadcast_to(value, shape)
        result = np.empty(shape)
        for index in np.ndindex(x.shape[1:]):
            scoresVec = x[(slice(None),) + index]
            if direct:
                result[index] = _directTail(
                    scoresVec.astype(object), query.item(index), alternative
                )
                continue
            target = (Ellipsis,) + tuple(
                i if n > 1 else slice(None) for i, n in zip(index, x.shape[1:])
            )
            ordered = np.sort(scoresVec)
            v = query[target]
            if usePython:
                ordered = ordered.astype(object)
                v = v.astype(object, copy=False)
            if alternative != "greater":
                lower = np.searchsorted(ordered, v, side="right") / len(x)
            if alternative != "less":
                upper = (len(x) - np.searchsorted(ordered, v)) / len(x)
            if alternative == "twoSided":
                result[target] = np.minimum(1.0, 2 * np.minimum(lower, upper))
            else:
                result[target] = upper if alternative == "greater" else lower
        if outside is not None:
            result[np.broadcast_to(outside, shape)] = alternative == tail
        return result[()]


def _runs(grid, regions, excludeRanges, options):
    # Exclude partial bins and genomic fragments too short for a complete block.
    _, exclusions = _lengthScaleExclusions(
        grid.chromosomeSizes, {} if excludeRanges is None else excludeRanges
    )
    size = grid.binSizeBP
    minimum = size * (
        options.blockSizeBins if options.method == "blockBootstrap" else 1
    )
    ends = {}
    positions = {}
    for chrom, start, end in regions:
        start, end = grid.checkRegion(chrom, start, end)
        if start < ends.get(chrom, 0):
            raise InputError(kind="region")
        ends[chrom] = end
        origin = start
        spans = []
        end -= end % size
        intervals = exclusions.get(chrom, ())
        i = positions.get(chrom, 0)
        while i < len(intervals):
            left, right = intervals[i]
            if left >= end:
                break
            if right > start:
                stop = left - left % size
                if stop - start >= minimum:
                    spans.append((start, stop))
                start = ((right + size - 1) // size) * size
            if right > end:
                break
            i += 1
        positions[chrom] = i
        if end - start >= minimum:
            spans.append((start, end))
        yield chrom, origin, spans


def _groups(nRows, rowGroups, bootstrap):
    if rowGroups is None:
        return (range(nRows),) if bootstrap else tuple((i,) for i in range(nRows))
    labels = np.asarray(rowGroups, dtype=object)
    if labels.shape != (nRows,):
        raise InputError(kind="identifiers", context="rowGroups")
    members = {}
    for row, label in enumerate(labels):
        if not isinstance(label, (int, np.integer, str)) or isinstance(label, bool):
            raise InputError(kind="identifiers", context="rowGroups")
        members.setdefault(label, []).append(row)
    return tuple(members.values())


def _donorStarts(eligible, width):
    # A block is usable exactly when the two prefix counts of exclusions match.
    invalid = np.empty(eligible.size + 1, dtype=np.intp)
    invalid[0] = 0
    np.cumsum(~eligible, out=invalid[1:])
    starts = np.flatnonzero(invalid[width:] == invalid[:-width])
    if not starts.size:
        raise EstimateError(kind="insufficient", context="donorBins")
    return starts


def _stream(seed, index):
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(index,)))


def _draws(values, spans, options, rowGroups, donorBins, streams):
    bootstrap = options.method == "blockBootstrap"
    groups = _groups(len(values), rowGroups, bootstrap)
    if donorBins is not None:
        donorBins = np.asarray(donorBins)
        if (
            not bootstrap
            or donorBins.dtype != bool
            or donorBins.shape not in (values.shape, values.shape[1:])
        ):
            raise InputError(kind="option", context="donorBins")

    # Bickel et al. (2010), §§4.2, 5.1. Sample overlapping blocks within
    # each segment, trimming excess bins to retain the segment length.
    sources = []
    for (start, end), stream in zip(spans, streams):
        data = values[:, start:end]
        if data.dtype.kind == "f" and not np.isfinite(data).all():
            raise InputError(kind="values")
        if not bootstrap:
            continue
        width = options.blockSizeBins
        blocks = sliding_window_view(data, width, axis=1)
        count = (end - start + width - 1) // width
        starts = blocks.shape[1]
        if donorBins is not None and donorBins.ndim == 1:
            starts = _donorStarts(donorBins[start:end], width)
        for rows in groups:
            if donorBins is not None and donorBins.ndim == 2:
                eligible = donorBins[rows[0], start:end].copy()
                for row in rows[1:]:
                    eligible &= donorBins[row, start:end]
                starts = _donorStarts(eligible, width)
            sources.append((start, end, rows, blocks, starts, count, stream))

    complete = sum(end - start for start, end in spans) == values.shape[1]
    for _ in range(options.drawCount):
        out = np.empty_like(values, order="C") if complete else values.copy()
        if bootstrap:
            for start, end, rows, blocks, starts, count, stream in sources:
                offsets = stream.choice(starts, size=count)
                for row in rows:
                    out[row, start:end] = blocks[row, offsets].reshape(-1)[
                        : end - start
                    ]
        else:
            for (start, end), stream in zip(spans, streams):
                shifts = stream.integers(end - start, size=len(groups))
                for rows, shift in zip(groups, shifts):
                    for row in rows:
                        out[row, start : start + shift] = values[row, end - shift : end]
                        out[row, start + shift : end] = values[row, start : end - shift]
        yield out
        del out


def _input(
    values, options, segments, excludeRanges, rowGroups, donorBins, statistic=None
):
    options = NullOptions() if options is None else options
    if not isinstance(options, NullOptions):
        raise InputError(kind="option", context="options")
    block = isinstance(values, CountBlock)
    x = values.values if block else np.asarray(values)
    if x.ndim not in (1, 2) or not x.size or x.dtype.kind not in "iuf":
        raise InputError(kind="array")
    x = np.atleast_2d(x)
    bounds = []
    if segments is None:
        segments = ((0, x.shape[1]),)
    for start, end in segments:
        start = checkedInteger(start, "startBin")
        end = checkedInteger(end, "endBin", 1, x.shape[1])
        if start >= end or (bounds and start < bounds[-1][1]):
            raise InputError(kind="region")
        bounds.append((start, end))
    if block:
        origin, size = int(values.startBP), values.grid.binSizeBP
        regions = (
            (values.chromosome, origin + a * size, min(values.endBP, origin + b * size))
            for a, b in bounds
        )
        bounds = [
            ((a - origin) // size, (b - origin) // size)
            for _, _, spans in _runs(values.grid, regions, excludeRanges, options)
            for a, b in spans
        ]
    elif excludeRanges is not None:
        raise InputError(kind="option", context="excludeRanges")
    elif options.method == "blockBootstrap":
        bounds = [(a, b) for a, b in bounds if b - a >= options.blockSizeBins]
    if isinstance(statistic, _Window):
        for i, span in enumerate(bounds):
            local = statistic._local(*span)
            if local is not None:
                statistic = local
                bounds = [span]
                indices = (i,)
                break
        else:
            raise InputError(kind="region", context="window")
    else:
        if not bounds:
            raise EstimateError(kind="insufficient")
        indices = range(len(bounds))
    streams = [_stream(options.randomSeed, i) for i in indices]
    draws = _draws(x, bounds, options, rowGroups, donorBins, streams)
    return draws, options.drawCount, bounds, statistic


def iterNull(
    values,
    *,
    options=None,
    segments=None,
    rowGroups=None,
    donorBins=None,
    excludeRanges=None,
):
    # Segments are disjoint half-open bin ranges. Unselected positions stay fixed.
    return _input(values, options, segments, excludeRanges, rowGroups, donorBins)[0]


@dataclass(frozen=True)
class _Window:
    width: int
    start: int
    mean: bool

    def _local(self, left, right):
        if left <= self.start and self.start + self.width <= right:
            return replace(self, start=self.start - left)
        return None

    def __call__(self, x):
        from ._native import _floatingWindows, _integerWindows

        windowMat = np.atleast_2d(x)[:, self.start : self.start + self.width]
        if windowMat.shape[1] != self.width:
            raise InputError(kind="region", context="window")
        if windowMat.dtype.kind in "iu":
            if self.width == 1 and self.mean:
                return windowMat[:, 0].copy()
            if not windowMat.dtype.isnative:
                windowMat = windowMat.astype(windowMat.dtype.newbyteorder("="))
            return _integerWindows(windowMat, self.mean)
        dtype = np.float32 if windowMat.dtype.itemsize <= 4 else np.float64
        return _floatingWindows(np.asarray(windowMat, dtype=dtype), self.mean)


def windowMean(startBin, endBin):
    start = checkedInteger(startBin, "startBin")
    return _Window(checkedInteger(endBin, "endBin", start + 1) - start, start, True)


def windowSum(startBin, endBin):
    return replace(windowMean(startBin, endBin), mean=False)


def _nullBatches(grid, regions, excludeRanges, options, statistic, csrCount):
    size = grid.binSizeBP
    budget = 64 << 20 if csrCount else 0
    bytesPerBin = 16 * csrCount + 1
    bytesPerRun = 512
    window = statistic if isinstance(statistic, _Window) else None
    streamIndex = -1
    batch = []
    for chrom, origin, spans in _runs(grid, regions, excludeRanges, options):
        matched = False
        for start, end in spans:
            streamIndex += 1
            local = statistic
            if window is not None:
                local = window._local((start - origin) // size, (end - origin) // size)
                if local is None:
                    continue
                matched = True
            if batch:
                bins = (end - batch[0][1]) // size
                required = bins * bytesPerBin + (len(batch) + 1) * bytesPerRun
                if chrom != batch[0][0] or required > budget:
                    yield batch
                    batch = []
            batch.append((chrom, start, end, local, streamIndex))
            if (end - start) // size * bytesPerBin + bytesPerRun >= budget:
                yield batch
                batch = []
        if window is not None and not matched:
            raise InputError(kind="region", context="window")
    if batch:
        yield batch


def rowCorrelation(rowA=0, rowB=1):
    a = checkedInteger(rowA, "rowA")
    b = checkedInteger(rowB, "rowB")

    def correlation(x):
        from ._native import _floatingWindows

        x = np.atleast_2d(x)
        if max(a, b) >= len(x) or a == b:
            raise InputError(kind="identifiers", context="rowCorrelation")
        n = x.shape[1]
        if n < 2:
            raise EstimateError(kind="insufficient", context="rowCorrelation")
        centeredMat = np.empty((2, n))
        for rowVec, outVec in zip((x[a], x[b]), centeredMat):
            low, high = rowVec.min(), rowVec.max()
            if low == high:
                raise NumericalError(context="rowCorrelation")
            if rowVec.dtype.kind in "iu":
                rowVec = np.subtract(rowVec, low, dtype=np.uint64, casting="unsafe")
                scale = int(high) - int(low)
            else:
                scale = max(abs(low), abs(high))
            exponent = math.frexp(scale)[1]
            np.ldexp(rowVec, -exponent, out=outVec, dtype=np.float64)
            if x.dtype.kind == "f" and (low > 0 or high < 0):
                outVec -= outVec.min()
        centeredMat -= _floatingWindows(centeredMat, True)[:, None]
        productsVec = centeredMat[0] * centeredMat[1]
        cross = _floatingWindows(productsVec[None, :], False)[0]
        np.square(centeredMat, out=centeredMat)
        xx, yy = _floatingWindows(centeredMat, False)
        return np.clip(cross / math.sqrt(xx * yy), -1.0, 1.0)

    return correlation


def _scores(draws, statistic, count, spans):
    if not callable(statistic):
        raise InputError(kind="option", context="statistic")
    for i, drawMat in enumerate(draws):
        # keep neighboring bins in the same segment
        for j, (start, end) in enumerate(spans):
            value = np.asarray(statistic(drawMat[:, start:end]))
            if not value.size or value.dtype.kind not in "iuf":
                raise InputError(kind="array", context="statistic")
            if value.dtype.kind == "f" and not np.isfinite(value).all():
                raise NumericalError(context="statistic")
            if i == 0 and j == 0:
                scoresArr = np.empty(
                    (count, len(spans)) + value.shape, dtype=value.dtype
                )
            elif scoresArr.shape[2:] != value.shape or scoresArr.dtype != value.dtype:
                raise InputError(kind="array", context="statistic")
            scoresArr[i, j] = value
        del drawMat, value
    return scoresArr[:, 0] if len(spans) == 1 else scoresArr


def estimateNull(
    values,
    statistic,
    *,
    options=None,
    segments=None,
    rowGroups=None,
    donorBins=None,
    excludeRanges=None,
):
    draws, count, spans, local = _input(
        values, options, segments, excludeRanges, rowGroups, donorBins, statistic
    )
    scores = _scores(draws, local, count, spans)
    if isinstance(values, CountBlock):
        origin, size = int(values.startBP), values.grid.binSizeBP
        regions = tuple(
            (values.chromosome, origin + a * size, origin + b * size) for a, b in spans
        )
        return EmpiricalNull(scores, regions, values.sampleIDs)
    return EmpiricalNull(scores, tuple(spans) if segments is not None else ())
