from dataclasses import asdict, dataclass
import gzip
from importlib.resources import files
import json
import logging
from time import perf_counter

import numpy as np

from .checks import checkedInteger, checkedReal, checkCountValues
from .exceptions import (
    CountError,
    DependencyError,
    InputError,
    NumericalError,
    SourceError,
)
from .genomes import assemblyBlacklistRanges, assemblyChromosomeSizes

_defaultBinSizeBP = 150


# ===== HELPERS =====

# ----- Filters/masks for gaps, blacklists, etc. -----

def _lengthScaleExclusions(chromosomeSizes, excludeRanges):
    matches = [
        assembly
        for assembly, sizes in assemblyChromosomeSizes.items()
        if all(
            sizes.get(chromosome) == length # FFR: strict match, consider relaxing
            for chromosome, length in chromosomeSizes.items()
        )
    ]
    assembly = matches[0] if len(matches) == 1 else None
    if assembly is None and excludeRanges is None:
        raise InputError(kind="grid", context="assembly")

    exclusions = {}
    if assembly is not None:
        blacklist = assemblyBlacklistRanges.get(assembly, {})
        exclusions = {
            chromosome: list(blacklist.get(chromosome, ()))
            for chromosome in chromosomeSizes
        }

        resource = files("ccounts") / "data" / "gaps" / f"{assembly}.bed.gz"
        with resource.open("rb") as raw, gzip.open(raw, "rt") as handle:
            for line in handle:
                chromosome, start, end = line.split()
                if chromosome in chromosomeSizes:
                    exclusions[chromosome].append((int(start), int(end)))

    if excludeRanges is not None:
        for chromosome, intervals in excludeRanges.items():
            if chromosome not in chromosomeSizes:
                raise SourceError(kind="missing", context=chromosome)

            checked = []
            for start, end in intervals:
                start = checkedInteger(start, "exclusion startBP")
                end = checkedInteger(
                    end, "exclusion endBP", 1, chromosomeSizes[chromosome]
                )
                if start >= end or (checked and start < checked[-1][1]):
                    raise InputError(kind="region")
                checked.append((start, end))

            exclusions.setdefault(chromosome, []).extend(checked)

    merged = {}
    for chromosome, intervals in exclusions.items():
        combined = []
        for start, end in sorted(intervals):
            if combined and start <= combined[-1][1]:
                combined[-1] = (combined[-1][0], max(combined[-1][1], end))
            else:
                combined.append((start, end))

        if combined:
            merged[chromosome] = combined

    return assembly, merged


def _lengthScaleRequest(blockCount, binSizeBP, sampleIDs, options, regions):
    blockCount = checkedInteger(blockCount, "blockCount", 1)
    binSizeBP = checkedInteger(binSizeBP, "binSizeBP", 1)
    if options.binSizeBP is not None and options.binSizeBP != binSizeBP:
        raise InputError(kind="grid")
    if options.blockWidthBP < binSizeBP or (
        options.method == "music" and options.backgroundWindowBP < binSizeBP
    ):
        raise InputError(kind="grid")
    width = options.blockWidthBP - options.blockWidthBP % binSizeBP

    sampleIDs = tuple(sampleIDs)
    if (
        not sampleIDs
        or any(not isinstance(value, str) or not value for value in sampleIDs)
        or len(set(sampleIDs)) != len(sampleIDs)
    ):
        raise InputError(kind="identifiers")

    if regions is not None:
        if len(regions) != blockCount:
            raise InputError(kind="region")

        checked = []
        for chromosome, start, end in regions:
            start = checkedInteger(start, "startBP")
            end = checkedInteger(end, "endBP", 1)

            # fail
            if (
                not isinstance(chromosome, str)
                or not chromosome
                or start % binSizeBP
                or end - start not in (width, options.blockWidthBP)
            ):
                raise InputError(kind="region")
            checked.append([chromosome, start, start + width])

        regions = checked

    return blockCount, binSizeBP, sampleIDs, regions


def _lengthScaleCountBlock(block, sampleCount, binCount):
    raw = np.asarray(block)
    if raw.shape != (sampleCount, binCount):
        raise InputError(kind="array")
    checkCountValues(raw)
    if np.any(raw.sum(axis=1, dtype=np.float64) > 2**52):
        raise CountError()

    return np.ascontiguousarray(raw, dtype=np.int64)


# ----- Block-level stats -----


def _blockSupport(signal, windows, binSizeBP, options, functions, smoothingSignal=None):
    r"""Detect provisional peaks/enriched regions across filter widths for one block and sample.

    Returns ``(largest, intervalCounts, coverageCounts)`` where ``largest`` holds
    each bin's 1-based index of its widest accepted scale (0 if unsupported).
    """
    medianProfile, candidateRegions, findPeaks, poisson = functions
    nBins = len(signal)
    largest = np.zeros(nBins, dtype=np.intp)
    intervalCounts = np.zeros(len(windows), dtype=np.int64)
    coverageCounts = np.zeros(len(windows), dtype=np.int64)
    if signal.sum() == 0:
        return largest, intervalCounts, coverageCounts

    # smooth the mappability-corrected counts if provided
    filterSignal = signal if smoothingSignal is None else smoothingSignal
    if options.filterType == "median":
        # compress values to sorted ranks for the Fenwick median filter
        countValues, indices = np.unique(filterSignal, return_inverse=True)
        countValues = countValues.astype(float)
        indices = np.ascontiguousarray(indices, dtype=np.intp)
    else:
        positions = np.arange(nBins)

    # local background in each window <- sample mean in window
    means = np.empty(nBins)
    backgroundBins = max(1, round(options.backgroundWindowBP / binSizeBP))
    for start in range(0, nBins, backgroundBins):
        stop = min(nBins, start + backgroundBins)
        means[start:stop] = signal[start:stop].mean()

    # FFR: this should go to C/cython in a future release
    # Per-bin Poisson thresholds and prefix sums, lam is window mean
    thresholds = poisson.ppf(1 - options.significanceLevel, means)
    countsOPrefix = np.r_[np.int64(0), np.cumsum(signal)]
    if options.filterType == "mean":
        smoothingPrefix = (
            countsOPrefix
            if smoothingSignal is None
            else np.r_[np.int64(0), np.cumsum(smoothingSignal)]
        )
    backgroundPrefix = np.r_[0.0, np.cumsum(means)]

    # cache trimmed intervals across scales that share trough boundaries
    cache = {}

    for scale, width in enumerate(windows):
        if options.filterType == "median":
            smooth = medianProfile(indices, countValues, int(width))
        else:
            windowStarts = np.maximum(0, positions - width // 2)
            windowEnds = np.minimum(nBins, positions + width // 2 + 1)
            smooth = (smoothingPrefix[windowEnds] - smoothingPrefix[windowStarts]) / (
                windowEnds - windowStarts
            )

        # peaks in negated smoothed track define bounding valley regions around
        minima, _ = findPeaks(-smooth, plateau_size=True)
        boundaries = np.unique(np.r_[0, minima, nBins - 1]).astype(np.intp, copy=False)

        # test and trim candidates, overwriting largest so widest scale wins
        intervalCounts[scale], coverageCounts[scale] = candidateRegions(
            signal,
            filterSignal,
            smooth,
            boundaries,
            thresholds,
            countsOPrefix,
            backgroundPrefix,
            int(width),
            binSizeBP,
            options.smoothingRatio,
            options.pValueWindowBP,
            options.significanceLevel,
            cache,
            largest,
            scale + 1,
        )

    return largest, intervalCounts, coverageCounts


# ----- log-scale summaries and ijack CI -----


def _summaryValue(values, weights, summaryFunction):
    result = summaryFunction(values.copy(), weights=weights / weights.sum())
    if np.ndim(result) != 0:
        raise InputError(kind="scalar", context="summaryFunction")
    return checkedReal(result, "summaryFunction")


def _expScale(logPoint):
    if logPoint is None:
        return None
    with np.errstate(over="ignore"):
        scaleBP = float(np.exp(logPoint))
    if not np.isfinite(scaleBP):
        raise NumericalError()
    return scaleBP


def _histogramIJ(histograms, widths, summaryFunction):
    r"""Summarize MUSIC width histograms on the log scale and compute jackknife SE terms."""

    blockCount, sampleCount = histograms.shape[:2]
    supportedArr = histograms[:, :, 1:]
    blockBinMat = supportedArr.sum(axis=2)
    supportedBlockVec = np.count_nonzero(blockBinMat, axis=0)

    pooledMat = supportedArr.sum(axis=0)
    totalVec = pooledMat.sum(axis=1)
    definedVec = supportedBlockVec > 0
    logValueVec = np.zeros(sampleCount)
    logInfluenceMat = np.zeros((blockCount, sampleCount))
    logWidthVec = np.log(widths.astype(float))

    if summaryFunction is np.mean:
        logValueVec[definedVec] = (
            pooledMat[definedVec] @ logWidthVec
        ) / totalVec[definedVec]
        blockSumMat = supportedArr @ logWidthVec

        logInfluenceMat[:, definedVec] = (
            blockSumMat[:, definedVec]
            - blockBinMat[:, definedVec] * logValueVec[definedVec]
        ) / (totalVec[definedVec] / blockCount)

    else:
        # if not a sample mean, we use finite diffs for influence calc
        step = np.cbrt(np.finfo(float).eps)
        for sample in np.flatnonzero(definedVec):

            # sample weights := block-pooled bin counts per width
            weightVec = pooledMat[sample].astype(float)

            logValueVec[sample] = _summaryValue(logWidthVec, weightVec, summaryFunction)
            if supportedBlockVec[sample] < 2:
                continue

            # block influence := how much upweighting each block shifts the summary
            for block in range(blockCount):
                directionVec = supportedArr[block, sample] - weightVec / blockCount
                upper = _summaryValue(
                    logWidthVec, weightVec + step * directionVec, summaryFunction
                )
                lower = _summaryValue(
                    logWidthVec, weightVec - step * directionVec, summaryFunction
                )
                logInfluenceMat[block, sample] = (upper - lower) / (2 * step)

            # perturbation directions sum to zero: sum_b (h_b - h_bar) = 0
            # center finite diffs so block influences satisfy sum_b psi_b = 0
            logInfluenceMat[:, sample] -= logInfluenceMat[:, sample].mean()
            logInfluenceMat[:, sample] *= blockCount

        if not np.isfinite(logInfluenceMat).all():
            raise NumericalError()

    return logValueVec, logInfluenceMat, supportedBlockVec


def _evenDoBGrid(nBins, binSizeBP, scaleStartBP, scaleEndBP, scaleFactor):
    # 3*w filter fits in the block only when w <= nBins // 3
    maxBins = min(nBins // 3, scaleEndBP // binSizeBP)
    if maxBins % 2 == 1:
        maxBins -= 1

    # minBins >= 4 gives at least 2 bins per parity
    lowerBP = max(4 * binSizeBP, 0 if scaleStartBP is None else scaleStartBP)
    minBins = (lowerBP + binSizeBP - 1) // binSizeBP
    if minBins % 2 == 1:
        minBins += 1
    if minBins > maxBins:
        raise InputError(kind="grid")

    nominalCount = (
        int(np.floor(np.log(maxBins / minBins) / np.log(scaleFactor))) + 1
    )
    if nominalCount > 10000:
        raise InputError(kind="grid")

    nominalVec = minBins * scaleFactor ** np.arange(nominalCount)

    # round to even bin counts so even and odd windows have the same size
    widthBinVec = np.unique(np.rint(nominalVec / 2.0).astype(np.intp) * 2)
    widthBinVec = widthBinVec[(widthBinVec >= minBins) & (widthBinVec <= maxBins)]

    if not len(widthBinVec):
        raise InputError(kind="grid")

    return widthBinVec, widthBinVec * binSizeBP, lowerBP, maxBins * binSizeBP


def _trapezoidalLogWeights(logWidthVec):
    r"""Compute trapezoidal weights over sorted `log(widths)`."""
    if len(logWidthVec) == 1:
        return np.ones(1, dtype=float)
    dLogVec = np.empty_like(logWidthVec, dtype=float)
    # endpoints take half-intervals while interior nodes span (u[k+1] - u[k-1]) / 2
    dLogVec[0] = 0.5 * (logWidthVec[1] - logWidthVec[0])
    dLogVec[-1] = 0.5 * (logWidthVec[-1] - logWidthVec[-2])
    if len(logWidthVec) > 2:
        dLogVec[1:-1] = 0.5 * (logWidthVec[2:] - logWidthVec[:-2])
    return dLogVec


def _blockDoBVariance(valuesMat, widthBinVec):
    r"""Compute even/odd difference-of-boxcars variance for one block.
    """
    nSamples, nBins = valuesMat.shape
    evenMat = np.zeros((nSamples, nBins), dtype=float)
    oddMat = np.zeros((nSamples, nBins), dtype=float)
    evenMat[:, 0::2] = valuesMat[:, 0::2]
    oddMat[:, 1::2] = valuesMat[:, 1::2]

    pEvenMat = np.zeros((nSamples, nBins + 1), dtype=float)
    pOddMat = np.zeros((nSamples, nBins + 1), dtype=float)
    np.cumsum(evenMat, axis=1, out=pEvenMat[:, 1:])
    np.cumsum(oddMat, axis=1, out=pOddMat[:, 1:])

    varianceMat = np.empty((nSamples, len(widthBinVec)), dtype=float)

    for scaleIndex, width in enumerate(widthBinVec):
        # 1) slice bounds for all m = nBins - 3*w + 1 placements of the 3*w filter
        # each even width w holds half = w / 2 bins per parity
        w = int(width)
        half = 0.5 * w
        stop1 = nBins - 3 * w + 1
        stop2 = nBins - 2 * w + 1
        stop3 = nBins - w + 1

        # 2) sliding DoB filter mean on even and odd prefix sums separately
        yEvenMat = (
            1.5 * (pEvenMat[:, 2 * w : stop3] - pEvenMat[:, w : stop2])
            - 0.5 * (pEvenMat[:, 3 * w :] - pEvenMat[:, :stop1])
        ) / half
        yOddMat = (
            1.5 * (pOddMat[:, 2 * w : stop3] - pOddMat[:, w : stop2])
            - 0.5 * (pOddMat[:, 3 * w :] - pOddMat[:, :stop1])
        ) / half

        # 3) average yEven * yOdd across positions so independent bin noise cancels
        varianceMat[:, scaleIndex] = np.mean(yEvenMat * yOddMat, axis=1)

    return varianceMat


def _dobIJ(blockVarianceArr, widthsVec, dLogVec, summaryFunction):
    r"""Estimate log-scale length

    Parameters
    ----------
    blockVarianceArr : ndarray
        DoB scale variance ``blockVarianceArr[b, s, k]`` for block ``b``, sample ``s``, width ``k``.
    widthsVec : ndarray
        filter widths in bp (``widthsVec[k]``).
    dLogVec : ndarray
        trapezoidal spacing weights on ``logWidthVec[k] = log(widthsVec[k])``.
    summaryFunction : callable
        weighted summary function (default: weighted mean).

    Returns
    -------
    logValueVec : ndarray
        log-scale length estimate per sample (``logValueVec[s]``).
    logInfluenceMat : ndarray
        infinitesimal jackknife influence of block ``b`` on ``logValueVec[s]``,
        used to compute per-sample and multi-sample log-scale SEs and CIs.
    activeBlockVec : ndarray
    definedVec : ndarray
    """
    blockCount, sampleCount = blockVarianceArr.shape[:2]
    logWidthVec = np.log(widthsVec.astype(float))
    pooledMat = blockVarianceArr.mean(axis=0)
    definedVec = np.zeros(sampleCount, dtype=bool)
    activeBlockVec = np.zeros(sampleCount, dtype=np.intp)
    logValueVec = np.zeros(sampleCount, dtype=float)
    logInfluenceMat = np.zeros((blockCount, sampleCount), dtype=float)

    baseStep = np.cbrt(np.finfo(float).eps)
    for sample in range(sampleCount):
        pooledVec = pooledMat[sample]
        posMaskVec = pooledVec > 0.0
        if not np.any(posMaskVec):
            continue

        definedVec[sample] = True
        activeBlockVec[sample] = np.count_nonzero(
            np.any(blockVarianceArr[:, sample, posMaskVec] != 0.0, axis=1)
        )
        uPosVec = logWidthVec[posMaskVec]
        dPosVec = dLogVec[posMaskVec]
        wPosVec = pooledVec[posMaskVec] * dPosVec
        totalWeight = float(wPosVec.sum())

        if summaryFunction is np.mean:

            logPoint = float((wPosVec @ uPosVec) / totalWeight)
            logValueVec[sample] = logPoint

            # to compute each block's IJ term for the log-scale SE, differentiate sum(w_k * u_k) / sum(w_k)
            # with respect to block b weight: sum(V_{b,k} * dLog_k * (u_k - logPoint)) / totalWeight
            logInfluenceMat[:, sample] = (
                blockVarianceArr[:, sample, posMaskVec]
                @ (dPosVec * (uPosVec - logPoint))
            ) / totalWeight
        else:

            # must use finite diffs to get influence of each block if not using mean
            logValueVec[sample] = _summaryValue(uPosVec, wPosVec, summaryFunction)
            if activeBlockVec[sample] < 2:
                continue

            for block in range(blockCount):
                # direction from mean weight vector wPosVec, toward block b's weights
                dirVec = blockVarianceArr[block, sample, posMaskVec] * dPosVec - wPosVec

                maxRatio = float(np.max(np.abs(dirVec) / wPosVec))
                # cap step so wPosVec +/- step * dirVec stays >= (3/4) * wPosVec > 0
                step = min(baseStep, 0.25 / maxRatio) if maxRatio > 0.0 else baseStep

                # central diff gives block influence directly since wPosVec is a mean
                upper = _summaryValue(
                    uPosVec, wPosVec + step * dirVec, summaryFunction
                )
                lower = _summaryValue(
                    uPosVec, wPosVec - step * dirVec, summaryFunction
                )
                logInfluenceMat[block, sample] = (upper - lower) / (2.0 * step)

            # for finite diffs, we manually center influences so they sum to zero
            logInfluenceMat[:, sample] -= logInfluenceMat[:, sample].mean()

        if not np.isfinite(logInfluenceMat[:, sample]).all():
            raise NumericalError()

    return logValueVec, logInfluenceMat, activeBlockVec, definedVec


def _intervalFields(logPoint, logInfluenceVec, supportedBlocks, criticalValue):
    r"""Collate confidence interval properties from a log-scale estimate.

    Computes ``logSE = ||psi / B||_2`` and ``exp(logPoint +/- z * logSE)`` when
    ``logPoint`` is defined and at least two blocks contribute.
    """
    result = dict(
        logSE=None,
        CILowerBP=None,
        CIUpperBP=None,
        blockInfluenceLog=None,
    )

    if logPoint is None:
        result["CIStatus"] = "noSupport"
    elif supportedBlocks < 2:
        result["CIStatus"] = "insufficientBlocks"
    else:
        logSE = float(np.linalg.norm(logInfluenceVec / len(logInfluenceVec)))
        with np.errstate(over="ignore"):
            lower = float(np.exp(logPoint - criticalValue * logSE))
            upper = float(np.exp(logPoint + criticalValue * logSE))
        if not all(np.isfinite(value) for value in (logSE, lower, upper)):
            raise NumericalError()

        result["CIStatus"] = "ok"
        result["logSE"] = logSE
        result["blockInfluenceLog"] = logInfluenceVec.tolist()
        result["CILowerBP"], result["CIUpperBP"] = lower, upper

    return result


# core length-scale estimation


def _estimateLengthScale(
    blocks,
    blockCount,
    binSizeBP,
    sampleIDs,
    options,
    regions=None,
    sourceInfo=None,
    sampling=None,
    smoothingCounts=None,
    summaryFunction=np.mean,
):
    started = perf_counter()
    if not callable(summaryFunction):
        raise InputError(kind="option", context="summaryFunction")

    try:
        import scipy
        from scipy.stats import norm
    except ImportError as error:
        raise DependencyError() from error
    from . import __version__

    blockCount, binSizeBP, sampleIDs, regions = _lengthScaleRequest(
        blockCount, binSizeBP, sampleIDs, options, regions
    )

    nSamples = len(sampleIDs)
    nBins = options.blockWidthBP // binSizeBP
    blockWidth = nBins * binSizeBP
    criticalValue = float(norm.isf((1 - options.confidenceLevel) / 2))

    if options.method == "dob":
        if smoothingCounts is not None:
            raise InputError(kind="option", context="smoothingCounts")

        widthBinVec, widths, scaleStart, scaleEnd = _evenDoBGrid(
            nBins,
            binSizeBP,
            options.scaleStartBP,
            options.scaleEndBP,
            options.scaleFactor,
        )
        logWidthVec = np.log(widths.astype(float))
        dLogVec = _trapezoidalLogWeights(logWidthVec)

        settings = dict(
            asdict(options),
            summaryFunction="mean" if summaryFunction is np.mean else "custom",
            CIMethod="IJLogNormal",
            binSizeBP=binSizeBP,
            blockWidthBP=blockWidth,
            scaleStartBP=scaleStart,
            scaleEndBP=scaleEnd,
            sampledBlockCount=blockCount,
            sampleIDs=list(sampleIDs),
            regions=regions,
            filterWidthsBP=widths.tolist(),
            sourceInfo=sourceInfo,
            softwareVersions=dict(
                ccounts=__version__, numpy=np.__version__, scipy=scipy.__version__
            ),
        )
        if sampling is not None:
            settings["sampling"] = sampling

        logging.getLogger("ccounts.lengthScale").info(
            "Length-scale configuration %s",
            json.dumps(settings, allow_nan=False, sort_keys=True),
        )

        blockVarianceArr = np.empty((blockCount, nSamples, len(widths)), dtype=float)
        totals = [0] * nSamples
        processed = 0
        detectorSeconds = 0.0

        for blockIndex, block in enumerate(blocks):
            if blockIndex >= blockCount:
                raise InputError(kind="array")

            valuesMat = _lengthScaleCountBlock(block, nSamples, nBins)
            stamp = perf_counter()
            blockVarianceArr[blockIndex] = _blockDoBVariance(valuesMat, widthBinVec)
            detectorSeconds += perf_counter() - stamp

            blockTotals = valuesMat.sum(axis=1)
            for sample in range(nSamples):
                totals[sample] += int(blockTotals[sample])
            processed += 1

        if processed != blockCount:
            raise InputError(kind="array")

        pooledMat = blockVarianceArr.mean(axis=0)
        logSummaryVec, logInfluenceMat, supportedBlockVec, definedVec = _dobIJ(
            blockVarianceArr, widths, dLogVec, summaryFunction
        )
        emptyStatus = "noPositiveVariance"

        sampleResults = []
        for sample, sampleID in enumerate(sampleIDs):
            pooledVec = pooledMat[sample]
            posMaskVec = pooledVec > 0.0
            meanCount = float(totals[sample] / (blockCount * nBins))
            # t_b = sum_k dLog_k * V_{b,k} gives mean(t) / (sd(t) / sqrt(B)) ~ t(B - 1) under zero spatial signal
            blockTotalVec = blockVarianceArr[:, sample, :] @ dLogVec
            totalVariance = float(blockTotalVec.mean())
            totalVarianceSE = (
                float(blockTotalVec.std(ddof=1) / np.sqrt(blockCount))
                if blockCount >= 2
                else 0.0
            )
            signalZScore = (
                float(totalVariance / totalVarianceSE) if totalVarianceSE > 0.0 else 0.0
            )

            logPoint = float(logSummaryVec[sample]) if definedVec[sample] else None
            scaleBP = _expScale(logPoint)
            if definedVec[sample]:
                posWeightVec = np.where(posMaskVec, pooledVec * dLogVec, 0.0)
                totalPosWeight = float(posWeightVec.sum())
                probVec = posWeightVec / totalPosWeight
                meanLog = float(probVec @ logWidthVec)
                logSD = float(
                    np.sqrt(max(float(probVec @ np.square(logWidthVec - meanLog)), 0.0))
                )
                cdfVec = np.cumsum(probVec)
                qIndices = np.clip(
                    np.searchsorted(cdfVec, (0.25, 0.50, 0.75, 0.90), side="left"),
                    0,
                    len(widths) - 1,
                )
                q25BP, q50BP, q75BP, q90BP = (float(widths[idx]) for idx in qIndices)
                peakWidthBP = float(widths[int(np.argmax(pooledVec))])
                # excessCV2 = (sum_{k in P} dLog_k * V_k) / meanCount^2 is spatial variance/mean^2, invariant to scaling counts by D
                excessCV2 = float(totalPosWeight / max(meanCount * meanCount, 1e-18))
            else:
                logSD = None
                q25BP = q50BP = q75BP = q90BP = None
                peakWidthBP = None
                excessCV2 = 0.0

            result = dict(
                sampleID=sampleID,
                scaleBP=scaleBP,
                logScale=logPoint,
                status="estimated" if definedVec[sample] else emptyStatus,
                totalEvents=totals[sample],
                analyzedBP=blockCount * blockWidth,
                meanEventsPerBin=meanCount,
                positiveScaleCount=int(np.count_nonzero(posMaskVec)),
                activeBlockCount=int(supportedBlockVec[sample]),
                logSD=logSD,
                q25BP=q25BP,
                q50BP=q50BP,
                q75BP=q75BP,
                q90BP=q90BP,
                peakWidthBP=peakWidthBP,
                excessCV2=excessCV2,
                signalZScore=signalZScore,
                varianceByScale=pooledVec.tolist(),
                lowerGridLimited=bool(
                    logPoint is not None
                    and np.isclose(logPoint, logWidthVec[0], rtol=1e-12, atol=1e-12)
                ),
                upperGridLimited=bool(
                    logPoint is not None
                    and np.isclose(logPoint, logWidthVec[-1], rtol=1e-12, atol=1e-12)
                ),
            )
            result.update(
                _intervalFields(
                    logPoint,
                    logInfluenceMat[:, sample],
                    supportedBlockVec[sample],
                    criticalValue,
                )
            )
            sampleResults.append(result)
    else:
        # FWHM - full width at half max for peaks - fast heuristic just finds local extrema
        # https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html
        from scipy.signal import find_peaks
        from scipy.stats import poisson
        from . import _native

        if smoothingCounts is not None:
            smoothingCounts = np.asarray(smoothingCounts)

        scaleStart = max(
            3 * binSizeBP,
            0 if options.scaleStartBP is None else options.scaleStartBP,
        )

        maximumWidth = min(options.scaleEndBP, blockWidth)
        if scaleStart > maximumWidth:
            raise InputError()

        # width_k = width_0 * (scaleFactor)^k
        nominalCount = (
            int(
                np.floor(
                    np.log(maximumWidth / scaleStart) / np.log(options.scaleFactor)
                )
            )
            + 1
        )

        if nominalCount > 10000:
            raise InputError(kind="grid")
        else:
            nominal = scaleStart * options.scaleFactor ** np.arange(nominalCount)

        # round to odd bin counts for the filter
        windows = np.unique(np.rint(nominal / binSizeBP).astype(np.intp) | 1)
        widths = windows * binSizeBP
        retained = (widths >= scaleStart) & (widths <= maximumWidth)
        windows, widths = windows[retained], widths[retained]

        if not len(windows):
            raise InputError(kind="grid")

        logWidthVec = np.log(widths.astype(float))

        settings = dict(
            asdict(options),
            summaryFunction="mean" if summaryFunction is np.mean else "custom",
            CIMethod="IJLogNormal",
            binSizeBP=binSizeBP,
            blockWidthBP=blockWidth,
            scaleStartBP=scaleStart,
            sampledBlockCount=blockCount,
            sampleIDs=list(sampleIDs),
            regions=regions,
            filterWidthsBP=widths.tolist(),
            sourceInfo=sourceInfo,
            softwareVersions=dict(
                ccounts=__version__, numpy=np.__version__, scipy=scipy.__version__
            ),
        )

        if sampling is not None:
            settings["sampling"] = sampling
        if smoothingCounts is not None:
            settings["smoothingCountsProvided"] = True

        logging.getLogger("ccounts.lengthScale").info(
            "Length-scale configuration %s",
            json.dumps(settings, allow_nan=False, sort_keys=True),
        )

        histograms = np.zeros((blockCount, nSamples, len(widths) + 1), dtype=np.int64)
        intervals = np.zeros((nSamples, len(widths)), dtype=np.int64)
        coverage = np.zeros_like(intervals)
        totals = [0] * nSamples
        profiles = [[] for _ in sampleIDs]
        processed = 0

        functions = (
            _native.musicMedianProfile,
            _native.musicCandidateRegions,
            find_peaks,
            poisson,
        )
        detectorSeconds = 0.0

        for blockIndex, block in enumerate(blocks):
            if blockIndex >= blockCount:
                raise InputError(kind="array")

            values = _lengthScaleCountBlock(block, nSamples, nBins)
            smoothingValues = (
                None
                if smoothingCounts is None
                else _lengthScaleCountBlock(
                    smoothingCounts[blockIndex], nSamples, nBins
                )
            )

            stamp = perf_counter()
            for sample, signal in enumerate(values):
                largest, intervalCounts, coverageCounts = _blockSupport(
                    signal,
                    windows,
                    binSizeBP,
                    options,
                    functions,
                    None if smoothingValues is None else smoothingValues[sample],
                )

                # record distribution of widths in each block
                histograms[blockIndex, sample] = np.bincount(
                    largest, minlength=len(widths) + 1
                )
                intervals[sample] += intervalCounts
                coverage[sample] += coverageCounts
                totals[sample] += int(signal.sum())
                if options.returnProfiles:
                    profiles[sample].append(np.r_[0, widths][largest].tolist())

            detectorSeconds += perf_counter() - stamp
            processed += 1

        if processed != blockCount:
            raise InputError(kind="array")

        summed = histograms.sum(axis=0)
        logSummaryVec, logInfluenceMat, supportedBlockVec = _histogramIJ(
            histograms, widths, summaryFunction
        )
        definedVec = supportedBlockVec > 0
        emptyStatus = "noSignificantSSERs"

        sampleResults = []
        for sample, sampleID in enumerate(sampleIDs):
            histogram = summed[sample]
            supported = int(histogram[1:].sum())
            logPoint = float(logSummaryVec[sample]) if definedVec[sample] else None
            scaleBP = _expScale(logPoint)

            result = dict(
                sampleID=sampleID,
                scaleBP=scaleBP,
                logScale=logPoint,
                status="estimated" if definedVec[sample] else emptyStatus,
                totalEvents=totals[sample],
                analyzedBP=blockCount * blockWidth,
                coveredBP=supported * binSizeBP,
                coveredFraction=supported / (blockCount * nBins),
                supportedBinCount=supported,
                supportedBlockCount=int(supportedBlockVec[sample]),
                histogramCounts=histogram.tolist(),
                blockHistogramCounts=histograms[:, sample].tolist(),
                SSERCountByScale=intervals[sample].tolist(),
                SSERCoverageBPByScale=(coverage[sample] * binSizeBP).tolist(),
                lowerGridLimited=bool(
                    logPoint is not None
                    and np.isclose(logPoint, logWidthVec[0], rtol=1e-12, atol=1e-12)
                ),
                upperGridLimited=bool(
                    logPoint is not None
                    and np.isclose(logPoint, logWidthVec[-1], rtol=1e-12, atol=1e-12)
                ),
                upperGridFraction=float(histogram[-1] / supported) if supported else 0.0,
            )
            result.update(
                _intervalFields(
                    logPoint,
                    logInfluenceMat[:, sample],
                    supportedBlockVec[sample],
                    criticalValue,
                )
            )

            if options.returnProfiles:
                result["largestSupportBP"] = profiles[sample]
            sampleResults.append(result)

    selectedVec = np.flatnonzero(definedVec)
    logPoint = None
    aggregateInfluenceVec = np.zeros(blockCount)
    aggregateSupport = (
        int(supportedBlockVec[selectedVec].min()) if len(selectedVec) else 0
    )

    if len(selectedVec) == 1:
        sample = int(selectedVec[0])
        logPoint = float(logSummaryVec[sample])
        aggregateInfluenceVec = logInfluenceMat[:, sample]
    elif len(selectedVec) > 1:
        logValuesVec = logSummaryVec[selectedVec]
        if summaryFunction is np.mean:
            logPoint = float(logValuesVec.mean())
            # shared genomic blocks preserve covariance between samples on the log scale
            aggregateInfluenceVec = logInfluenceMat[:, selectedVec].mean(axis=1)
        else:
            weightVec = np.ones(len(selectedVec))
            logPoint = _summaryValue(logValuesVec, weightVec, summaryFunction)

            if aggregateSupport >= 2:
                # chain-rule IJ through custom cross-sample summary: psi_agg = logInfluenceMat[:, S] @ grad
                gradientVec = np.empty(len(selectedVec))
                for sample in range(len(selectedVec)):
                    step = np.cbrt(np.finfo(float).eps) * max(
                        abs(logValuesVec[sample]), 1
                    )
                    upperVec = logValuesVec.copy()
                    lowerVec = logValuesVec.copy()
                    upperVec[sample] += step
                    lowerVec[sample] -= step
                    gradientVec[sample] = (
                        _summaryValue(upperVec, weightVec, summaryFunction)
                        - _summaryValue(lowerVec, weightVec, summaryFunction)
                    ) / (2 * step)

                aggregateInfluenceVec = logInfluenceMat[:, selectedVec] @ gradientVec
                aggregateInfluenceVec -= aggregateInfluenceVec.mean()

    scaleBP = _expScale(logPoint)
    result = dict(
        scaleBP=scaleBP,
        logScale=logPoint,
        status="estimated" if logPoint is not None else emptyStatus,
        sampleCount=nSamples,
        definedSampleCount=len(selectedVec),
        pointDefinedSampleIDs=[sampleIDs[index] for index in selectedVec],
        sampleResults=sampleResults,
        settings=settings,
        lowerGridLimited=bool(
            logPoint is not None
            and np.isclose(logPoint, logWidthVec[0], rtol=1e-12, atol=1e-12)
        ),
        upperGridLimited=bool(
            logPoint is not None
            and np.isclose(logPoint, logWidthVec[-1], rtol=1e-12, atol=1e-12)
        ),
        detectorSeconds=detectorSeconds,
        runtimeSeconds=perf_counter() - started,
    )
    result.update(
        _intervalFields(
            logPoint, aggregateInfluenceVec, aggregateSupport, criticalValue
        )
    )

    return result


def _musicCorrectMappabilityCounts(counts, donorBins, binSizeBP, *, windowBP=2000):
    r"""Borrow from proximal bins to correct mappability-affected counts

    References
    ----------
    Harmanci, Rozowsky and Gerstein (2014), MUSIC.
    https://doi.org/10.1186/s13059-014-0474-3
    """
    from . import _native

    values = np.asarray(counts)
    donors = np.asarray(donorBins)
    if (
        values.ndim != 3
        or min(values.shape) < 1
        or donors.shape != values.shape
        or donors.dtype != np.dtype(bool)
    ):
        raise InputError(kind="array")

    binSizeBP = checkedInteger(binSizeBP, "binSizeBP", 1)
    windowBP = checkedInteger(windowBP, "windowBP", 1)
    checkCountValues(values)
    if np.any(values.sum(axis=2, dtype=np.float64) > 2**52):
        raise CountError()

    result = values.copy() if values.dtype.kind in "iu" else values.astype(np.int64)
    radius = min(windowBP // (2 * binSizeBP), values.shape[2] - 1)
    if radius == 0:
        return result

    for block in range(values.shape[0]):
        for sample in range(values.shape[1]):
            signal = np.ascontiguousarray(values[block, sample], dtype=np.int64)
            eligible = donors[block, sample]

            if radius == len(signal) - 1:
                # every bin uses the same donors, so find their middle count once
                selected = signal[eligible]
                if len(selected):
                    median = np.partition(selected, len(selected) // 2)[
                        len(selected) // 2
                    ]
                    result[block, sample] = np.maximum(signal, median)
                continue

            result[block, sample] = _native.musicCorrectMappabilityCounts(
                signal, np.ascontiguousarray(eligible, dtype=np.uint8), radius
            )

    return result


# public API


@dataclass(frozen=True)
class LengthScaleOptions:
    r"""Settings for epigenomic length scale estimation.

    Attributes
    ----------
    method : str
        Length-scale estimator method: either `"dob"` (default) or `"music"`.
    binSizeBP : int or None
        Bin size in bp used for length scale estimation. This parameter only controls
        bin sizes for length scale estimation and not necessarily the Reader's.
        `None` uses 150 bp when every selected source holds reads
        or fragments (BAM, FRAGMENTS), and the Reader's bin size when a source
        holds binned counts (H5AD, BEDGRAPH).
    blockCount : int
        Maximum number of genomic blocks sampled by the Reader. Ignored if specific regions are given.
    blockWidthBP : int
        Genomic block width in bp, rounded down to a whole number of bins.
    scaleStartBP : int or None
        Smallest nominal filter width in bp (`>= 4` bins for `"dob"`, `>= 3` bins
        for `"music"`). `None` uses the method minimum.
    scaleEndBP : int or None
        Nominal upper filter width in bp, capped at `blockWidthBP // 3` for `"dob"`
        and `blockWidthBP` for `"music"`. `None` uses the method cap.
    scaleFactor : float
        Defines the increment in filter width size. Multiplies the previous width.
    smoothingRatio : float
        MUSIC only (`method="music"`). Reject a candidate if the unsmoothed peak
        in its surrounding filter window is more than this many times the smoothed peak.
    significanceLevel : float
        MUSIC only (`method="music"`). Tail probability used for Poisson trimming
        and the final binomial test.
    pValueWindowBP : int
        MUSIC only (`method="music"`). Reference width in bp for downscaling counts
        in longer candidates.
    backgroundWindowBP : int
        MUSIC only (`method="music"`). Window width in bp for computing the mean
        null or local background count.
    confidenceLevel : float
        Nominal confidence level for log-scale IJ normal intervals.
    randomSeed : int
        Seed for genomic block sampling.
    returnProfiles : bool
        MUSIC only (`method="music"`). Include the largest accepted filter width
        for each sample, block, and bin, with zero for unsupported bins.
    filterType : str
        MUSIC only (`method="music"`). Smoothing filter (`"median"` or `"mean"`).
    """

    method: str = "dob"
    binSizeBP: int | None = None
    blockCount: int = 1024
    blockWidthBP: int = 500000

    scaleStartBP: int | None = 500
    scaleEndBP: int | None = None
    scaleFactor: float = 1.25

    smoothingRatio: float = 4.0
    significanceLevel: float = 0.05
    pValueWindowBP: int = 2500
    backgroundWindowBP: int | None = None

    confidenceLevel: float = 0.95
    randomSeed: int = 42
    returnProfiles: bool = False
    filterType: str = "median"

    def __post_init__(self):
        # check fields after construction
        if type(self.method) is not str or self.method not in ("dob", "music"):
            raise InputError(kind="option", context="method")

        for name in (
            "blockCount",
            "blockWidthBP",
            "pValueWindowBP",
        ):
            object.__setattr__(self, name, checkedInteger(getattr(self, name), name, 1))

        object.__setattr__(
            self,
            "scaleEndBP",
            self.blockWidthBP
            if self.scaleEndBP is None
            else checkedInteger(self.scaleEndBP, "scaleEndBP", 1),
        )

        object.__setattr__(
            self,
            "backgroundWindowBP",
            (
                min(5_000_000, max(50_000, self.blockWidthBP // 10))
                if self.backgroundWindowBP is None
                else checkedInteger(self.backgroundWindowBP, "backgroundWindowBP", 1)
            ),
        )

        for name in ("binSizeBP", "scaleStartBP"):
            if getattr(self, name) is not None:
                object.__setattr__(
                    self, name, checkedInteger(getattr(self, name), name, 1)
                )

        object.__setattr__(
            self,
            "randomSeed",
            checkedInteger(self.randomSeed, "randomSeed", 0, 2**64 - 1),
        )

        for name in (
            "scaleFactor",
            "smoothingRatio",
            "significanceLevel",
            "confidenceLevel",
        ):
            object.__setattr__(self, name, checkedReal(getattr(self, name), name))

        if self.scaleFactor <= 1 or self.smoothingRatio < 1:
            raise InputError()
        if not 0 < self.significanceLevel < 1 or not 0 < self.confidenceLevel < 1:
            raise InputError()
        if self.scaleStartBP is not None and self.scaleStartBP > self.scaleEndBP:
            raise InputError()
        if self.binSizeBP is not None and (
            self.blockWidthBP < self.binSizeBP
            or (self.method == "music" and self.backgroundWindowBP < self.binSizeBP)
        ):
            raise InputError(kind="grid")

        if type(self.returnProfiles) is not bool:
            raise InputError(kind="option", context="returnProfiles")
        if type(self.filterType) is not str or self.filterType not in (
            "median",
            "mean",
        ):
            raise InputError(kind="option", context="filterType")


def estimateLengthScaleCounts(
    counts,
    binSizeBP,
    *,
    sampleIDs=None,
    options=None,
    regions=None,
    smoothingCounts=None,
    summaryFunction=np.mean,
):
    r"""Estimate length scale from block counts"""

    values = np.asarray(counts)
    if values.ndim != 3 or min(values.shape) < 1:
        raise InputError(kind="array")

    options = LengthScaleOptions() if options is None else options
    sampleIDs = (
        tuple(str(index) for index in range(values.shape[1]))
        if sampleIDs is None
        else tuple(sampleIDs)
    )

    return _estimateLengthScale(
        iter(values),
        values.shape[0],
        binSizeBP,
        sampleIDs,
        options,
        regions=regions,
        smoothingCounts=smoothingCounts,
        summaryFunction=summaryFunction,
    )
