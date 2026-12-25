import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from itertools import combinations
import struct
import threading
from types import MappingProxyType

import numpy as np
import pysam
import pytest

import ccounts as cc
from ccounts import covariateCache, covariates
from ccounts._covariates import _intervalPrefix

_TWO_BIT_CODE = {"T": 0, "C": 1, "A": 2, "G": 3}


def _findRuns(mask):
    starts = []
    sizes = []
    index = 0
    length = len(mask)
    while index < length:
        if mask[index]:
            start = index
            while index < length and mask[index]:
                index += 1
            starts.append(start)
            sizes.append(index - start)
        else:
            index += 1
    return starts, sizes


def _writeTwoBit(path, sequences, *, version=0, byteOrder="<"):
    # pack test sequences into UCSC 2bit version 0 or 1 format
    entries = []
    records = []
    indexSize = 16
    for name, seq in sequences.items():
        nameBytes = name.encode("ascii")
        indexSize += 1 + len(nameBytes) + (4 if version == 0 else 8)

    offset = indexSize
    for name, seq in sequences.items():
        nameBytes = name.encode("ascii")
        entries.append((nameBytes, offset))

        upper = seq.upper()
        nStarts, nSizes = _findRuns([ch not in _TWO_BIT_CODE for ch in upper])
        maskStarts, maskSizes = _findRuns([ch in "acgt" for ch in seq])

        dnaSize = len(seq)
        packed = bytearray((dnaSize + 3) // 4)
        for pos, ch in enumerate(upper):
            code = _TWO_BIT_CODE.get(ch, 0)
            packed[pos >> 2] |= code << (6 - 2 * (pos & 3))

        parts = [
            struct.pack(f"{byteOrder}2I", dnaSize, len(nStarts)),
            struct.pack(f"{byteOrder}{len(nStarts)}I", *nStarts) if nStarts else b"",
            struct.pack(f"{byteOrder}{len(nSizes)}I", *nSizes) if nSizes else b"",
            struct.pack(f"{byteOrder}I", len(maskStarts)),
            (
                struct.pack(f"{byteOrder}{len(maskStarts)}I", *maskStarts)
                if maskStarts
                else b""
            ),
            (
                struct.pack(f"{byteOrder}{len(maskSizes)}I", *maskSizes)
                if maskSizes
                else b""
            ),
            struct.pack(f"{byteOrder}I", 0),
            bytes(packed),
        ]
        record = b"".join(parts)
        records.append(record)
        offset += len(record)

    header = struct.pack(f"{byteOrder}4I", 0x1A412743, version, len(entries), 0)
    offsetFmt = f"{byteOrder}I" if version == 0 else f"{byteOrder}Q"
    indexParts = [
        struct.pack("B", len(nameBytes)) + nameBytes + struct.pack(offsetFmt, recOffset)
        for nameBytes, recOffset in entries
    ]
    path.write_bytes(header + b"".join(indexParts) + b"".join(records))
    return path


def _writeFasta(path, sequences, lineWidth=60):
    lines = []
    for name, seq in sequences.items():
        lines.append(f">{name}\n")
        for pos in range(0, len(seq), lineWidth):
            lines.append(seq[pos : pos + lineWidth] + "\n")
    path.write_text("".join(lines), encoding="ascii")
    return path


def _writeMappabilityNpz(path, runLengthsByChrom):
    arrays = {
        chrom: np.ascontiguousarray(
            np.asarray(runs, dtype="<u4").view(np.uint8).reshape(-1, 4).T
        )
        for chrom, runs in runLengthsByChrom.items()
    }
    np.savez(path, **arrays)
    return path


def _bruteSequence(seq, starts, ends, bases, denominator, mode, flankBP):
    seqLen = len(seq)
    upper = seq.upper()
    target = set(bases.upper())
    validSet = {"A", "C", "G", "T"}
    startsArr = np.asarray(starts, dtype=np.int64)
    endsArr = np.asarray(ends, dtype=np.int64)
    startsArr, endsArr = np.broadcast_arrays(startsArr, endsArr)
    outDType = np.int64 if mode == "count" else np.float64
    out = np.empty(startsArr.shape, dtype=outDType)
    for idx in np.ndindex(startsArr.shape):
        low = max(0, int(startsArr[idx]) - flankBP)
        high = min(seqLen, int(endsArr[idx]) + flankBP)
        window = upper[low:high]
        matched = sum(ch in target for ch in window)
        if mode == "count":
            out[idx] = matched
        else:
            denom = sum(ch in validSet for ch in window) if denominator == "valid" else (high - low)
            out[idx] = matched / denom if denom > 0 else np.nan
    return out if startsArr.ndim else out[()]


def _bruteTrack(intervals, chromLength, starts, ends, stat, fill, flankBP):
    # compute exact per-base reference values for continuous tracks
    baseVal = np.full(chromLength, np.nan, dtype=np.float64)
    covered = np.zeros(chromLength, dtype=bool)
    invalid = np.zeros(chromLength, dtype=bool)
    for start, end, value in intervals:
        low = max(0, start)
        high = min(chromLength, end)
        if high <= low:
            continue
        if not np.isfinite(value):
            invalid[low:high] = True
        else:
            baseVal[low:high] = value
            covered[low:high] = True

    startsArr, endsArr = np.broadcast_arrays(
        np.asarray(starts, dtype=np.int64), np.asarray(ends, dtype=np.int64)
    )
    if stat == "moments":
        wSum = np.empty(startsArr.shape, dtype=np.float64)
        wSumSq = np.empty(startsArr.shape, dtype=np.float64)
        covBP = np.empty(startsArr.shape, dtype=np.int64)
        invMask = np.empty(startsArr.shape, dtype=bool)
        for idx in np.ndindex(startsArr.shape):
            low = max(0, int(startsArr[idx]) - flankBP)
            high = min(chromLength, int(endsArr[idx]) + flankBP)
            mask = covered[low:high]
            vals = baseVal[low:high][mask]
            wSum[idx] = vals.sum()
            wSumSq[idx] = np.square(vals).sum()
            covBP[idx] = int(mask.sum())
            invMask[idx] = bool(invalid[low:high].any())
        if not startsArr.ndim:
            return cc.IntervalMoments(wSum[()], wSumSq[()], covBP[()], invMask[()])
        return cc.IntervalMoments(wSum, wSumSq, covBP, invMask)

    out = np.empty(startsArr.shape, dtype=np.float64)
    for idx in np.ndindex(startsArr.shape):
        low = max(0, int(startsArr[idx]) - flankBP)
        high = min(chromLength, int(endsArr[idx]) + flankBP)
        width = high - low
        mask = covered[low:high]
        if stat == "coveredFraction":
            out[idx] = mask.sum() / width
            continue
        if invalid[low:high].any():
            out[idx] = np.nan
            continue
        if fill is not None:
            vals = np.where(mask, baseVal[low:high], fill)
        elif not mask.any():
            out[idx] = np.nan
            continue
        else:
            vals = baseVal[low:high][mask]
        if stat == "mean":
            out[idx] = vals.mean()
        elif stat == "var":
            out[idx] = vals.var()
        else:
            out[idx] = vals.std()
    return out if startsArr.ndim else out[()]


def testMappabilityIntervals():
    resourceDir = files("ccounts") / "mappability"
    bundledAssemblies = ("hg38", "mm10")
    for assembly in bundledAssemblies:
        assert (resourceDir / f"{assembly}.k50.npz").is_file()

    for assembly, sizes in cc.assemblyChromosomeSizes.items():
        resourceFile = resourceDir / f"{assembly}.k50.npz"
        if assembly not in bundledAssemblies and not resourceFile.is_file():
            continue
        chromosome = next(iter(sizes))
        length = sizes[chromosome]
        cov = cc.GenomicCovariates(assembly, allowDownload=False)
        subset = cc.GenomicCovariates(
            assembly, chromosomeSizes={chromosome: length}, allowDownload=False
        )
        assert subset.chromosomeSizes == {chromosome: length}
        with resourceFile.open("rb") as source:
            with np.load(source, allow_pickle=False) as archive:
                runLengths = (
                    np.ascontiguousarray(archive[chromosome].T).view("<u4").reshape(-1)
                )
        runEnds = np.cumsum(runLengths, dtype=np.int64)
        adjacentStart = min(length - 4, max(0, int(runEnds[0]) - 1))
        starts = np.array(
            [
                0,
                0,
                1,
                17,
                49,
                50,
                51,
                100,
                *range(adjacentStart, adjacentStart + 4),
                length // 2,
                length - 51,
                length - 50,
                length - 1,
            ]
        )
        ends = starts + np.array(
            [1, 50, 1, 97, 1, 50, 101, 300, 1, 1, 1, 1, 250, 50, 50, 1]
        )
        expected = {
            key: []
            for key in ("multiRead", "meanMultiRead", "singleRead", "uniqueStart")
        }
        for start, end in zip(starts, ends):
            left = max(0, start - 49)
            positions = np.arange(left, end)
            flags = (np.searchsorted(runEnds, positions, side="right") & 1).astype(
                np.int64
            )
            coverage = np.convolve(flags, np.ones(50, dtype=np.int64))[
                start - left : end - left
            ]
            width = end - start
            expected["multiRead"].append(int(flags.sum()) / (width + 49))
            expected["meanMultiRead"].append(int(coverage.sum()) / (50 * width))
            expected["singleRead"].append(int((coverage > 0).sum()) / width)
            expected["uniqueStart"].append(int(flags[start - left :].sum()) / width)
        for measure, values in expected.items():
            np.testing.assert_array_equal(
                cov.mappability(chromosome, starts, ends, measure=measure), values
            )
            np.testing.assert_array_equal(
                subset.mappability(chromosome, starts, ends, measure=measure), values
            )
            matrixStarts = starts.reshape(2, -1)
            matrixEnds = ends.reshape(2, -1)
            matrixValues = np.asarray(values).reshape(2, -1)
            for queryStarts, queryEnds, queryValues in (
                (matrixStarts, matrixEnds, matrixValues),
                (matrixStarts.T, matrixEnds.T, matrixValues.T),
                (matrixStarts[:, ::-1], matrixEnds[:, ::-1], matrixValues[:, ::-1]),
                (
                    matrixStarts.astype(np.uint64),
                    matrixEnds.astype(np.uint64),
                    matrixValues,
                ),
            ):
                np.testing.assert_array_equal(
                    cov.mappability(chromosome, queryStarts, queryEnds, measure=measure),
                    queryValues,
                )
            np.testing.assert_array_equal(
                cov.mappability(
                    chromosome,
                    np.zeros((2, 1), dtype=np.int64),
                    ends[:2][None, :],
                    measure=measure,
                ),
                np.broadcast_to(values[:2], (2, 2)),
            )
            assert cov.mappability(
                chromosome,
                np.empty((2, 0), dtype=np.int64),
                np.empty((1, 0), dtype=np.int64),
                measure=measure,
            ).shape == (2, 0)
            assert (
                cov.mappability(
                    chromosome, int(starts[0]), int(ends[0]), measure=measure
                )
                == values[0]
            )
        fraction = int(runLengths[1::2].sum()) / length
        assert cov.mappability(chromosome, 0, length, measure="meanMultiRead") == fraction
        assert cov.mappability(chromosome, 0, length, measure="uniqueStart") == fraction
        assert cov.chromosomeSizes == sizes
        cov.close()
        subset.close()

    # check flankBP agreement across all four mappability measures on bundled mm10
    with cc.GenomicCovariates("mm10", allowDownload=False) as mm10Cov:
        chrom = "chr19"
        chromLen = mm10Cov.chromosomeSizes[chrom]
        flankStarts = np.array([0, 10, 50, 200, 1500, chromLen - 75, chromLen - 10], dtype=np.int64)
        flankEnds = np.minimum(flankStarts + 50, chromLen)
        for flankBP in (0, 25, 225, 1000):
            expStarts = np.maximum(0, flankStarts - flankBP)
            expEnds = np.minimum(chromLen, flankEnds + flankBP)
            for measure in ("multiRead", "meanMultiRead", "singleRead", "uniqueStart"):
                expectedFlanked = mm10Cov.mappability(chrom, expStarts, expEnds, measure=measure)
                actualFlanked = mm10Cov.mappability(
                    chrom, flankStarts, flankEnds, measure=measure, flankBP=flankBP
                )
                np.testing.assert_array_equal(actualFlanked, expectedFlanked)
                # out-of-order coordinates must match exact expanded coordinates
                np.testing.assert_array_equal(
                    mm10Cov.mappability(
                        chrom, flankStarts[::-1], flankEnds[::-1], measure=measure, flankBP=flankBP
                    ),
                    expectedFlanked[::-1],
                )
                assert (
                    mm10Cov.mappability(
                        chrom, int(flankStarts[1]), int(flankEnds[1]),
                        measure=measure, flankBP=flankBP,
                    )
                    == expectedFlanked[1]
                )
                queried = mm10Cov.query(
                    chrom, flankStarts, flankEnds,
                    {"m": cc.MappabilityQuery(measure=measure, flankBP=flankBP)},
                )
                np.testing.assert_array_equal(queried["m"], expectedFlanked)
        grid = cc.GridSpec({chrom: chromLen}, binSizeBP=50)
        gridRes = mm10Cov.forGrid(
            grid, chrom, {"m500": cc.MappabilityQuery("multiRead", flankBP=225)},
            startBP=0, endBP=500,
        )
        gridStarts = np.arange(0, 500, 50, dtype=np.int64)
        gridEnds = gridStarts + 50
        np.testing.assert_array_equal(
            gridRes["m500"],
            mm10Cov.mappability(
                chrom, np.maximum(0, gridStarts - 225), np.minimum(chromLen, gridEnds + 225)
            ),
        )

    assembly = "mm10"
    chromosome = "chr19"
    length = cc.assemblyChromosomeSizes[assembly][chromosome]
    cov = cc.GenomicCovariates(assembly, allowDownload=False)
    for start, end in (
        (0, 0),
        (-1, 1),
        (0, length + 1),
        (1.5, 2),
        (True, 2),
        (
            np.array([0], dtype=np.uint64),
            np.array([2**64 - 1], dtype=np.uint64),
        ),
    ):
        with pytest.raises(cc.InputError):
            cov.mappability(chromosome, start, end)
    for measure in ("coverage", None, ["multiRead"]):
        with pytest.raises(cc.InputError):
            cov.mappability(chromosome, 0, 1, measure=measure)
    for badFlank in (-1, True, 1.5, "10"):
        with pytest.raises(cc.InputError):
            cov.mappability(chromosome, 0, 1, flankBP=badFlank)
        with pytest.raises(cc.InputError):
            cc.MappabilityQuery(flankBP=badFlank)
    for invalidAssembly in ("unknown", []):
        with pytest.raises(cc.SourceError):
            cc.GenomicCovariates(invalidAssembly)
    for invalidChromosome in ("unknown", []):
        with pytest.raises(cc.SourceError):
            cov.mappability(invalidChromosome, 0, 1)
    for badSizes in ({chromosome: length - 1}, {"chrUnknown": 1000}, {}):
        with pytest.raises(cc.InputError):
            cc.GenomicCovariates(assembly, chromosomeSizes=badSizes)
    cov.close()


def testIntervalPrefix():
    for starts, ends, chromosomeEnd in (
        ((), (), 12),
        ((0, 7), (4, 10), 14),
        ((2, 9, 15), (6, 12, 20), 24),
    ):
        starts = np.asarray(starts, dtype=np.int64)
        ends = np.asarray(ends, dtype=np.int64)
        totals = np.r_[np.int64(0), np.cumsum(ends - starts)]
        moments = np.r_[
            np.int64(0),
            np.cumsum(
                [np.arange(start, end).sum() for start, end in zip(starts, ends)],
                dtype=np.int64,
            ),
        ]
        covered = np.zeros(chromosomeEnd, dtype=bool)
        for start, end in zip(starts, ends):
            covered[start:end] = True
        baseCoordinates = np.flatnonzero(covered)
        positions = np.arange(-3, chromosomeEnd + 5, dtype=np.int64).reshape(2, -1)
        expectedCounts = (positions[..., None] > baseCoordinates).sum(axis=-1)
        expectedDistances = np.maximum(positions[..., None] - baseCoordinates, 0).sum(
            axis=-1
        )
        starts = np.r_[starts, chromosomeEnd]
        for array in (positions, starts, ends, totals, moments):
            array.setflags(write=False)
        for coordinateSums, expected in (
            (None, expectedCounts),
            (moments, expectedDistances),
        ):
            for queries, expectedValues in (
                (positions, expected),
                (positions.T, expected.T),
            ):
                actual = _intervalPrefix(queries, starts, ends, totals, coordinateSums)
                np.testing.assert_array_equal(actual, expectedValues)
                assert actual.dtype == np.dtype("int64")

    buffers = (positions, starts, ends, totals, moments)
    for bufferIndex, array in enumerate(buffers):
        unaligned = np.ndarray(
            array.shape,
            dtype=np.int64,
            buffer=bytearray(array.nbytes + 1),
            offset=1,
        )
        invalidBuffers = [
            array.astype(np.int32),
            array.astype(array.dtype.newbyteorder("S")),
            unaligned,
        ]
        if bufferIndex:
            invalidBuffers.extend(
                (np.repeat(array, 2)[::2], array[None, :], array[:-1])
            )
        for invalid in invalidBuffers:
            arguments = list(buffers)
            arguments[bufferIndex] = invalid
            with pytest.raises(cc.InputError):
                _intervalPrefix(*arguments)


def testSequenceTwoBitAndFastaParity(tmp_path):
    rng = np.random.default_rng(71)
    alphabet = np.array(list("ACGTacgt"))
    lengths = (1, 63, 64, 65, 255, 256, 257, 1025)
    sequences = {}
    for length in lengths:
        chars = list(rng.choice(alphabet, size=length))
        if length >= 65:
            chars[10:22] = ["N"] * 12
            chars[60:65] = ["n"] * 5
        if length >= 257:
            chars[250:257] = ["N"] * 7
        if length >= 1025:
            chars[0:4] = ["N"] * 4
            chars[510:530] = ["N"] * 20
            chars[1020:1025] = ["N"] * 5
        sequences[f"c{length}"] = "".join(chars)

    sizes = {name: len(seq) for name, seq in sequences.items()}
    twoBitPaths = [
        _writeTwoBit(tmp_path / f"v{ver}_{tag}.2bit", sequences, version=ver, byteOrder=order)
        for ver in (0, 1)
        for tag, order in (("le", "<"), ("be", ">"))
    ]
    # detect 2bit file from header without extension
    noExtTwoBit = _writeTwoBit(tmp_path / "genome_seq.bin", sequences, version=0, byteOrder="<")

    faPath = _writeFasta(tmp_path / "genome.fa", sequences)
    cc.prepareIndex(faPath, "FASTA")
    assert (tmp_path / "genome.fa.fai").is_file()

    bgzPath = tmp_path / "genome.fa.bgz"
    pysam.tabix_compress(str(faPath), str(bgzPath))
    cc.prepareIndex(bgzPath, "FASTA")
    assert (tmp_path / "genome.fa.bgz.fai").is_file()
    assert (tmp_path / "genome.fa.bgz.gzi").is_file()

    unindexedFa = _writeFasta(tmp_path / "unindexed.fa", sequences)
    with cc.GenomicCovariates(chromosomeSizes=sizes, sequence=unindexedFa) as cov:
        with pytest.raises(cc.SourceError, match="Source index required"):
            cov.sequence("c64", 0, 10)
    for missingPath in (tmp_path / "missing.2bit", tmp_path / "missing.fa"):
        with cc.GenomicCovariates(chromosomeSizes=sizes, sequence=missingPath) as cov:
            with pytest.raises(cc.SourceError, match="Invalid input file"):
                cov.sequence("c64", 0, 10)

    allSubsets = [
        "".join(combo) for r in range(1, 5) for combo in combinations("ACGT", r)
    ]
    sourcePaths = twoBitPaths + [noExtTwoBit, faPath, bgzPath]
    readers = [
        cc.GenomicCovariates(chromosomeSizes=sizes, sequence=srcPath)
        for srcPath in sourcePaths
    ]
    try:
        # compare all 2bit variants and FASTA against direct base counts
        for chrom, seq in sequences.items():
            length = len(seq)
            if length == 1:
                starts = np.array([0], dtype=np.int64)
                ends = np.array([1], dtype=np.int64)
            else:
                edges = sorted(
                    {
                        0,
                        1,
                        min(10, length - 1),
                        min(22, length),
                        min(63, length),
                        min(64, length),
                        min(255, length),
                        min(256, length),
                        min(510, length),
                        min(530, length),
                        length - 1,
                        length,
                    }
                )
                starts = np.array(edges[:-1] + [0], dtype=np.int64)
                ends = np.array(edges[1:] + [length], dtype=np.int64)

            for bases in allSubsets:
                for denominator in ("valid", "total"):
                    for mode in ("fraction", "count"):
                        expected = _bruteSequence(
                            seq, starts, ends, bases, denominator, mode, 0
                        )
                        baseline = readers[0].sequence(
                            chrom, starts, ends, bases, denominator=denominator, mode=mode
                        )
                        np.testing.assert_array_equal(baseline, expected)
                        if mode == "count":
                            assert baseline.dtype == np.int64
                        for other in readers[1:]:
                            actual = other.sequence(
                                chrom,
                                starts,
                                ends,
                                bases,
                                denominator=denominator,
                                mode=mode,
                            )
                            np.testing.assert_array_equal(actual, baseline)

        # check mixed-case base subsets, all-N intervals, flankBP, and array layouts
        cov = readers[0]
        seq1025 = sequences["c1025"]
        np.testing.assert_array_equal(
            cov.sequence("c1025", [0, 510, 500], [4, 530, 600], "cg"),
            cov.sequence("c1025", [0, 510, 500], [4, 530, 600], "GC"),
        )
        np.testing.assert_array_equal(
            cov.sequence("c1025", [50, 100], [200, 300], "tAg"),
            cov.sequence("c1025", [50, 100], [200, 300], "AGT"),
        )
        assert np.isnan(cov.sequence("c1025", 510, 530, "GC", denominator="valid"))
        assert cov.sequence("c1025", 510, 530, "GC", denominator="total") == 0.0
        assert cov.sequence("c1025", 510, 530, "GC", mode="count") == 0

        for flankBP in (10, 2000):
            qStarts = np.array([0, 5, 515, 1020], dtype=np.int64)
            qEnds = np.array([10, 25, 525, 1025], dtype=np.int64)
            for denominator in ("valid", "total"):
                expected = _bruteSequence(
                    seq1025, qStarts, qEnds, "GC", denominator, "fraction", flankBP
                )
                np.testing.assert_array_equal(
                    cov.sequence(
                        "c1025", qStarts, qEnds, "GC", denominator=denominator, flankBP=flankBP
                    ),
                    expected,
                )

        matStarts = np.array([[0, 60, 250], [500, 700, 900]], dtype=np.int64)
        matEnds = matStarts + np.array([[30, 15, 20], [40, 50, 125]], dtype=np.int64)
        matExpected = _bruteSequence(seq1025, matStarts, matEnds, "AT", "valid", "fraction", 0)
        for qStarts, qEnds, qExp in (
            (matStarts, matEnds, matExpected),
            (matStarts.T, matEnds.T, matExpected.T),
            (matStarts[:, ::-1], matEnds[:, ::-1], matExpected[:, ::-1]),
        ):
            np.testing.assert_array_equal(cov.sequence("c1025", qStarts, qEnds, "AT"), qExp)
        np.testing.assert_array_equal(
            cov.sequence(
                "c1025",
                np.zeros((2, 1), dtype=np.int64),
                np.array([[10, 20]], dtype=np.int64),
                "GC",
            ),
            _bruteSequence(
                seq1025,
                np.zeros((2, 1), dtype=np.int64),
                np.array([[10, 20]], dtype=np.int64),
                "GC",
                "valid",
                "fraction",
                0,
            ),
        )
        assert cov.sequence(
            "c1025",
            np.empty((2, 0), dtype=np.int64),
            np.empty((1, 0), dtype=np.int64),
            "GC",
        ).shape == (2, 0)
        assert cov.sequence("c1025", 0, 1025, "ACGT", mode="count") == sum(
            ch in "ACGT" for ch in seq1025.upper()
        )
    finally:
        for reader in readers:
            reader.close()

    # drop oldest chromosome from cache when maxCachedChromosomes=1
    with cc.GenomicCovariates(
        chromosomeSizes=sizes, sequence=twoBitPaths[0], maxCachedChromosomes=1
    ) as lruCov:
        first = lruCov.sequence("c64", [0, 10], [32, 64], "GC")
        assert list(lruCov._sequenceCache.keys()) == ["c64"]
        lruCov.sequence("c256", [0, 100], [128, 256], "GC")
        assert list(lruCov._sequenceCache.keys()) == ["c256"]
        again = lruCov.sequence("c64", [0, 10], [32, 64], "GC")
        assert list(lruCov._sequenceCache.keys()) == ["c64"]
        np.testing.assert_array_equal(again, first)

    with cc.GenomicCovariates(chromosomeSizes=sizes, sequence=twoBitPaths[0]) as cov:
        for badBases in ("", "N", "GCU", 123):
            with pytest.raises(cc.InputError):
                cov.sequence("c64", 0, 10, badBases)
        with pytest.raises(cc.InputError):
            cov.sequence("c64", 0, 10, "GC", denominator="other")
        with pytest.raises(cc.InputError):
            cov.sequence("c64", 0, 10, "GC", mode="other")
        with pytest.raises(cc.InputError):
            cov.sequence("c64", 0, 10, "GC", flankBP=-1)

    with cc.GenomicCovariates(
        chromosomeSizes={"c64": 65}, sequence=twoBitPaths[0]
    ) as mismatchCov:
        with pytest.raises(cc.InputError):
            mismatchCov.sequence("c64", 0, 10)
    with cc.GenomicCovariates(
        chromosomeSizes={"missingChrom": 64}, sequence=twoBitPaths[0]
    ) as missingCov:
        with pytest.raises(cc.SourceError):
            missingCov.sequence("missingChrom", 0, 10)


def testContinuousTracksAndBedGraphParity(tmp_path):
    sizes = {"chr1": 500, "chr2": 200}
    chr1Intervals = [
        (0, 40, 2.0),
        (40, 100, 3.5),
        (150, 220, -1.25),
        (260, 280, float("nan")),
        (300, 310, float("inf")),
        (350, 450, 4.0),
    ]
    chr2Intervals = [(20, 80, 1.5), (100, 160, 2.5)]

    lines = ["# synthetic track\n", "track type=bedGraph name=test\n"]
    for chrom, items in (("chr1", chr1Intervals), ("chr2", chr2Intervals)):
        for start, end, val in items:
            valStr = "nan" if np.isnan(val) else ("inf" if np.isinf(val) else f"{val}")
            lines.append(f"{chrom}\t{start}\t{end}\t{valStr}\n")

    plainPath = tmp_path / "signal.bedGraph"
    plainPath.write_text("".join(lines), encoding="utf-8")

    gzPath = tmp_path / "signal.bedGraph.gz"
    with gzip.open(gzPath, "wt", encoding="utf-8") as handle:
        handle.write("".join(lines))

    # build indexed bedGraph files with tbi and csi indices
    noHeaderLines = [line for line in lines if not line.startswith(("#", "track "))]
    cleanRaw = tmp_path / "clean.bedGraph"
    cleanRaw.write_text("".join(noHeaderLines), encoding="utf-8")

    tbiPath = tmp_path / "signal_tbi.bedGraph.bgz"
    cc.prepareIndex(cleanRaw, "BEDGRAPH", targetPath=tbiPath)
    assert (tmp_path / "signal_tbi.bedGraph.bgz.tbi").is_file()

    csiPath = tmp_path / "signal_csi.bedGraph.bgz"
    pysam.tabix_compress(str(cleanRaw), str(csiPath))
    pysam.tabix_index(str(csiPath), preset="bed", csi=True)
    assert (tmp_path / "signal_csi.bedGraph.bgz.csi").is_file()

    # build out-of-order 1-based seg file with named header columns
    segPath = tmp_path / "cnv.seg"
    segLines = [
        "# cnv segments\n",
        "sample\tchrom\tloc.start\tloc.end\tseg.mean\n",
        "S1\tchr1\t351\t450\t4.0\n",
        "S1\tchr2\t101\t160\t2.5\n",
        "S1\tchr1\t41\t100\t3.5\n",
        "S1\tchr1\t261\t280\tnan\n",
        "S1\tchr1\t1\t40\t2.0\n",
        "S1\tchr1\t301\t310\tinf\n",
        "S1\tchr2\t21\t80\t1.5\n",
        "S1\tchr1\t151\t220\t-1.25\n",
    ]
    segPath.write_text("".join(segLines), encoding="utf-8")

    memMap = {"chr1": chr1Intervals, "chr2": chr2Intervals}
    oneBasedMem = cc.TrackSpec(
        {
            "chr1": [(s + 1, e, v) for s, e, v in chr1Intervals],
            "chr2": [(s + 1, e, v) for s, e, v in chr2Intervals],
        },
        oneBased=True,
    )
    tracks = {
        "plain": plainPath,
        "gz": gzPath,
        "tbi": tbiPath,
        "csi": csiPath,
        "mem": memMap,
        "oneMem": oneBasedMem,
        "seg": cc.TrackSpec(
            segPath,
            columns=("chrom", "loc.start", "loc.end", "seg.mean"),
            header=True,
            oneBased=True,
        ),
        "filled": cc.TrackSpec(plainPath, fill=2.0),
    }

    qStarts = np.array([0, 20, 100, 120, 200, 250, 295, 340, 450], dtype=np.int64)
    qEnds = np.array([50, 120, 150, 180, 255, 290, 320, 400, 500], dtype=np.int64)

    with cc.GenomicCovariates(chromosomeSizes=sizes, tracks=tracks) as cov:
        for stat in ("mean", "var", "std", "coveredFraction"):
            expected = _bruteTrack(chr1Intervals, 500, qStarts, qEnds, stat, None, 0)
            for name in ("plain", "gz", "tbi", "csi", "mem", "oneMem", "seg"):
                actual = cov.track("chr1", qStarts, qEnds, name, stat=stat)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12, equal_nan=True)

            # check default fill and per-query fill values
            expectedFill2 = _bruteTrack(chr1Intervals, 500, qStarts, qEnds, stat, 2.0, 0)
            expectedFill1 = _bruteTrack(chr1Intervals, 500, qStarts, qEnds, stat, 1.0, 0)
            np.testing.assert_allclose(
                cov.track("chr1", qStarts, qEnds, "filled", stat=stat),
                expectedFill2,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                cov.track("chr1", qStarts, qEnds, "filled", stat=stat, fill=1.0),
                expectedFill1,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )
            np.testing.assert_allclose(
                cov.track("chr1", qStarts, qEnds, "filled", stat=stat, fill=None),
                expected,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

        # check flankBP boundary restriction and expanded averages
        for flankBP in (15, 1000):
            expected = _bruteTrack(chr1Intervals, 500, qStarts, qEnds, "mean", 2.0, flankBP)
            np.testing.assert_allclose(
                cov.track("chr1", qStarts, qEnds, "filled", stat="mean", flankBP=flankBP),
                expected,
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
            )

        # check second chromosome and scalar, 2D, and empty shapes
        c2Expected = _bruteTrack(chr2Intervals, 200, [0, 50], [100, 150], "mean", None, 0)
        np.testing.assert_allclose(
            cov.track("chr2", [0, 50], [100, 150], "seg", stat="mean"), c2Expected
        )
        assert cov.track("chr2", 20, 80, "plain", stat="mean") == pytest.approx(1.5)
        emptyMoments = cov.track(
            "chr1",
            np.empty((2, 0), dtype=np.int64),
            np.empty((1, 0), dtype=np.int64),
            "plain",
            stat="moments",
        )
        assert emptyMoments.weightedSum.shape == (2, 0)
        assert emptyMoments.coveredBP.shape == (2, 0)

        # compare moments directly against readBedGraphMoments on a GridSpec
        grid = cc.GridSpec(sizes, binSizeBP=25)
        bgMoments = cc.readBedGraphMoments(csiPath, grid)
        for chrom, length in sizes.items():
            starts = np.arange(0, length, 25, dtype=np.int64)
            ends = np.minimum(starts + 25, length)
            actualMoments = cov.track(chrom, starts, ends, "csi", stat="moments")
            refMoments = bgMoments[chrom]
            np.testing.assert_allclose(actualMoments.weightedSum, refMoments.weightedSum, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                actualMoments.weightedSumSquares,
                refMoments.weightedSumSquares,
                rtol=1e-12,
                atol=1e-12,
            )
            np.testing.assert_array_equal(actualMoments.coveredBP, refMoments.coveredBP)
            np.testing.assert_array_equal(actualMoments.invalidMask, refMoments.invalidMask)

    # check variance stability under large mean offset
    offsetPath = tmp_path / "offset.bedGraph"
    offsetPath.write_text("chr1\t0\t10\t10000000.0\nchr1\t10\t20\t10000001.0\n", encoding="utf-8")
    sparseOffsetPath = tmp_path / "sparse_offset.bedGraph"
    sparseOffsetPath.write_text("chr1\t0\t10\t10000000.0\n", encoding="utf-8")
    with cc.GenomicCovariates(
        chromosomeSizes={"chr1": 40},
        tracks={
            "offset": offsetPath,
            "sparseOffset": cc.TrackSpec(sparseOffsetPath, fill=10000001.0),
        },
    ) as offsetCov:
        assert offsetCov.track("chr1", 0, 20, "offset", stat="mean") == pytest.approx(1e7 + 0.5, rel=0, abs=1e-12)
        assert offsetCov.track("chr1", 0, 20, "offset", stat="var") == pytest.approx(0.25, rel=0, abs=1e-12)
        assert offsetCov.track("chr1", 0, 20, "offset", stat="std") == pytest.approx(0.5, rel=0, abs=1e-12)
        assert offsetCov.track("chr1", 0, 20, "sparseOffset", stat="var") == pytest.approx(0.25, rel=0, abs=1e-12)

    # reject overlapping track intervals under both strict and non-strict modes
    overlapPath = tmp_path / "overlap.bedGraph"
    overlapPath.write_text("chr1\t0\t20\t1.0\nchr1\t10\t30\t2.0\n", encoding="utf-8")
    nanOverlapPath = tmp_path / "nan_overlap.bedGraph"
    nanOverlapPath.write_text("chr1\t0\t20\t1.0\nchr1\t10\t30\tnan\n", encoding="utf-8")
    clippedPath = tmp_path / "clipped.bedGraph"
    clippedPath.write_text("chr1\t-5\t10\t4.0\nchr1\t30\t50\t2.0\n", encoding="utf-8")
    with cc.GenomicCovariates(
        chromosomeSizes={"chr1": 40},
        tracks={
            "badStrict": overlapPath,
            "badRelaxed": cc.TrackSpec(overlapPath, strict=False),
            "badNan": nanOverlapPath,
            "clipped": cc.TrackSpec(clippedPath, strict=False),
            "clippedMem": cc.TrackSpec({"chr1": [(0, 10, 4.0), (30, 50, 2.0)]}, strict=False),
        },
    ) as badCov:
        for name in ("badStrict", "badRelaxed", "badNan"):
            with pytest.raises(cc.NativeError):
                badCov.track("chr1", 0, 30, name)
        assert badCov.track("chr1", 0, 40, "clipped", stat="mean") == pytest.approx(3.0)
        assert badCov.track("chr1", 0, 40, "clippedMem", stat="mean") == pytest.approx(3.0)

    # check in-memory track validation errors and invalid fill scalars
    for badMem in (
        {"chr1": [(0, 20, 1.0), (10, 30, 2.0)]},
        {"chr1": [(0, 20, 1.0), (10, 30, float("nan"))]},
        {"chr1": [(0, 50, 1.0)]},
        {"chr1": [(0, 10, "bad")]},
    ):
        with pytest.raises(cc.InputError):
            cc.GenomicCovariates(chromosomeSizes={"chr1": 40}, tracks={"t": badMem})
    for badFill in ("bad", True, float("nan"), float("inf")):
        with pytest.raises(cc.InputError):
            cc.TrackSpec(source=plainPath, fill=badFill)


def testMasksBundledAndCustom(tmp_path):
    # check bundled blacklist and gaps on hg38
    hg38Blacklist = cc.assemblyBlacklistRanges["hg38"]["chr1"][0]
    blStart, blEnd = hg38Blacklist
    with (files("ccounts") / "data" / "gaps" / "hg38.bed.gz").open("rb") as raw:
        with gzip.open(raw, "rt", encoding="utf-8") as handle:
            for line in handle:
                fields = line.split()
                if fields and fields[0] == "chr1":
                    gapStart, gapEnd = int(fields[1]), int(fields[2])
                    break

    with cc.GenomicCovariates("hg38", chromosomeSizes={"chr1": cc.assemblyChromosomeSizes["hg38"]["chr1"]}) as cov:
        assert "blacklist" in cov.maskNames and "gaps" in cov.maskNames
        assert cov.mask("chr1", blStart, blEnd, "blacklist", mode="fraction") == 1.0
        assert cov.mask("chr1", blStart, blEnd, "blacklist", mode="count") == blEnd - blStart
        assert bool(cov.mask("chr1", blStart, blEnd, "blacklist", mode="any")) is True
        # expand flankBP across blacklist boundary from adjacent clean window
        cleanStart = max(0, blStart - 200)
        assert bool(cov.mask("chr1", cleanStart, blStart, "blacklist", mode="any")) is False
        assert bool(cov.mask("chr1", cleanStart, blStart, "blacklist", mode="any", flankBP=10)) is True

        assert cov.mask("chr1", gapStart, gapEnd, "gaps", mode="fraction") == 1.0
        assert cov.mask("chr1", gapStart, gapEnd, "gaps", mode="count") == gapEnd - gapStart
        assert bool(cov.mask("chr1", gapStart, gapEnd, "gaps", mode="any")) is True
        with pytest.raises(cc.InputError):
            cov.mask("chr1", gapStart, gapEnd, "gaps", mode="bp")

    # check missing blacklist error on rn6 and custom blacklist override
    rn6Size = {"chr1": cc.assemblyChromosomeSizes["rn6"]["chr1"]}
    with cc.GenomicCovariates("rn6", chromosomeSizes=rn6Size) as rn6Cov:
        assert "blacklist" not in rn6Cov.maskNames
        with pytest.raises(cc.SourceError):
            rn6Cov.mask("chr1", 0, 100, "blacklist")
    with cc.GenomicCovariates(
        "rn6", chromosomeSizes=rn6Size, masks={"blacklist": {"chr1": [(10, 40)]}}
    ) as rn6Custom:
        assert rn6Custom.maskNames == ("gaps", "blacklist")
        assert rn6Custom.mask("chr1", 0, 50, "blacklist", mode="count") == 30
    with cc.GenomicCovariates(
        "hg38",
        chromosomeSizes={"chr1": cc.assemblyChromosomeSizes["hg38"]["chr1"]},
        masks={"blacklist": {"chr1": [(0, 25)]}},
    ) as hg38Override:
        assert hg38Override.maskNames == ("blacklist", "gaps")
        assert hg38Override.mask("chr1", 0, 50, "blacklist", mode="count") == 25
        assert hg38Override.mask("chr1", blStart, blEnd, "blacklist", mode="count") == 0

    # check BED files and overlapping in-memory interval maps
    bedText = "chr1\t20\t40\nchr1\t10\t30\nchr1\t35\t38\nchr1\t60\t70\n"
    plainBed = tmp_path / "mask.bed"
    plainBed.write_text(bedText, encoding="utf-8")
    gzBed = tmp_path / "mask.bed.gz"
    with gzip.open(gzBed, "wt", encoding="utf-8") as handle:
        handle.write(bedText)
    sortedBed = tmp_path / "mask_sorted.bed"
    sortedBed.write_text("chr1\t10\t30\nchr1\t20\t40\nchr1\t35\t38\nchr1\t60\t70\n", encoding="utf-8")
    bgzBed = tmp_path / "mask.bed.bgz"
    pysam.tabix_compress(str(sortedBed), str(bgzBed))
    pysam.tabix_index(str(bgzBed), preset="bed")

    mappingMask = {"chr1": [(20, 40), (10, 30), (35, 38), (60, 70)]}
    oneBasedMask = cc.MaskSpec({"chr1": [(11, 30), (21, 40), (61, 70)]}, oneBased=True)

    starts = np.array([0, 10, 25, 40, 50, 65], dtype=np.int64)
    ends = np.array([10, 40, 65, 60, 80, 100], dtype=np.int64)
    expectedBP = np.array([0, 30, 20, 0, 10, 5], dtype=np.int64)
    expectedFrac = expectedBP / (ends - starts)
    expectedAny = expectedBP > 0

    with cc.GenomicCovariates(
        chromosomeSizes={"chr1": 100},
        masks={
            "plain": plainBed,
            "gz": gzBed,
            "bgz": bgzBed,
            "mem": mappingMask,
            "one": oneBasedMask,
        },
    ) as cov:
        for name in ("plain", "gz", "bgz", "mem", "one"):
            np.testing.assert_array_equal(cov.mask("chr1", starts, ends, name, mode="count"), expectedBP)
            np.testing.assert_allclose(cov.mask("chr1", starts, ends, name, mode="fraction"), expectedFrac)
            np.testing.assert_array_equal(cov.mask("chr1", starts, ends, name, mode="any"), expectedAny)
        # check flankBP boundary restriction at [0, 100]
        assert cov.mask("chr1", 0, 5, "mem", mode="count", flankBP=15) == 10
        assert cov.mask("chr1", 45, 55, "mem", mode="count", flankBP=10) == 10


def testUnifiedQueryForGridCustomGenomeAndLifecycle(tmp_path):
    seqMap = {"contigA": ("AACCGGTT" * 38)[:300], "contigB": ("GCGCATAT" * 20)[:150]}
    twoBitPath = _writeTwoBit(tmp_path / "custom.2bit", seqMap)
    trackPath = tmp_path / "cnv.bedGraph"
    trackPath.write_text("contigA\t0\t100\t1.0\ncontigA\t100\t200\t3.0\n", encoding="utf-8")
    maskMap = {"contigA": [(50, 150)]}
    sizes = {"contigA": 300, "contigB": 150}

    with cc.GenomicCovariates(
        assembly=None,
        chromosomeSizes=sizes,
        sequence=twoBitPath,
        tracks={"cnv": cc.TrackSpec(trackPath, fill=2.0)},
        masks={"roi": maskMap},
    ) as cov:
        assert cov.assembly is None
        assert cov.trackNames == ("cnv",)
        assert cov.maskNames == ("roi",)
        for missingCall in (
            lambda: cov.mappability("contigA", 0, 50),
            lambda: cov.mask("contigA", 0, 50, "blacklist"),
            lambda: cov.mask("contigA", 0, 50, "gaps"),
        ):
            with pytest.raises(cc.SourceError):
                missingCall()

        starts = np.array([0, 50, 150, 200], dtype=np.int64)
        ends = np.array([50, 150, 200, 300], dtype=np.int64)
        fromList = cov.query("contigA", starts, ends, ["GC", "AT", "cnv", "roi"])
        assert list(fromList.keys()) == ["GC", "AT", "cnv", "roi"]
        np.testing.assert_array_equal(fromList["GC"], cov.sequence("contigA", starts, ends, "GC"))
        np.testing.assert_array_equal(fromList["AT"], cov.sequence("contigA", starts, ends, "AT"))
        np.testing.assert_array_equal(fromList["cnv"], cov.track("contigA", starts, ends, "cnv"))
        np.testing.assert_array_equal(fromList["roi"], cov.mask("contigA", starts, ends, "roi"))

        fromDict = cov.query(
            "contigA",
            starts,
            ends,
            {
                "gcFlank": cc.SequenceQuery("GC", flankBP=10),
                "cnvStd": cc.TrackQuery("cnv", stat="std", fill=0.0),
                "roiAny": cc.MaskQuery("roi", mode="any"),
            },
        )
        np.testing.assert_array_equal(
            fromDict["gcFlank"], cov.sequence("contigA", starts, ends, "GC", flankBP=10)
        )
        np.testing.assert_array_equal(
            fromDict["cnvStd"], cov.track("contigA", starts, ends, "cnv", stat="std", fill=0.0)
        )
        np.testing.assert_array_equal(
            fromDict["roiAny"], cov.mask("contigA", starts, ends, "roi", mode="any")
        )

        grid = cc.GridSpec(sizes, binSizeBP=40)
        gridStarts, gridEnds = grid.binEdges("contigA")
        assert gridStarts.dtype == np.int64 and gridEnds.dtype == np.int64
        np.testing.assert_array_equal(gridEnds - gridStarts, grid.binWidths("contigA", 0, 300))
        with pytest.raises(cc.SourceError):
            grid.binEdges("missing")

        gridFull = cov.forGrid(grid, "contigA", ["GC", "cnv", "roi"])
        for key, arr in gridFull.items():
            np.testing.assert_array_equal(arr, cov.query("contigA", gridStarts, gridEnds, [key])[key])
        gridSub = cov.forGrid(grid, "contigA", {"gc": "GC"}, startBP=40, endBP=160)
        np.testing.assert_array_equal(
            gridSub["gc"], cov.sequence("contigA", [40, 80, 120], [80, 120, 160], "GC")
        )

        # check CountBlock.binEdges and GenomicCovariates.forBlock against reader output
        indexedTrack = tmp_path / "cnv.bedGraph.gz"
        cc.prepareIndex(str(trackPath), "BEDGRAPH", targetPath=str(indexedTrack))
        with cc.openSources([cc.SourceSpec(str(indexedTrack), "BEDGRAPH", "s1")], grid) as reader:
            fullBlock = reader.readRegion("contigA", 0, 300)
            subBlock = reader.readRegion("contigA", 40, 160)
        blockStarts, blockEnds = fullBlock.binEdges()
        np.testing.assert_array_equal(blockStarts, gridStarts)
        np.testing.assert_array_equal(blockEnds, gridEnds)
        np.testing.assert_array_equal(
            cov.sequence(subBlock.chromosome, *subBlock.binEdges(), "GC"), gridSub["gc"]
        )
        for key, arr in cov.forBlock(fullBlock, ["GC", "cnv", "roi"]).items():
            np.testing.assert_array_equal(arr, gridFull[key])
        np.testing.assert_array_equal(cov.forBlock(subBlock, {"gc": "GC"})["gc"], gridSub["gc"])
        with pytest.raises(cc.InputError):
            cov.forBlock(grid, ["GC"])
        mismatchBlock = cc.CountBlock(
            np.zeros((1, 4), dtype=np.float32), ("s1",), cc.GridSpec({"contigA": 160}, 40),
            "contigA", 0, 160, ("score",), ("bedgraph",),
        )
        with pytest.raises(cc.InputError):
            cov.forBlock(mismatchBlock, ["GC"])

        # reject repeated, unknown, or empty feature lists
        for badFeatures in (["GC", "GC"], ["unknownFeature"], []):
            with pytest.raises(cc.InputError):
                cov.query("contigA", starts, ends, badFeatures)

    # reject every operation after close
    cov.close()
    for closedCall in (
        lambda: cov.__enter__(),
        lambda: cov.mappability("contigA", 0, 10),
        lambda: cov.sequence("contigA", 0, 10),
        lambda: cov.track("contigA", 0, 10, "cnv"),
        lambda: cov.mask("contigA", 0, 10, "roi"),
        lambda: cov.query("contigA", [0], [10], ["GC"]),
        lambda: cov.forGrid(grid, "contigA", ["GC"]),
        lambda: cov.forBlock(fullBlock, ["GC"]),
    ):
        with pytest.raises(cc.SourceError, match="Reader is closed"):
            closedCall()

    # reject reserved, ACGT-subset, and repeated track or mask names
    for badName in ("mappability", "GC", "at", "A"):
        with pytest.raises(cc.InputError):
            cc.GenomicCovariates(chromosomeSizes=sizes, tracks={badName: trackPath})
        with pytest.raises(cc.InputError):
            cc.GenomicCovariates(chromosomeSizes=sizes, masks={badName: maskMap})
    # allow blacklist and gaps as custom masks or tracks on assembly=None, but block track shadowing on hg38
    with cc.GenomicCovariates(
        chromosomeSizes=sizes,
        masks={"blacklist": maskMap, "gaps": {"contigA": [(0, 20)]}},
    ) as customMasks:
        assert customMasks.maskNames == ("blacklist", "gaps")
        assert customMasks.mask("contigA", 0, 100, "blacklist", mode="count") == 50
        assert customMasks.mask("contigA", 0, 100, "gaps", mode="count") == 20
    with cc.GenomicCovariates(
        chromosomeSizes=sizes, tracks={"blacklist": trackPath}
    ) as customTrack:
        assert customTrack.query("contigA", [0], [100], ["blacklist"])["blacklist"][0] == pytest.approx(1.0)
    for bundledName in ("blacklist", "gaps"):
        with pytest.raises(cc.InputError):
            cc.GenomicCovariates(
                "hg38",
                chromosomeSizes={"chr1": cc.assemblyChromosomeSizes["hg38"]["chr1"]},
                tracks={bundledName: trackPath},
            )
    with pytest.raises(cc.InputError):
        cc.GenomicCovariates(
            chromosomeSizes=sizes, tracks={"shared": trackPath}, masks={"shared": maskMap}
        )

    # check local mappability archive on assembly=None and replacing bundled map
    customMapPath = _writeMappabilityNpz(tmp_path / "custom_map.npz", {"contigA": [50, 100, 150]})
    with cc.GenomicCovariates(
        assembly=None,
        chromosomeSizes=sizes,
        mappability=customMapPath,
        sequence=twoBitPath,
        allowDownload=False,
    ) as customMapCov:
        np.testing.assert_array_equal(
            customMapCov.mappability("contigA", starts, ends, measure="uniqueStart"),
            [0.0, 1.0, 0.0, 0.0],
        )
        np.testing.assert_array_equal(
            customMapCov.mappability("contigA", starts, ends, measure="singleRead"),
            [0.0, 1.0, 49 / 50, 0.0],
        )
        queriedMap = customMapCov.query("contigA", starts, ends, ["mappability", "GC"])
        np.testing.assert_array_equal(
            queriedMap["mappability"], customMapCov.mappability("contigA", starts, ends)
        )
        with pytest.raises(cc.SourceError, match="Unknown source or chromosome"):
            customMapCov.mappability("contigB", 0, 50)

    mm10Len = cc.assemblyChromosomeSizes["mm10"]["chr19"]
    overrideMapPath = _writeMappabilityNpz(
        tmp_path / "override_mm10.npz", {"chr19": [0, 500, mm10Len - 500]}
    )
    with (
        cc.GenomicCovariates("mm10", chromosomeSizes={"chr19": mm10Len}, allowDownload=False) as baseCov,
        cc.GenomicCovariates(
            "mm10",
            chromosomeSizes={"chr19": mm10Len},
            mappability=overrideMapPath,
            allowDownload=False,
        ) as overrideCov,
    ):
        assert baseCov.mappability("chr19", 0, 500, measure="uniqueStart") == 0.0
        assert overrideCov.mappability("chr19", 0, 500, measure="uniqueStart") == 1.0

    # reject missing, non-archive, and corrupt local mappability paths
    corruptMapPath = tmp_path / "corrupt.npz"
    corruptMapPath.write_bytes(b"not a zip archive")
    npyMapPath = tmp_path / "plain_array.npy"
    np.save(npyMapPath, np.zeros((4, 3), dtype=np.uint8))
    for badPath in (tmp_path / "missing.npz", corruptMapPath, npyMapPath):
        with cc.GenomicCovariates(
            chromosomeSizes=sizes, mappability=badPath, allowDownload=False
        ) as badMapCov:
            with pytest.raises(cc.SourceError, match="Invalid input file"):
                badMapCov.mappability("contigA", 0, 50)
    for badArg in ("", 123):
        with pytest.raises(cc.SourceError, match="Invalid input file"):
            cc.GenomicCovariates(chromosomeSizes=sizes, mappability=badArg)

    # query local mappability, blacklist, gaps, and sequence together on sacCer3
    sacLen = cc.assemblyChromosomeSizes["sacCer3"]["chrI"]
    sacTwoBit = _writeTwoBit(tmp_path / "sacCer3.2bit", {"chrI": ("ACGT" * (sacLen // 4 + 1))[:sacLen]})
    sacMapPath = _writeMappabilityNpz(
        tmp_path / "sacCer3_local.k50.npz", {"chrI": [100, 1500, sacLen - 1600]}
    )
    with cc.GenomicCovariates(
        "sacCer3",
        chromosomeSizes={"chrI": sacLen},
        mappability=sacMapPath,
        sequence=sacTwoBit,
        allowDownload=False,
    ) as sacCov:
        out = sacCov.query(
            "chrI",
            [0, 1000],
            [500, 2000],
            {
                "map": cc.MappabilityQuery(measure="singleRead"),
                "bl": "blacklist",
                "gaps": "gaps",
                "gc": "GC",
            },
        )
        np.testing.assert_array_equal(
            out["map"], sacCov.mappability("chrI", [0, 1000], [500, 2000], measure="singleRead")
        )
        np.testing.assert_array_equal(out["gc"], [0.5, 0.5])


def testSequenceCacheDownloadAndZeroDownload(tmp_path, monkeypatch, capsys):
    assembly = "sacCer3"
    chrom = "chrI"
    length = cc.assemblyChromosomeSizes[assembly][chrom]
    seqText = ("GGCCAATT" * (length // 8 + 1))[:length]
    servedSeqPath = _writeTwoBit(tmp_path / "served.2bit", {chrom: seqText})
    seqPayload = servedSeqPath.read_bytes()
    seqDigest = hashlib.sha256(seqPayload).hexdigest()

    servedMapPath = _writeMappabilityNpz(
        tmp_path / "served.k50.npz", {chrom: [100, 400, length - 500]}
    )
    mapPayload = servedMapPath.read_bytes()
    mapDigest = hashlib.sha256(mapPayload).hexdigest()

    payloads = {
        f"/{assembly}.2bit": seqPayload,
        f"/{assembly}.k50.npz": mapPayload,
    }
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            body = payloads.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    bundledChrom = "chr19"
    bundledLen = cc.assemblyChromosomeSizes["mm10"][bundledChrom]
    trackPath = tmp_path / "cnv.bedGraph"
    trackPath.write_text(f"{bundledChrom}\t0\t1000\t2.0\n", encoding="utf-8")

    try:
        seqUrl = f"http://127.0.0.1:{port}/{assembly}.2bit"
        mapUrl = f"http://127.0.0.1:{port}/{assembly}.k50.npz"
        patchedSeqSources = MappingProxyType(
            {
                assembly: covariateCache._CachedSource(
                    url=seqUrl, sha256=seqDigest, filename=f"{assembly}.2bit"
                ),
                "mm10": covariateCache._CachedSource(
                    url=seqUrl, sha256=seqDigest, filename="mm10.2bit"
                ),
            }
        )
        patchedMapSources = MappingProxyType(
            {
                assembly: covariateCache._CachedSource(
                    url=mapUrl, sha256=mapDigest, filename=f"{assembly}.k50.npz"
                )
            }
        )
        monkeypatch.setattr(covariateCache, "assemblySequenceSources", patchedSeqSources)
        monkeypatch.setattr(covariateCache, "assemblyMappabilitySources", patchedMapSources)
        monkeypatch.delenv("CCOUNTS_OFFLINE", raising=False)
        monkeypatch.delenv("CCOUNTS_CACHE_DIR", raising=False)
        monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

        # check zero downloads on bundled mm10 for mappability, masks, and tracks
        emptyCache = tmp_path / "empty_cache"
        with cc.GenomicCovariates(
            "mm10",
            chromosomeSizes={bundledChrom: bundledLen},
            tracks={"cnv": trackPath},
            cacheDir=emptyCache,
            allowDownload=False,
        ) as cov:
            cov.mappability(bundledChrom, [0, 100], [100, 200])
            cov.mask(bundledChrom, [0, 100], [100, 200], "blacklist")
            cov.mask(bundledChrom, [0, 100], [100, 200], "gaps")
            cov.track(bundledChrom, [0, 100], [100, 200], "cnv")
            assert len(requests) == 0
            with pytest.raises(cc.SourceError, match="offline"):
                cov.sequence(bundledChrom, [0], [100], "GC")
            assert len(requests) == 0

        # check CCOUNTS_OFFLINE blocks sequence download
        monkeypatch.setenv("CCOUNTS_OFFLINE", "1")
        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: length}, cacheDir=emptyCache
        ) as offlineCov:
            with pytest.raises(cc.SourceError, match="offline"):
                offlineCov.sequence(chrom, [0], [100], "GC")
        assert len(requests) == 0
        assert capsys.readouterr() == ("", "")
        monkeypatch.delenv("CCOUNTS_OFFLINE")

        # check CCOUNTS_CACHE_DIR sequence download and second-open cache hit
        envCache = tmp_path / "env_cache"
        monkeypatch.setenv("CCOUNTS_CACHE_DIR", str(envCache))
        with cc.GenomicCovariates(assembly, chromosomeSizes={chrom: length}) as firstCov:
            gcFirst = firstCov.sequence(chrom, [0, 8], [8, 16], "GC")
        assert len(requests) == 1
        np.testing.assert_array_equal(gcFirst, [0.5, 0.5])
        assert (envCache / f"{assembly}.2bit").is_file()
        assert [entry.name for entry in envCache.iterdir()] == [f"{assembly}.2bit"]
        out, err = capsys.readouterr()
        assert out == ""
        assert (
            f"Covariate sequence requires a sequence (.2bit) file "
            f"and none was specified...downloading from {seqUrl}\n"
            in err
        )
        assert f"{assembly}.2bit:" in err and "100%" in err
        assert f"DONE.\nWriting to cache: {envCache / f'{assembly}.2bit'}\n" in err

        with cc.GenomicCovariates(assembly, chromosomeSizes={chrom: length}) as secondCov:
            gcSecond = secondCov.sequence(chrom, [0, 8], [8, 16], "GC")
        assert len(requests) == 1
        np.testing.assert_array_equal(gcSecond, gcFirst)
        assert capsys.readouterr() == ("", "")

        # check sequence digest mismatch leaves no target or temp file behind
        badSeqSources = MappingProxyType(
            {
                assembly: covariateCache._CachedSource(
                    url=seqUrl, sha256="0" * 64, filename=f"{assembly}.2bit"
                )
            }
        )
        monkeypatch.setattr(covariateCache, "assemblySequenceSources", badSeqSources)
        badCache = tmp_path / "bad_cache"
        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: length}, cacheDir=badCache
        ) as badCov:
            with pytest.raises(cc.SourceError, match="integrity") as seqErr:
                badCov.sequence(chrom, [0], [16], "GC")
        assert len(requests) == 2
        assert list(badCache.iterdir()) == []
        assert seqUrl in str(seqErr.value) and "hgdownload.soe.ucsc.edu" in str(seqErr.value)
        assert "sequence=..." in str(seqErr.value)
        out, err = capsys.readouterr()
        assert out == "" and "FAILED.\n" in err and "DONE." not in err and "Writing to cache:" not in err
        monkeypatch.setattr(covariateCache, "assemblySequenceSources", patchedSeqSources)
        monkeypatch.delenv("CCOUNTS_CACHE_DIR")

        # omit bundled sacCer3 mappability as in wheel install
        monkeypatch.setattr(covariates, "files", lambda pkg: tmp_path / "empty_pkg")

        # check allowDownload=False and CCOUNTS_OFFLINE block mappability download
        mapCache = tmp_path / "map_cache"
        with cc.GenomicCovariates(
            assembly,
            chromosomeSizes={chrom: length},
            cacheDir=mapCache,
            allowDownload=False,
        ) as offlineMapCov:
            with pytest.raises(cc.SourceError, match="offline"):
                offlineMapCov.mappability(chrom, [0, 100], [100, 500])
        assert len(requests) == 2

        monkeypatch.setenv("CCOUNTS_OFFLINE", "1")
        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: length}, cacheDir=mapCache
        ) as envOfflineMapCov:
            with pytest.raises(cc.SourceError, match="offline"):
                envOfflineMapCov.mappability(chrom, [0, 100], [100, 500])
        assert len(requests) == 2
        assert capsys.readouterr() == ("", "")
        monkeypatch.delenv("CCOUNTS_OFFLINE")

        # check mappability download, SHA-256 verification, and cache hit
        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: length}, cacheDir=mapCache
        ) as firstMapCov:
            mapFirst = firstMapCov.mappability(
                chrom, [0, 100], [100, 500], measure="uniqueStart"
            )
        assert len(requests) == 3
        np.testing.assert_array_equal(mapFirst, [0.0, 1.0])
        assert [entry.name for entry in mapCache.iterdir()] == [f"{assembly}.k50.npz"]
        out, err = capsys.readouterr()
        assert out == ""
        assert (
            f"Covariate mappability requires a mappability (.k50.npz) file "
            f"and none was specified...downloading from {mapUrl}\n"
            in err
        )
        assert f"{assembly}.k50.npz:" in err and "100%" in err
        assert f"DONE.\nWriting to cache: {mapCache / f'{assembly}.k50.npz'}\n" in err

        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: length}, cacheDir=mapCache
        ) as secondMapCov:
            mapSecond = secondMapCov.mappability(
                chrom, [0, 100], [100, 500], measure="uniqueStart"
            )
        assert len(requests) == 3
        np.testing.assert_array_equal(mapSecond, mapFirst)
        assert capsys.readouterr() == ("", "")

        # check XDG_CACHE_HOME places sequences and mappability in separate directories
        xdgCache = tmp_path / "xdg_cache"
        monkeypatch.setenv("XDG_CACHE_HOME", str(xdgCache))
        with cc.GenomicCovariates(assembly, chromosomeSizes={chrom: length}) as xdgCov:
            xdgGC = xdgCov.sequence(chrom, [0, 8], [8, 16], "GC")
            xdgMap = xdgCov.mappability(
                chrom, [0, 100], [100, 500], measure="uniqueStart"
            )
        assert len(requests) == 5
        np.testing.assert_array_equal(xdgGC, [0.5, 0.5])
        np.testing.assert_array_equal(xdgMap, [0.0, 1.0])
        assert (xdgCache / "ccounts" / "sequences" / f"{assembly}.2bit").is_file()
        assert (xdgCache / "ccounts" / "mappability" / f"{assembly}.k50.npz").is_file()

        with cc.GenomicCovariates(assembly, chromosomeSizes={chrom: length}) as xdgHitCov:
            np.testing.assert_array_equal(
                xdgHitCov.sequence(chrom, [0, 8], [8, 16], "GC"), xdgGC
            )
            np.testing.assert_array_equal(
                xdgHitCov.mappability(chrom, [0, 100], [100, 500], measure="uniqueStart"),
                xdgMap,
            )
        assert len(requests) == 5

        # check mappability digest mismatch leaves no target or temp file behind
        badMapSources = MappingProxyType(
            {
                assembly: covariateCache._CachedSource(
                    url=mapUrl, sha256="0" * 64, filename=f"{assembly}.k50.npz"
                )
            }
        )
        monkeypatch.setattr(covariateCache, "assemblyMappabilitySources", badMapSources)
        badMapCache = tmp_path / "bad_map_cache"
        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: length}, cacheDir=badMapCache
        ) as badMapCov:
            with pytest.raises(cc.SourceError, match="integrity") as mapErr:
                badMapCov.mappability(chrom, [0], [100])
        assert len(requests) == 6
        assert list(badMapCache.iterdir()) == []
        assert mapUrl in str(mapErr.value) and "mappability=..." in str(mapErr.value)
        assert "github.com/nolan-h-hamilton/ccounts" in str(mapErr.value)
    finally:
        server.shutdown()
        server.server_close()
