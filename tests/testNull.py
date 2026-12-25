from itertools import product
from unittest.mock import patch

import numpy as np
import pytest

import ccounts as cc
from ccounts.null import rowCorrelation, windowMean, windowSum


@pytest.mark.parametrize("method", ["circularShift", "blockBootstrap"])
def testSegmentedDraws(method):
    options = cc.NullOptions(method, blockSizeBins=3, drawCount=17, randomSeed=109)
    signal = np.arange(41, dtype=np.float32)[::2] - 3.5
    x = signal + 100 * np.arange(3, dtype=np.float32)[:, None]
    x.flags.writeable = False
    segments = [(0, 8), (10, 21)]
    fields = dict(options=options, segments=segments)
    single = np.stack(list(cc.iterNull(signal, **fields)))
    np.testing.assert_array_equal(single, list(cc.iterNull(signal[None, :], **fields)))
    assert single.shape == (17, 1, 21) and single.dtype == signal.dtype
    stream = np.random.default_rng(options.randomSeed).spawn(2)[1]
    if method == "blockBootstrap":
        starts = stream.choice(9, size=(17, 4))[:, 0]
    else:
        starts = -stream.integers(11, size=17) % 11
    fixed = cc.estimateNull(signal, windowMean(10, 11), **fields)
    np.testing.assert_array_equal(fixed.replicates[:, 0], signal[10 + starts])
    grouped = np.stack(list(cc.iterNull(x, rowGroups=("a", "b", "a"), **fields)))
    default = np.stack(list(cc.iterNull(x, **fields)))
    np.testing.assert_array_equal(grouped[:, 0], grouped[:, 2] - 200)
    assert np.any(grouped[:, 0] != grouped[:, 1] - 100)
    if method == "blockBootstrap":
        np.testing.assert_array_equal(default[:, 1:] - 100, default[:, :2])
    else:
        assert np.any(default[:, 0] != default[:, 2] - 200)
    draws = np.concatenate([grouped, default])
    assert np.all(draws[:, :, 8:10] == x[:, 8:10])
    for lo, hi in segments:
        # Recover the source bin from the row's arithmetic progression.
        source = (draws[:, :, lo:hi] - x[:, lo, None]) / 2
        bins = np.arange(hi - lo)
        if method == "circularShift":
            expected = (source[:, :, :1] + bins) % len(bins)
        else:
            starts = source[:, :, ::3]
            assert np.all((0 <= starts) & (starts + 3 <= len(bins)))
            expected = starts[:, :, bins // 3] + bins % 3
        np.testing.assert_array_equal(source, expected)

    def changes(drawMat):
        return np.abs(np.diff(drawMat, axis=1)).sum(axis=1)

    scores = cc.estimateNull(x, changes, rowGroups=("a", "b", "a"), **fields)
    expected = [[changes(draw[:, a:b]) for a, b in segments] for draw in grouped]
    np.testing.assert_array_equal(scores.replicates, expected)
    assert scores.regions == tuple(segments)

    constantVec = np.repeat([0, 12], 4)
    split = cc.estimateNull(
        constantVec,
        lambda mat: np.abs(np.diff(mat)).sum(),
        segments=[(0, 4), (4, 8)],
        options=options,
    )
    np.testing.assert_array_equal(split.replicates, np.zeros((options.drawCount, 2)))


def testDonorSupportAndScores():
    x = np.arange(24).reshape(2, 12)
    donors = np.array(
        [[1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1], [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1]],
        dtype=bool,
    )
    fields = dict(options=cc.NullOptions("blockBootstrap", 3, 25), donorBins=donors)
    draws = np.stack(list(cc.iterNull(x, **fields)))
    assert set(draws[:, 0, ::3].ravel()) == {1, 5}
    np.testing.assert_array_equal(draws[:, 0], draws[:, 1] - 12)
    assert np.any(np.diff(draws[:, 0, ::3], axis=1) == 0)
    independent = np.stack(list(cc.iterNull(x, rowGroups=[0, 1], **fields)))
    assert set(independent[:, 1, ::3].ravel() - 12) == {1, 5, 6, 7, 8, 9}
    for statistic, expected in (
        (np.mean, draws.mean(axis=(1, 2))),
        (windowSum(1, 5), draws[:, :, 1:5].sum(axis=2)),
        (windowMean(1, 5), draws[:, :, 1:5].mean(axis=2)),
        (rowCorrelation(), np.ones(25)),
    ):
        result = cc.estimateNull(x, statistic, **fields)
        np.testing.assert_allclose(result.replicates, expected)


@pytest.mark.parametrize("offset", [0, 2**53])
def testCorrelationShifts(offset):
    x = np.array([[0, 0, 1], [1, 1, 2]]) + offset
    corr = rowCorrelation()
    opts = cc.NullOptions(drawCount=20)
    joint = cc.estimateNull(x, corr, rowGroups=(0, 0), options=opts)
    np.testing.assert_array_equal(joint.replicates, 1)
    assert joint.tailProbability(corr(x)) == 1
    independent = cc.estimateNull(x, corr, options=opts)
    np.testing.assert_allclose(np.unique(independent.replicates), [-0.5, 1])


@pytest.mark.parametrize("n", [25, 999])
def testQuantileBoundaries(n):
    scores = np.arange(n)
    result = cc.EmpiricalNull(scores[::-1])
    q = result.cdf(scores)
    np.testing.assert_array_equal(result.quantile(q[:, None]), scores[:, None])
    below = np.nextafter(q, 0)
    np.testing.assert_array_equal(result.quantile(below), scores)
    above = np.nextafter(q[:-1], 1)
    np.testing.assert_array_equal(result.quantile(above), scores[1:])
    assert result.quantile(0) == 0
    with pytest.raises(ValueError):
        result.quantile([0, np.nan])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def testFloatingDeviations(dtype):
    base = 2 ** (np.finfo(dtype).nmant + 1)
    x = np.array([base - 100, base, base + 2, base + 10], dtype=dtype)
    limit = np.finfo(dtype).max
    result = cc.EmpiricalNull(np.column_stack((x, np.full_like(x, limit))))
    np.testing.assert_array_equal(result.MAD, [5, 0])
    assert result.median[1] == limit


def testExactTails():
    base = 2.0**53
    tied = [-base - 4, -base - 4, -3, -1, base - 1, base]
    assert cc.EmpiricalNull(tied).MAD == base + 2
    assert cc.EmpiricalNull([0.1, 0.2, 0.8, 0.9]).MAD == 0.35

    x = np.array([0, 0, 1, 4])
    shifts = [np.roll(x, j) for j in range(len(x))]
    scores = np.array([a @ b for a, b in product(shifts, repeat=2)])
    result = cc.EmpiricalNull(scores)
    assert result.median == np.median(scores)
    assert result.MAD == np.median(abs(scores - result.median))
    q = np.arange(1, len(scores) + 1) / len(scores)
    np.testing.assert_array_equal(result.quantile(q), np.sort(scores))
    values = np.arange(-1, 20)
    lo = (scores[:, None] <= values).mean(axis=0)
    hi = (scores[:, None] >= values).mean(axis=0)
    np.testing.assert_array_equal(result.cdf(values), lo)
    np.testing.assert_array_equal(result.tailProbability(values), hi)
    result = cc.EmpiricalNull(np.column_stack([scores, -scores]))
    np.testing.assert_array_equal(result.cdf(values[:, None])[:, 0], lo)
    np.testing.assert_array_equal(result.tailProbability(values[:, None])[:, 0], hi)
    for i, t in enumerate(values):
        assert np.all(
            result.tailProbability([t, -t], alternative="twoSided")
            == min(1, 2 * lo[i], 2 * hi[i])
        )

    opts = cc.NullOptions(drawCount=20)
    signalVec = np.array([0.1, 0.2, 0.3, 0.2, 0.1])
    limitsVec = np.array([-(2**63), 2**63 - 1])
    assert cc.EmpiricalNull(limitsVec).median == -0.5
    assert windowMean(0, 2)(limitsVec).item() == -0.5
    rows = np.array([[1e17, 1, -1e17], [1e17, -1e17, 3]])
    np.testing.assert_array_equal(windowSum(0, 3)(rows[:, ::-1]), [1, 3])
    for statistic, expected in ((windowSum(0, 3), 0.6), (windowMean(0, 3), 0.6 / 3)):
        result = cc.estimateNull(signalVec[:3], statistic, options=opts)
        np.testing.assert_array_equal(result.replicates, expected)
        assert result.tailProbability(expected).item() == 1

    pairVec = np.array([2**53, 2**53 + 1])
    result = cc.estimateNull(pairVec, lambda a: a[0, 0], options=opts)
    expectedVec = np.array([a[0, 0] for a in cc.iterNull(pairVec, options=opts)])
    np.testing.assert_array_equal(result.replicates, expectedVec, strict=True)
    assert result.cdf(pairVec[0]) == np.mean(expectedVec == pairVec[0])
    assert result.tailProbability(pairVec[1]) == np.mean(expectedVec == pairVec[1])


@pytest.mark.parametrize(
    "dtype,queryDType", [(np.int64, np.uint64), (np.uint64, np.int64)]
)
def testIntegerWindowsAndTails(dtype, queryDType):
    scoreVec = np.arange(3, dtype=dtype) + 2**53
    result = cc.EmpiricalNull(scoreVec)
    assert result.median.dtype == dtype
    assert result.median.item() == 2**53 + 1
    assert result.MAD == 1
    assert cc.EmpiricalNull(scoreVec[:2]).MAD == 0.5
    queryVec = scoreVec[:2].astype(queryDType)
    assert result.cdf(queryVec[0]) == 1 / 3
    assert result.tailProbability(queryVec[1]) == 2 / 3
    np.testing.assert_array_equal(result.cdf(queryVec), [1 / 3, 2 / 3])
    np.testing.assert_array_equal(result.tailProbability(queryVec), [1, 2 / 3])
    outside = np.array([2**63 if dtype == np.int64 else -1], dtype=queryDType)
    assert result.cdf(outside).item() == (dtype == np.int64)
    assert result.tailProbability(outside, alternative="twoSided").item() == 0
    for realType in (float, np.longdouble):
        assert result.cdf(realType(2**53)) == 1 / 3
    np.testing.assert_array_equal(result.cdf([0.5, float(2**53)]), [0, 1 / 3])
    np.testing.assert_array_equal(result.cdf([0.5, scoreVec[1]]), [0, 2 / 3])
    floating = cc.EmpiricalNull(scoreVec[::2].astype(float))
    assert floating.tailProbability(scoreVec[1]) == 0.5
    np.testing.assert_array_equal(floating.tailProbability(scoreVec), [1, 0.5, 0.5])

    smallType = np.int8 if dtype == np.int64 else np.uint8
    smallVec = np.arange(2, dtype=smallType)
    single = windowMean(1, 2)
    np.testing.assert_array_equal(single(smallVec), smallVec[1:], strict=True)
    np.testing.assert_array_equal(single(scoreVec), scoreVec[1:2], strict=True)
    rows = np.array([[2**53, 1, 0], [2**53, 0, 1]], dtype=dtype)
    np.testing.assert_array_equal(windowMean(0, 3)(rows), (2**53 + 1) / 3)
    limit = int(np.iinfo(dtype).max)
    full = np.full((2, 2), limit, dtype=dtype)
    np.testing.assert_array_equal(windowMean(0, 2)(full), float(limit))
    total = windowSum(0, 2)
    assert total(np.array([2**53, 1], dtype=dtype)).item() == 2**53 + 1
    with pytest.raises(cc.NumericalError):
        total(np.array([np.iinfo(dtype).max, 1], dtype=dtype))


@pytest.mark.parametrize("method", ["circularShift", "blockBootstrap"])
def testRegionalNulls(countSources, method):
    grid = cc.GridSpec({"chr1": 115}, binSizeBP=5)
    specs = [
        cc.SourceSpec(countSources[name], "FRAGMENTS", name)
        for name in ("events", "barcodes")
    ]
    opts = cc.NullOptions(method, 3, 8)
    kwargs = dict(
        options=opts,
        sampleIDs=("barcodes", "events"),
        excludeRanges={"chr1": [(46, 53)]},
    )
    with cc.openSources(specs, grid) as reader:
        with patch.object(reader, "readRegion", wraps=reader.readRegion) as read:
            stream = reader.iterNull(**kwargs)
            assert read.call_count == 0
            draws = [next(stream) for _ in range(opts.drawCount)]
            assert read.call_count == 1
            draws.extend(stream)
            assert read.call_count == 2
        assert len(draws) == 16
        assert all(d.sampleIDs == kwargs["sampleIDs"] for d in draws)

        def differences(drawMat):
            return np.diff(drawMat, axis=1).sum(axis=1)

        scores = reader.estimateNull(differences, **kwargs)
        assert scores.regions == (("chr1", 0, 45), ("chr1", 55, 115))
        assert scores.sampleIDs == kwargs["sampleIDs"]
        expected = np.asarray([differences(d.values) for d in draws]).reshape(2, 8, 2)
        np.testing.assert_array_equal(scores.replicates, expected.transpose(1, 0, 2))
        totals = reader.estimateNull(differences, combine=np.add, **kwargs)
        np.testing.assert_array_equal(totals.replicates, expected.sum(axis=0))
        whole = reader.readRegion("chr1", 0, 115, sampleIDs=kwargs["sampleIDs"])
        actual = cc.estimateNull(
            whole, differences, options=opts, excludeRanges=kwargs["excludeRanges"]
        )
        assert actual.regions == scores.regions
        np.testing.assert_array_equal(actual.replicates, scores.replicates)
        matrix = cc.estimateNull(
            whole.values, differences, options=opts, segments=[(0, 9), (11, 23)]
        )
        np.testing.assert_array_equal(matrix.replicates, actual.replicates)

        region = ("chr1", 5, 115)
        block = reader.readRegion(*region, sampleIDs=kwargs["sampleIDs"])
        fields = dict(options=opts, excludeRanges=kwargs["excludeRanges"])
        for statistic in (windowMean(0, 2), windowSum(10, 13)):
            expected = cc.estimateNull(block, statistic, **fields)
            result = reader.estimateNull(statistic, regions=[region], **kwargs)
            np.testing.assert_array_equal(result.replicates, expected.replicates)
        for statistic in (windowSum(8, 10), windowMean(7, 9)):
            with pytest.raises(cc.InputError):
                reader.estimateNull(statistic, regions=[region], **kwargs)
            with pytest.raises(cc.InputError):
                cc.estimateNull(block, statistic, **fields)

        def scoreWithMixedDTypes(drawMat):
            binCount = drawMat.shape[1]
            return 1 if binCount == 9 else 1.0

        with pytest.raises(cc.InputError):
            reader.estimateNull(scoreWithMixedDTypes, **kwargs)
        with pytest.raises(cc.InputError):
            cc.estimateNull(whole, scoreWithMixedDTypes, **fields)

        regions = [("chr1", 0, 45), ("chr1", 45, 115)]
        with pytest.raises(cc.InputError):
            reader.estimateNull(windowSum(0, 2), regions=regions, **kwargs)
        with pytest.raises(cc.InputError):
            cc.estimateNull(block, windowSum(0, 2), excludeRanges={"chr1": [(0, 115)]})

        split = reader.estimateNull(
            np.mean,
            regions=[("chr1", 0, 45), ("chr1", 45, 50), ("chr1", 50, 115)],
            options=opts,
            excludeRanges={"chr1": [(42, 53)]},
        )
        assert split.regions == (("chr1", 0, 40), ("chr1", 55, 115))

        if method == "blockBootstrap":
            donorVec = np.arange(23) >= 14
            for statistic in (windowSum(12, 14), windowMean(14, 17)):
                expected = reader.estimateNull(
                    statistic,
                    donorBins=lambda b: donorVec[b.startBP // 5 : b.endBP // 5],
                    **kwargs,
                ).replicates
                for data, selection in (
                    (whole, dict(excludeRanges=kwargs["excludeRanges"])),
                    (whole.values, dict(segments=[(0, 9), (11, 23)])),
                ):
                    result = cc.estimateNull(
                        data, statistic, donorBins=donorVec, options=opts, **selection
                    )
                    np.testing.assert_array_equal(result.replicates, expected)

            fields = dict(options=opts, segments=[(0, 2), (2, 9), (11, 23)])
            np.testing.assert_array_equal(
                list(cc.iterNull(whole.values, **fields)),
                list(cc.iterNull(whole, **fields)),
            )
            for data in (whole, whole.values):
                with pytest.raises(cc.EstimateError):
                    next(cc.iterNull(data, options=opts, segments=[(0, 2)]))


def testAssemblyAndDonorBoundaries(countSources):
    sizes = {"chr1": cc.assemblyChromosomeSizes["hg38"]["chr1"]}
    source = cc.SourceSpec(countSources["events"], "FRAGMENTS", "s")
    regions = [
        ("chr1", 585000, 645000),
        ("chr1", 93933000, 93945000),
        ("chr1", 130980000, 131020000),
    ]
    with cc.openSources([source], cc.GridSpec(sizes, 50)) as reader:
        result = reader.estimateNull(
            np.mean,
            regions=regions,
            options=cc.NullOptions("blockBootstrap", drawCount=3),
            donorBins=lambda block: np.arange(block.values.shape[1]) < 64,
        )
        assert result.regions == (
            ("chr1", 586000, 628900),
            ("chr1", 635150, 645000),
            ("chr1", 93933000, 93936350),
            ("chr1", 93937850, 93945000),
        )
        np.testing.assert_array_equal(result.replicates, np.zeros((3, 4)))
        with pytest.raises(cc.EstimateError):
            next(reader.iterNull(regions[-1:]))


def testChromosomeRegions(tmp_path):
    raw = tmp_path / "signal.bedGraph"
    raw.write_text("a\t0\t13\t10\nb\t0\t15\t-9\nb\t15\t40\t-2\n")
    path = cc.prepareIndex(raw, "BEDGRAPH", targetPath=tmp_path / "signal.bg.gz")
    options = cc.NullOptions(drawCount=9)
    grid = cc.GridSpec({"a": 13, "b": 40}, 5)
    with cc.openSources([cc.SourceSpec(path, "BEDGRAPH", "s")], grid) as reader:
        draws = list(reader.iterNull(options=options))
        assert all(d.endBP == 10 and np.all(d.values == 10) for d in draws[:9])
        scores = reader.estimateNull(np.mean, options=options)
        assert scores.regions == (("a", 0, 10), ("b", 0, 40))
        np.testing.assert_allclose(scores.replicates, np.tile([10, -37 / 8], (9, 1)))


def testInvalidRequests():
    for fields in (
        dict(method="shift"),
        dict(drawCount=0),
        dict(blockSizeBins=True),
        dict(randomSeed=-1),
    ):
        with pytest.raises(cc.InputError):
            cc.NullOptions(**fields)
    x = np.ones(8)
    scores = iter((1, 1.0))
    with pytest.raises(cc.InputError):
        cc.estimateNull(x, lambda a: next(scores), options=cc.NullOptions(drawCount=2))
    for fields in (
        dict(rowGroups=[1, 2]),
        dict(segments=[(0, 5), (4, 8)]),
        dict(segments=[(-1, 2)]),
        dict(donorBins=x > 0),
        dict(options=cc.NullOptions("blockBootstrap", 2), donorBins=x),
    ):
        with pytest.raises(cc.InputError):
            next(cc.iterNull(x, **fields))
    with pytest.raises(cc.EstimateError):
        next(
            cc.iterNull(
                x,
                options=cc.NullOptions("blockBootstrap", 2),
                donorBins=np.arange(8) % 2 == 0,
            )
        )
    for statistic in (windowSum(2, 6), rowCorrelation()):
        with pytest.raises(cc.InputError):
            cc.estimateNull(x, statistic, segments=[(0, 4), (4, 8)])
    with pytest.raises(cc.NumericalError):
        cc.estimateNull(np.full((2, 100), 0.1), rowCorrelation())


def _writeMinimalTwoBit(path, chrom, sequence):
    import struct

    codeMap = {"T": 0, "C": 1, "A": 2, "G": 3}
    nameBytes = chrom.encode("ascii")
    offset = 16 + 1 + len(nameBytes) + 4
    packed = bytearray((len(sequence) + 3) // 4)
    for pos, ch in enumerate(sequence.upper()):
        packed[pos >> 2] |= codeMap[ch] << (6 - 2 * (pos & 3))
    header = struct.pack("<4I", 0x1A412743, 0, 1, 0)
    index = struct.pack("B", len(nameBytes)) + nameBytes + struct.pack("<I", offset)
    record = struct.pack("<4I", len(sequence), 0, 0, 0) + bytes(packed)
    path.write_bytes(header + index + record)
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


def testCovariateStratifiedNulls(tmp_path):
    assembly = "sacCer3"
    chrom = "chrI"
    chromLen = cc.assemblyChromosomeSizes[assembly][chrom]
    binSize = 10
    nBins = 80
    regionStart = 2000
    regionEnd = regionStart + nBins * binSize
    width = 4

    # build alternating high and low GC sequence blocks over [2000, 2800)
    gcBlocks = []
    for blockIdx in range(nBins // width):
        unit = "GGCC" if blockIdx % 2 == 0 else "AATT"
        gcBlocks.append(unit * (width * binSize // 4))
    regionSeq = "".join(gcBlocks)
    fullSeq = "A" * regionStart + regionSeq + "A" * (chromLen - regionEnd)
    twoBitPath = _writeMinimalTwoBit(tmp_path / "sac.2bit", chrom, fullSeq)

    # build local mappability map with alternating unique runs over [2000, 2800)
    mappabilityPath = _writeMappabilityNpz(
        tmp_path / "sac.k50.npz",
        {chrom: [regionStart, 200, 200, 200, chromLen - (regionStart + 600)]},
    )

    # build CNV track with two levels across [2000, 2800)
    midBP = regionStart + (nBins // 2) * binSize
    cnvPath = tmp_path / "cnv.bedGraph"
    cnvPath.write_text(
        f"{chrom}\t{regionStart}\t{midBP}\t1.0\n{chrom}\t{midBP}\t{regionEnd}\t3.0\n",
        encoding="utf-8",
    )

    # encode bin index i as 10 + i in signal bedGraph
    signalPath = tmp_path / "signal.bedGraph"
    signalPath.write_text(
        "".join(
            f"{chrom}\t{regionStart + i * binSize}\t{regionStart + (i + 1) * binSize}\t{10 + i}\n"
            for i in range(nBins)
        ),
        encoding="utf-8",
    )
    indexedSignal = cc.prepareIndex(
        signalPath, "BEDGRAPH", targetPath=tmp_path / "signal.bg.gz"
    )

    grid = cc.GridSpec({chrom: chromLen}, binSizeBP=binSize)
    options = cc.NullOptions("blockBootstrap", blockSizeBins=width, drawCount=15, randomSeed=17)

    with (
        cc.GenomicCovariates(
            assembly,
            chromosomeSizes={chrom: chromLen},
            mappability=mappabilityPath,
            sequence=twoBitPath,
            tracks={"cnv": cnvPath},
            allowDownload=False,
        ) as cov,
        cc.openSources([cc.SourceSpec(indexedSignal, "BEDGRAPH", "s")], grid) as reader,
    ):
        block = reader.readRegion(chrom, regionStart, regionEnd)
        # check both quantile integer bins and explicit edge maps
        configs = (
            cc.CovariateStrata(cov, ["mappability", "GC", "cnv"], bins=2),
            cc.CovariateStrata(
                cov,
                {
                    "map": cc.MappabilityQuery("multiRead"),
                    "gc": cc.SequenceQuery("GC"),
                    "cnv": cc.TrackQuery("cnv", stat="mean"),
                },
                bins={"map": 2, "gc": [0.5], "cnv": [2.0]},
            ),
        )
        for strataSpec in configs:
            blockDraws = np.stack(list(cc.iterNull(block, options=options, strata=strataSpec)))
            readerDraws = np.stack(
                [
                    d.values
                    for d in reader.iterNull(
                        regions=[(chrom, regionStart, regionEnd)],
                        options=options,
                        strata=strataSpec,
                    )
                ]
            )
            np.testing.assert_array_equal(blockDraws, readerDraws)

            # compute reference source and target strata over [regionStart, regionEnd)
            nDonors = nBins - width + 1
            donorStarts = regionStart + np.arange(nDonors, dtype=np.int64) * binSize
            donorEnds = donorStarts + width * binSize
            queried = cov.query(chrom, donorStarts, donorEnds, strataSpec.features)
            featureNames = (
                tuple(strataSpec.features.keys())
                if isinstance(strataSpec.features, dict)
                or hasattr(strataSpec.features, "keys")
                else strataSpec.features
            )
            donorLabels = np.zeros(nDonors, dtype=np.int64)
            radix = 1
            for name in featureNames:
                vals = np.asarray(queried[name], dtype=np.float64)
                spec = (
                    strataSpec.bins.get(name, 4)
                    if hasattr(strataSpec.bins, "get")
                    else strataSpec.bins
                )
                if isinstance(spec, int):
                    edges = np.unique(
                        np.quantile(vals, np.linspace(0.0, 1.0, spec + 1)[1:-1])
                    )
                else:
                    edges = np.asarray(spec, dtype=np.float64)
                donorLabels += np.searchsorted(edges, vals, side="right") * radix
                radix *= edges.size + 1

            targetIdx = np.arange(0, nBins, width)
            for draw in blockDraws:
                chosenStarts = np.rint(draw[0, ::width] - 10).astype(np.int64)
                np.testing.assert_array_equal(
                    donorLabels[chosenStarts], donorLabels[targetIdx]
                )

            blockEst = cc.estimateNull(block, np.mean, options=options, strata=strataSpec)
            readerEst = reader.estimateNull(
                np.mean,
                regions=[(chrom, regionStart, regionEnd)],
                options=options,
                strata=strataSpec,
            )
            np.testing.assert_allclose(blockEst.replicates, blockDraws.mean(axis=(1, 2)))
            np.testing.assert_array_equal(blockEst.replicates, readerEst.replicates)

        # check partial last target block when length is not a multiple of width
        partialBlock = reader.readRegion(chrom, regionStart, regionEnd - 2 * binSize)
        partialDraws = list(
            cc.iterNull(
                partialBlock,
                options=options,
                strata=cc.CovariateStrata(cov, ["GC", "cnv"], bins={"GC": [0.5], "cnv": [2.0]}),
            )
        )
        assert len(partialDraws) == options.drawCount
        assert partialDraws[0].shape == (1, nBins - 2)

        # check skewed boolean mask stratification via MaskQuery(mode='any')
        roiMask = {chrom: [(regionStart, regionStart + 2 * width * binSize)]}
        with cc.GenomicCovariates(
            assembly, chromosomeSizes={chrom: chromLen}, masks={"roi": roiMask}
        ) as maskCov:
            boolStrata = cc.CovariateStrata(
                maskCov, {"roi": cc.MaskQuery("roi", mode="any")}, bins=4
            )
            boolDraws = np.stack(list(cc.iterNull(block, options=options, strata=boolStrata)))
            nDonors = nBins - width + 1
            donorStarts = regionStart + np.arange(nDonors, dtype=np.int64) * binSize
            donorAny = maskCov.mask(chrom, donorStarts, donorStarts + width * binSize, "roi", mode="any")
            targetIdx = np.arange(0, nBins, width)
            assert bool(donorAny[targetIdx].any()) and not bool(donorAny[targetIdx].all())
            for draw in boolDraws:
                chosenStarts = np.rint(draw[0, ::width] - 10).astype(np.int64)
                np.testing.assert_array_equal(donorAny[chosenStarts], donorAny[targetIdx])


def testBlockStrataDiscreteArraysAndReaderCallable(tmp_path):
    x = np.vstack([np.arange(24, dtype=np.float64), np.arange(24, dtype=np.float64) + 100])
    x3 = np.vstack([x, np.arange(24, dtype=np.float64) + 200])
    options = cc.NullOptions("blockBootstrap", blockSizeBins=4, drawCount=20, randomSeed=5)

    # check BlockStrata 1D with excluded negative entries
    targetStrata = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)
    donorStrata = np.full(21, -1, dtype=np.int64)
    donorStrata[[0, 2]] = 0
    donorStrata[[12, 16]] = 1
    bs = cc.BlockStrata(targetStrata, donorStrata)
    draws = np.stack(list(cc.iterNull(x, options=options, strata=bs)))
    starts = draws[:, 0, ::4].astype(np.int64)
    assert set(starts[:, 0::2].ravel()).issubset({0, 2})
    assert set(starts[:, 1::2].ravel()).issubset({12, 16})

    # check discrete 1D integer strata array with donorBins and statistics
    discrete1D = np.array([0] * 12 + [1] * 12, dtype=np.int64)
    donorBins = np.ones(24, dtype=bool)
    donorBins[0] = False
    draws1D = np.stack(
        list(cc.iterNull(x, options=options, donorBins=donorBins, strata=discrete1D))
    )
    starts1D = draws1D[:, 0, ::4].astype(np.int64)
    assert set(starts1D[:, :3].ravel()).issubset(set(range(1, 9)))
    assert set(starts1D[:, 3:].ravel()).issubset(set(range(12, 21)))
    estMean = cc.estimateNull(
        x, windowMean(0, 8), options=options, donorBins=donorBins, strata=discrete1D
    )
    np.testing.assert_allclose(estMean.replicates, draws1D[:, :, 0:8].mean(axis=2))
    estCorr = cc.estimateNull(
        x, rowCorrelation(), options=options, donorBins=donorBins, strata=discrete1D
    )
    np.testing.assert_allclose(estCorr.replicates, np.ones(options.drawCount))

    # check discrete 2D strata array with rowGroups
    discrete2D = np.vstack([discrete1D, np.array([1] * 12 + [0] * 12, dtype=np.int64), discrete1D])
    draws2D = np.stack(
        list(cc.iterNull(x3, options=options, rowGroups=("a", "b", "a"), strata=discrete2D))
    )
    np.testing.assert_array_equal(draws2D[:, 0], draws2D[:, 2] - 200)
    rowBStarts = (draws2D[:, 1, ::4] - 100).astype(np.int64)
    assert set(rowBStarts[:, :3].ravel()).issubset(set(range(0, 9)))
    assert set(rowBStarts[:, 3:].ravel()).issubset(set(range(12, 21)))
    with pytest.raises(cc.InputError):
        next(cc.iterNull(x3, options=options, rowGroups=("a", "a", "b"), strata=discrete2D))

    # check function strata on Reader with donorBins
    raw = tmp_path / "r.bedGraph"
    raw.write_text("".join(f"chr1\t{i * 10}\t{(i + 1) * 10}\t{i}\n" for i in range(24)))
    bgPath = cc.prepareIndex(raw, "BEDGRAPH", targetPath=tmp_path / "r.bg.gz")
    grid = cc.GridSpec({"chr1": 240}, binSizeBP=10)
    with cc.openSources([cc.SourceSpec(bgPath, "BEDGRAPH", "s")], grid) as reader:
        readerDraws = list(
            reader.iterNull(
                options=options,
                donorBins=lambda b: np.arange(b.values.shape[1]) != 0,
                strata=lambda b: (np.arange(b.values.shape[1]) >= 12).astype(np.int64),
            )
        )
        rStarts = np.stack([d.values[0, ::4] for d in readerDraws]).astype(np.int64)
        assert set(rStarts[:, :3].ravel()).issubset(set(range(1, 9)))
        assert set(rStarts[:, 3:].ravel()).issubset(set(range(12, 21)))


def testStratifiedNullEdgeCasesAndErrors(tmp_path):
    sizes = {"chr1": 240}
    constTrack = tmp_path / "const.bedGraph"
    constTrack.write_text("chr1\t0\t240\t2.0\n", encoding="utf-8")

    # leave [0, 40) empty so first target block has NaN mean
    targetNanTrack = tmp_path / "target_nan.bedGraph"
    targetNanTrack.write_text("chr1\t40\t240\t1.0\n", encoding="utf-8")

    # leave [10, 50) empty so source start 1 has NaN while target blocks stay finite
    donorNanTrack = tmp_path / "donor_nan.bedGraph"
    donorNanTrack.write_text(
        "chr1\t0\t10\t1.0\nchr1\t50\t120\t1.0\nchr1\t120\t240\t3.0\n",
        encoding="utf-8",
    )

    grid = cc.GridSpec(sizes, binSizeBP=10)
    rawBlock = cc.CountBlock(
        values=np.arange(24, dtype=np.float64)[None, :],
        sampleIDs=("s",),
        grid=grid,
        chromosome="chr1",
        startBP=0,
        endBP=240,
        units=("count",),
        countModes=("coverage",),
    )
    options = cc.NullOptions("blockBootstrap", blockSizeBins=4, drawCount=15, randomSeed=9)

    with cc.GenomicCovariates(
        chromosomeSizes=sizes,
        tracks={
            "const": constTrack,
            "targetNan": targetNanTrack,
            "donorNan": donorNanTrack,
        },
    ) as cov:
        # drop repeated quantile edges for constant covariates
        constDraws = list(
            cc.iterNull(
                rawBlock,
                options=options,
                strata=cc.CovariateStrata(cov, ["const"], bins=4),
            )
        )
        assert len(constDraws) == options.drawCount

        # exclude source starts with NaN covariate while keeping valid targets
        donorNanDraws = np.stack(
            list(
                cc.iterNull(
                    rawBlock,
                    options=options,
                    strata=cc.CovariateStrata(cov, ["donorNan"], bins={"donorNan": [2.0]}),
                )
            )
        )
        chosen = donorNanDraws[:, 0, ::4].astype(np.int64)
        assert 1 not in set(chosen.ravel())

        # reject target blocks with NaN covariate
        with pytest.raises(cc.EstimateError):
            next(
                cc.iterNull(
                    rawBlock,
                    options=options,
                    strata=cc.CovariateStrata(cov, ["targetNan"], bins=2),
                )
            )

        # reject strata with fewer eligible blocks than minDonorsPerStratum
        with pytest.raises(cc.EstimateError):
            next(
                cc.iterNull(
                    rawBlock,
                    options=options,
                    strata=cc.CovariateStrata(cov, ["const"], bins=1, minDonorsPerStratum=50),
                )
            )

        # reject CovariateStrata on plain array input
        with pytest.raises(cc.InputError):
            next(
                cc.iterNull(
                    rawBlock.values,
                    options=options,
                    strata=cc.CovariateStrata(cov, ["const"], bins=2),
                )
            )

        # reject strata under circularShift
        shiftOpts = cc.NullOptions("circularShift", blockSizeBins=4, drawCount=5)
        for badStrata in (
            np.zeros(24, dtype=np.int64),
            cc.BlockStrata(np.zeros(6, dtype=np.int64), np.zeros(21, dtype=np.int64)),
            cc.CovariateStrata(cov, ["const"], bins=2),
        ):
            with pytest.raises(cc.InputError):
                next(cc.iterNull(rawBlock, options=shiftOpts, strata=badStrata))

        rawSig = tmp_path / "sig.bedGraph"
        rawSig.write_text("".join(f"chr1\t{i * 10}\t{(i + 1) * 10}\t{i}\n" for i in range(24)))
        bgSig = cc.prepareIndex(rawSig, "BEDGRAPH", targetPath=tmp_path / "sig.bg.gz")
        with cc.openSources([cc.SourceSpec(bgSig, "BEDGRAPH", "s")], grid) as reader:
            with pytest.raises(cc.InputError):
                next(
                    reader.iterNull(
                        options=shiftOpts,
                        strata=cc.CovariateStrata(cov, ["const"], bins=2),
                    )
                )

