from dataclasses import asdict, replace
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.stats import binom, norm

import ccounts as cc
from ccounts import _native
from ccounts.lengthScale import _histogramIJ, _musicCorrectMappabilityCounts


def testNumericalKernels():
    for signal in (
        np.array([3, 1, 1, 9, 0, 7, 2], dtype=float),
        np.array([5.0]),
        np.array([5.0, 1.0]),
        np.full(4, 2.0),
        np.arange(10, dtype=float)[::-1].copy(),
    ):
        values, indices = np.unique(signal, return_inverse=True)

        for width in (1, 3, 7, 15):
            reference = [
                np.sort(
                    signal[
                        max(0, i - width // 2) : min(len(signal), i + width // 2 + 1)
                    ]
                )[
                    len(
                        signal[
                            max(0, i - width // 2) : min(
                                len(signal), i + width // 2 + 1
                            )
                        ]
                    )
                    // 2
                ]
                for i in range(len(signal))
            ]

            np.testing.assert_array_equal(
                _native.musicMedianProfile(indices, values, width), reference
            )

    countsO, countsE = np.array([0, 1, 4, 2000]), np.array([0, 0, 2, 0])

    tails = _native.musicBinomialLogTail(countsO, countsE)

    np.testing.assert_allclose(
        tails[:3],
        binom.logsf(countsO[:3] - 1, countsO[:3] + countsE[:3], 0.5),
        atol=1e-14,
    )
    assert tails[-1] == -2000 * np.log(2)

    histograms, widths = np.array([[2, 1, 1, 1], [4, 0, 1, 0], [4, 0, 0, 0]]), np.array(
        [100, 300, 900]
    )

    for summaryFunction in (np.mean, np.average):
        summaries, influences, supportedBlocks = _histogramIJ(
            histograms[None, :, :], widths, summaryFunction
        )
        for row in (0, 1):
            assert summaries[row] == pytest.approx(
                np.mean(np.log(np.repeat(widths, histograms[row, 1:])))
            )
        assert supportedBlocks.tolist() == [1, 1, 0]
        np.testing.assert_allclose(influences, 0, atol=1e-8)


def weightedRMS(values, *, weights):
    assert np.sum(weights) == pytest.approx(1)
    return np.sqrt(np.average(np.square(values), weights=weights))


@pytest.mark.parametrize(
    "summaryFunction,confidenceLevel", [(np.mean, 0.8), (weightedRMS, 0.95)]
)
def testFrozenDetectorAndIJ(caplog, summaryFunction, confidenceLevel):
    counts = np.zeros((4, 5, 200), dtype=np.int64)

    for block in range(4):
        counts[block, :3] = 1
        for start in (20, 120):
            counts[block, 0, start : start + 4 + 2 * block] = 20
            counts[block, 2, start : start + 10 * (block + 2)] = 20
        counts[block, 1] = counts[block, 0]
    counts[0, 4] = counts[0, 0]
    saved = counts.copy()
    regions = [("chr1", start, start + 20000) for start in (1000, 0, 500, 100)]
    options = cc.LengthScaleOptions(
        method="music",
        blockWidthBP=20000,
        scaleStartBP=None,
        scaleFactor=1.5,
        pValueWindowBP=1500,
        returnProfiles=True,
        confidenceLevel=confidenceLevel,
    )
    assert options.filterType == "median"

    with caplog.at_level(logging.INFO, logger="ccounts.lengthScale"):
        result = cc.estimateLengthScaleCounts(
            counts,
            100,
            sampleIDs=("narrow", "copy", "wide", "empty", "rare"),
            options=options,
            regions=regions,
            **(
                {}
                if summaryFunction is np.mean
                else {"summaryFunction": summaryFunction}
            ),
        )

    rows = result["sampleResults"]

    if summaryFunction is np.mean:
        narrowLog = (8 * np.log(700) + 12 * np.log(1100) + 36 * np.log(1500)) / 56
        wideLog = (
            20 * np.log(3500)
            + 30 * np.log(5100)
            + 33 * np.log(7700)
            + 93 * np.log(11500)
            + 104 * np.log(17300)
        ) / 280
        expectedLog = np.array([narrowLog, narrowLog, wideLog, np.log(700)])
        np.testing.assert_allclose(
            [rows[index]["logScale"] for index in (0, 1, 2, 4)], expectedLog
        )
        np.testing.assert_allclose(
            [rows[index]["scaleBP"] for index in (0, 1, 2, 4)], np.exp(expectedLog)
        )
    assert rows[3]["scaleBP"] is rows[3]["logScale"] is None
    assert [r["supportedBinCount"] for r in rows] == [56, 56, 280, 0, 8]
    assert all(not {"q50BP", "q75BP", "q90BP"}.intersection(row) for row in rows)
    assert result["settings"]["summaryFunction"] == (
        "mean" if summaryFunction is np.mean else "custom"
    )
    assert result["settings"]["CIMethod"] == "IJLogNormal"
    assert result["settings"]["regions"] == [list(region) for region in regions]
    assert "bootstrapReplicates" not in result["settings"]
    assert rows[0]["histogramCounts"] == [744, 0, 0, 8, 12, 36, 0, 0, 0, 0, 0, 0]
    assert rows[2]["histogramCounts"] == [520, 0, 0, 0, 0, 0, 0, 20, 30, 33, 93, 104]

    influences = []
    criticalValue = norm.isf((1 - confidenceLevel) / 2)
    for row in rows:
        profile = np.asarray(row["largestSupportBP"])
        supported = profile[profile > 0]
        np.testing.assert_array_equal(
            np.sum(row["blockHistogramCounts"], axis=0), row["histogramCounts"]
        )
        assert not any("bootstrap" in key or "Bootstrap" in key for key in row)
        assert not {"conditionalCILowerBP", "conditionalCIUpperBP"}.intersection(row)
        if not len(supported):
            assert row["CIStatus"] == "noSupport"
            assert row["logScale"] is row["logSE"] is row["blockInfluenceLog"] is None
            influences.append(None)
            continue
        logSupported = np.log(supported)
        logPoint = (
            np.mean(logSupported)
            if summaryFunction is np.mean
            else np.sqrt(np.mean(np.square(logSupported)))
        )
        assert row["logScale"] == pytest.approx(logPoint)
        assert row["scaleBP"] == pytest.approx(np.exp(logPoint))
        blockCounts = np.count_nonzero(profile, axis=1)
        logProfile = np.where(profile > 0, np.log(np.maximum(profile, 1)), 0.0)
        if summaryFunction is np.mean:
            influence = (
                4 * (logProfile.sum(axis=1) - logPoint * blockCounts) / len(supported)
            )
        else:
            influence = (
                4
                * (np.square(logProfile).sum(axis=1) - logPoint**2 * blockCounts)
                / (2 * logPoint * len(supported))
            )
        influences.append(influence)
        if np.count_nonzero(blockCounts) < 2:
            assert row["CIStatus"] == "insufficientBlocks"
            assert row["logSE"] is row["blockInfluenceLog"] is None
            assert row["CILowerBP"] is row["CIUpperBP"] is None
            continue
        standardError = np.linalg.norm(influence) / 4
        np.testing.assert_allclose(
            row["blockInfluenceLog"], influence, rtol=2e-6, atol=1e-7
        )
        assert row["logSE"] == pytest.approx(standardError, rel=2e-6)
        np.testing.assert_allclose(
            [row["CILowerBP"], row["CIUpperBP"]],
            [
                np.exp(logPoint - criticalValue * standardError),
                np.exp(logPoint + criticalValue * standardError),
            ],
            rtol=2e-6,
        )

    assert result["pointDefinedSampleIDs"] == ["narrow", "copy", "wide", "rare"]
    logPoints = np.array([rows[index]["logScale"] for index in (0, 1, 2, 4)])
    expectedAggregateLog = (
        np.mean(logPoints)
        if summaryFunction is np.mean
        else np.sqrt(np.mean(np.square(logPoints)))
    )
    assert result["logScale"] == pytest.approx(expectedAggregateLog)
    assert result["scaleBP"] == pytest.approx(np.exp(expectedAggregateLog))
    assert (result["definedSampleCount"], result["sampleCount"]) == (4, 5)
    assert result["CIStatus"] == "insufficientBlocks"
    assert result["logSE"] is result["blockInfluenceLog"] is None
    assert result["CILowerBP"] is result["CIUpperBP"] is None
    assert not any("bootstrap" in key or "Bootstrap" in key for key in result)
    assert rows[0]["CIStatus"] == "ok"
    assert not rows[2]["upperGridLimited"]

    aggregate = cc.estimateLengthScaleCounts(
        counts[:, :4], 100, options=options, summaryFunction=summaryFunction
    )
    if summaryFunction is np.mean:
        aggregateLogPoint = logPoints[:3].mean()
        aggregateInfluence = np.mean(np.stack(influences[:3]), axis=0)
    else:
        aggregateLogPoint = np.sqrt(np.mean(np.square(logPoints[:3])))
        gradient = logPoints[:3] / (3 * aggregateLogPoint)
        aggregateInfluence = np.stack(influences[:3], axis=1) @ gradient
    assert aggregate["logScale"] == pytest.approx(aggregateLogPoint)
    assert aggregate["scaleBP"] == pytest.approx(np.exp(aggregateLogPoint))
    np.testing.assert_allclose(
        aggregate["blockInfluenceLog"], aggregateInfluence, rtol=2e-6, atol=1e-7
    )
    assert aggregate["CIStatus"] == "ok"
    aggregateSE = np.linalg.norm(aggregateInfluence) / 4
    assert aggregate["logSE"] == pytest.approx(aggregateSE, rel=2e-6)
    np.testing.assert_allclose(
        [aggregate["CILowerBP"], aggregate["CIUpperBP"]],
        [
            np.exp(aggregateLogPoint - criticalValue * aggregateSE),
            np.exp(aggregateLogPoint + criticalValue * aggregateSE),
        ],
        rtol=2e-6,
    )

    single = cc.estimateLengthScaleCounts(
        counts[:1, :1], 100, options=replace(options, returnProfiles=False)
    )

    assert single["CIStatus"] == "insufficientBlocks" and single["CILowerBP"] is None
    assert single["logSE"] is single["blockInfluenceLog"] is None
    assert "largestSupportBP" not in single["sampleResults"][0]

    records = [r for r in caplog.records if r.name == "ccounts.lengthScale"]

    assert len(records) == 1
    assert (
        json.loads(records[0].getMessage().split("configuration ", 1)[1])
        == result["settings"]
    )

    json.dumps(result, allow_nan=False)
    np.testing.assert_array_equal(counts, saved)


def testMeanFilterReference(monkeypatch):
    from scipy.signal import find_peaks

    counts = np.zeros((3, 4, 51), dtype=np.int64)
    for block in range(2):
        counts[block, :3] = 1
        counts[block, 0, :5] = 20
        counts[block, 0, 20 : 26 + 2 * block] = 20
        counts[block, 0, -5:] = 20
        counts[block, 1] = counts[block, 0]
        counts[block, 2, 10 : 35 + 5 * block] = 20
    saved = counts.copy()
    options = cc.LengthScaleOptions(
        method="music",
        blockWidthBP=5100,
        returnProfiles=True,
        filterType="mean",
    )
    actualProfiles = []
    referenceProfiles = []

    def capturePeaks(values, **fields):
        actualProfiles.append(-values.copy())
        return find_peaks(values, **fields)

    def meanProfile(valueIndices, values, width):
        signal = values[valueIndices]
        profile = np.array(
            [
                signal[
                    max(0, index - width // 2) : min(
                        len(signal), index + width // 2 + 1
                    )
                ].mean()
                for index in range(len(signal))
            ]
        )
        referenceProfiles.append(profile)
        return profile

    monkeypatch.setattr("scipy.signal.find_peaks", capturePeaks)
    actual = cc.estimateLengthScaleCounts(counts, 100, options=options)
    monkeypatch.setattr("scipy.signal.find_peaks", find_peaks)
    monkeypatch.setattr(_native, "musicMedianProfile", meanProfile)
    reference = cc.estimateLengthScaleCounts(
        counts, 100, options=replace(options, filterType="median")
    )

    assert len(actualProfiles) == 6 * len(actual["settings"]["filterWidthsBP"])
    for profile, expected in zip(actualProfiles, referenceProfiles, strict=True):
        np.testing.assert_array_equal(profile, expected)
    for key in actual:
        if key not in ("settings", "detectorSeconds", "runtimeSeconds"):
            assert actual[key] == reference[key]
    assert actual["settings"] == reference["settings"] | {"filterType": "mean"}
    np.testing.assert_array_equal(counts, saved)
    json.dumps(actual, allow_nan=False)


def testReaderCentersAndOwnership(countSources, monkeypatch):
    sources = [
        cc.SourceSpec(
            countSources[path],
            kind,
            name,
            cc.CountOptions(countMode="coverage", **fields),
            selection=("A",),
        )
        for path, kind, name, fields in (
            ("eventsBAM", "BAM", "bam", {"bamInputMode": "fragments"}),
            ("events", "FRAGMENTS", "fragments", {"fragmentsUseReadSupport": True}),
        )
    ]
    calls = []

    class HandleSpy:
        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def countRegion(self, *args):
            calls.append(args)
            return self.handle.countRegion(*args)

    options = cc.LengthScaleOptions(
        method="music",
        binSizeBP=25,
        blockWidthBP=100,
        scaleStartBP=None,
        filterType="mean",
        significanceLevel=0.99,
    )

    def halveMean(values, *, weights):
        assert np.sum(weights) == pytest.approx(1)
        return np.average(values, weights=weights) / 2

    with cc.openSources(
        sources, cc.GridSpec({"chr1": 115}, 25), dtype="float64"
    ) as reader:
        initial = reader.readRegion("chr1", 0, 115, returnRawNoiseMass=True)
        saved = {
            key: asdict(value["countOptions"])
            for key, value in reader.sourceInfo.items()
        }

        for sampleID in reader.sampleIDs:
            monkeypatch.setitem(
                reader._handles, sampleID, HandleSpy(reader._handles[sampleID])
            )

        result = reader.estimateLengthScale(
            sampleIDs=("fragments", "bam"),
            options=options,
            excludeRanges={},
            summaryFunction=halveMean,
        )

        assert [r["sampleID"] for r in result["sampleResults"]] == ["fragments", "bam"]
        assert [r["totalEvents"] for r in result["sampleResults"]] == [5, 5]
        np.testing.assert_allclose(
            [r["logScale"] for r in result["sampleResults"]],
            [np.log(75) / 2, np.log(75) / 2],
        )
        np.testing.assert_allclose(
            [r["scaleBP"] for r in result["sampleResults"]],
            [np.sqrt(75), np.sqrt(75)],
        )
        assert result["logScale"] == pytest.approx(np.log(75) / 4)
        assert result["scaleBP"] == pytest.approx(75**0.25)
        assert result["CIStatus"] == "insufficientBlocks"
        assert result["logSE"] is None
        assert result["settings"]["summaryFunction"] == "custom"
        assert len(calls) == 2 and all(
            args[4].countMode == "center" and args[5] is False for args in calls
        )
        assert all(
            info["eventUnit"] == "fragmentCenter"
            for info in result["settings"]["sourceInfo"].values()
        )
        assert result["settings"]["sourceInfo"]["fragments"]["selection"] == ["A"]
        assert result["settings"]["filterType"] == "mean"
        assert (
            result["settings"]["regions"] == [["chr1", 0, 100]]
            and result["settings"]["sampling"]["terminalBP"] == 15
        )
        assert {
            key: asdict(value["countOptions"])
            for key, value in reader.sourceInfo.items()
        } == saved

        final = reader.readRegion("chr1", 0, 115, returnRawNoiseMass=True)

        np.testing.assert_array_equal(final.values, initial.values)
        np.testing.assert_array_equal(final.rawNoiseMass, initial.rawNoiseMass)

        single = reader.estimateLengthScale(
            sampleIDs=("bam",),
            options=options,
            excludeRanges={},
            summaryFunction=halveMean,
        )
        sample = single["sampleResults"][0]
        assert single["logScale"] == sample["logScale"] == pytest.approx(np.log(75) / 2)
        assert single["scaleBP"] == sample["scaleBP"] == pytest.approx(np.sqrt(75))
        assert single["blockInfluenceLog"] is sample["blockInfluenceLog"] is None
        assert single["logSE"] is sample["logSE"] is None

        callCount = len(calls)
        for fields in (
            {"sampleIDs": ("bam", "bam")},
            {"regions": [("chr1", 0, 75)]},
            {"excludeRanges": {"chr1": [(0, 1)]}},
            {"regions": [("chr1", 0, 100)], "excludeRanges": {"chr1": [(0, 1)]}},
        ):
            with pytest.raises(ValueError):
                reader.estimateLengthScale(
                    options=options, **({"excludeRanges": {}} | fields)
                )
        assert len(calls) == callCount

        serialized = json.dumps(result, allow_nan=False)
        assert serialized.count(sources[0].path) == 1
        assert "regions" not in result and "sourceInfo" not in result
        for row in result["sampleResults"]:
            assert (
                len(row["histogramCounts"])
                == len(result["settings"]["filterWidthsBP"]) + 1
            )
            assert not {
                "sourceInfo",
                "filterWidthsBP",
                "histogramWidthsBP",
            }.intersection(row)

    with pytest.raises(ValueError):
        reader.estimateLengthScale(options=options)


@pytest.mark.parametrize("value", [2, 0.5, -1])
def testBedGraphCountSemantics(tmp_path, value, caplog):
    path = tmp_path / "counts.bg"
    path.write_text(f"chr1\t0\t50\t{value}\n")

    indexed = cc.prepareIndex(path, "BEDGRAPH", targetPath=tmp_path / "counts.bg.gz")
    options = cc.LengthScaleOptions(method="music", blockWidthBP=100, scaleStartBP=None)

    with cc.openSources(
        [cc.SourceSpec(indexed, "BEDGRAPH", "s")], cc.GridSpec({"chr1": 100}, 25)
    ) as reader:
        with pytest.raises(ValueError):
            reader.estimateLengthScale(options=options, excludeRanges={})

        if value == 2:
            caplog.clear()
            with caplog.at_level(logging.INFO, logger="ccounts.lengthScale"):
                result = reader.estimateLengthScale(
                    options=options, bedGraphCounts=True, excludeRanges={}
                )

            assert result["settings"]["binSizeBP"] == 25
            notices = [r for r in caplog.records if r.levelno == logging.WARNING]
            assert len(notices) == 1
            assert notices[0].getMessage() == (
                "Length scale estimation is using the Reader's 25 bp bins "
                "(GridSpec.binSizeBP), not the 150 bp it uses when every source is "
                "BAM or FRAGMENTS, because LengthScaleOptions.binSizeBP is None "
                "and these sources are already binned: s (BEDGRAPH). bedGraph "
                "values are read as one count per bin, so GridSpec.binSizeBP must "
                "match the bedGraph's interval width. To confirm this bin size and "
                "silence this message, set LengthScaleOptions(binSizeBP=25)."
            )
            assert result["sampleResults"][0]["totalEvents"] == 4
            assert (
                result["settings"]["sourceInfo"]["s"]["eventUnit"] == "declaredBinCount"
            )
        else:
            with pytest.raises(ValueError, match="Counts"):
                reader.estimateLengthScale(
                    options=options, bedGraphCounts=True, excludeRanges={}
                )


@pytest.mark.parametrize("storage", ["dense", "csr", "csc"])
def testH5ADCountsAndGrid(storage, tmp_path, caplog):
    data = Path(__file__).parent / "data"
    selection = {
        "barcodeColumn": "cellID",
        "groupColumn": "group",
        "groups": ("g",),
        "barcodes": ("A", "B"),
        "barcodeAllowListFile": str(data / "allow.txt"),
    }
    path = tmp_path / f"counts-{storage}.h5ad"
    path.write_bytes((data / path.name).read_bytes())
    with h5py.File(path, "r+") as handle:
        handle["var/end"][-1] = 150
    source = cc.SourceSpec(path, "H5AD", "s", selection=selection)
    options = cc.LengthScaleOptions(method="music", blockWidthBP=150, scaleStartBP=None)

    with cc.openSources([source], cc.GridSpec({"chr1": 150}, 50)) as reader:
        with caplog.at_level(logging.INFO, logger="ccounts.lengthScale"):
            result = reader.estimateLengthScale(options=options, excludeRanges={})

        assert result["settings"]["binSizeBP"] == 50
        notices = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(notices) == 1 and notices[0].name == "ccounts.lengthScale"
        assert notices[0].getMessage() == (
            "Length scale estimation is using the Reader's 50 bp bins "
            "(GridSpec.binSizeBP), not the 150 bp it uses when every source is BAM "
            "or FRAGMENTS, because LengthScaleOptions.binSizeBP is None and these "
            "sources are already binned: s (H5AD). H5AD counts can't be used at "
            "any other bin size. To confirm this bin size and silence this "
            "message, set LengthScaleOptions(binSizeBP=50)."
        )

        caplog.clear()
        with caplog.at_level(logging.INFO, logger="ccounts.lengthScale"):
            reader.estimateLengthScale(
                options=replace(options, binSizeBP=50), excludeRanges={}
            )
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert caplog.records[0].getMessage() == (
            "Length scale estimation is using 50 bp bins, as set by "
            "LengthScaleOptions.binSizeBP. The Reader's grid "
            "(GridSpec.binSizeBP=50) isn't used for this estimate."
        )
        assert result["sampleResults"][0]["totalEvents"] == 6
        assert result["settings"]["sourceInfo"]["s"]["eventUnit"] == "storedBinCount"
        assert (
            result["settings"]["sourceInfo"]["s"]["selectedCellCount"]
            == reader.sourceInfo["s"]["selectedCellCount"]
        )

        with pytest.raises(ValueError, match="grid"):
            reader.estimateLengthScale(
                options=replace(options, binSizeBP=25), excludeRanges={}
            )


def testReferenceMasksBeforeSampling(countSources, recwarn):
    from ccounts.lengthScale import _lengthScaleExclusions

    assert cc.LengthScaleOptions().backgroundWindowBP == 50000
    options = cc.LengthScaleOptions(filterType="mean", backgroundWindowBP=1000000)
    assert (
        options.binSizeBP,
        options.blockCount,
        options.blockWidthBP,
        options.randomSeed,
    ) == (None, 1024, 500000, 42)

    sizes = {"chr1": cc.assemblyChromosomeSizes["hg38"]["chr1"]}
    assembly, mask = _lengthScaleExclusions(sizes, None)
    assert assembly == "hg38"
    for position in (628903, 131000000):
        assert any(start <= position < end for start, end in mask["chr1"])

    width = options.blockWidthBP
    frame = [
        ("chr1", start, start + width)
        for start in range(0, sizes["chr1"] - width + 1, 25000)
    ]
    extraStart = next(
        start
        for _, start, end in frame
        if not any(start < stop and end > begin for begin, stop in mask["chr1"])
    )
    extras = {"chr1": [(extraStart, extraStart + 1)]}
    source = cc.SourceSpec(countSources["events"], "FRAGMENTS", "s")

    with cc.openSources([source], cc.GridSpec(sizes, 25000)) as reader:
        for supplied, blockCount in (
            (None, 128),
            ({}, 128),
            (extras, 128),
            (None, options.blockCount),
        ):
            sampledOptions = replace(options, binSizeBP=25000, blockCount=blockCount)
            resolvedAssembly, exclusions = _lengthScaleExclusions(sizes, supplied)
            assert resolvedAssembly == "hg38"
            eligible = [
                (chromosome, start, end)
                for chromosome, start, end in frame
                if not any(
                    start < stop and end > begin
                    for begin, stop in exclusions[chromosome]
                )
            ]
            indices = np.random.default_rng(42).choice(
                len(eligible), min(blockCount, len(eligible)), replace=False
            )
            expected = [list(eligible[int(index)]) for index in sorted(indices)]

            recwarn.clear()
            result = reader.estimateLengthScale(
                options=sampledOptions, excludeRanges=supplied
            )
            if len(eligible) < blockCount:
                emitted = recwarn.pop(cc.EstimateWarning)
                assert str(emitted.message) == (
                    "Fewer eligible genomic blocks than requested: "
                    f"{len(eligible)} available, {blockCount} requested"
                )
                assert Path(emitted.filename) == Path(__file__)
            assert not recwarn

            assert result["settings"]["regions"] == expected
            sampling = result["settings"]["sampling"]
            assert sampling["exclusionAssembly"] == "hg38"
            assert sampling["excludeRanges"] == exclusions
            assert sampling["eligibleBlockCount"] == len(eligible)
            assert sampling["excludedBlockCount"] == len(frame) - len(eligible)
            assert sampling["terminalBP"] == sizes["chr1"] % 25000
            if supplied is extras:
                assert not any(start <= extraStart < end for _, start, end in expected)

        for start in (500000, 131000000):
            with pytest.raises(cc.InputError, match="region"):
                reader.estimateLengthScale(
                    options=options, regions=[("chr1", start, start + width)]
                )


def testCustomMasksAndHalfOpenRegions(countSources, recwarn):
    from ccounts.lengthScale import _lengthScaleExclusions

    sizes = {"chr1": 115}
    options = cc.LengthScaleOptions(
        method="music",
        binSizeBP=2,
        blockCount=3,
        blockWidthBP=10,
        scaleStartBP=None,
        filterType="mean",
    )
    exclusions = {"chr1": [(10, 20), (50, 51)]}
    source = cc.SourceSpec(countSources["events"], "FRAGMENTS", "s")
    with cc.openSources([source], cc.GridSpec(sizes, 2)) as reader:
        with pytest.raises(cc.InputError, match="assembly"):
            reader.estimateLengthScale(options=options)

        unmasked = reader.estimateLengthScale(options=options, excludeRanges={})
        assert unmasked["settings"]["sampling"]["eligibleBlockCount"] == 53
        assert unmasked["settings"]["sampling"]["terminalBP"] == 1

        result = reader.estimateLengthScale(options=options, excludeRanges=exclusions)
        assert result["settings"]["sampling"]["exclusionAssembly"] is None
        eligible = [
            ("chr1", start, start + 10)
            for start in range(0, 106, 2)
            if not any(
                start < end and start + 10 > begin
                for begin, end in exclusions["chr1"]
            )
        ]
        indices = np.random.default_rng(42).choice(len(eligible), 3, replace=False)
        assert result["settings"]["regions"] == [
            list(eligible[int(index)]) for index in sorted(indices)
        ]
        assert result["settings"]["sampling"]["excludedBlockCount"] == 14

        for requested in (len(eligible) - 1, len(eligible), len(eligible) + 1):
            recwarn.clear()
            sampled = reader.estimateLengthScale(
                options=replace(options, blockCount=requested),
                excludeRanges=exclusions,
            )
            assert sampled["settings"]["sampledBlockCount"] == min(requested, len(eligible))
            if requested > len(eligible):
                emitted = recwarn.pop(cc.EstimateWarning)
                assert str(emitted.message).endswith(
                    f"{len(eligible)} available, {requested} requested"
                )
            assert not recwarn

        regions = [("chr1", 22, 32), ("chr1", 20, 30)]
        result = reader.estimateLengthScale(
            options=options, regions=regions, excludeRanges=exclusions
        )
        assert result["settings"]["regions"] == [list(region) for region in regions]
        assert not recwarn

        with pytest.raises(cc.InputError, match="region"):
            reader.estimateLengthScale(
                options=options, regions=[("chr1", 10, 20)], excludeRanges=exclusions
            )

    ambiguous = {"chrM": cc.assemblyChromosomeSizes["hg38"]["chrM"]}
    with pytest.raises(cc.InputError, match="assembly"):
        _lengthScaleExclusions(ambiguous, None)
    for grid in (sizes, ambiguous):
        assembly, mask = _lengthScaleExclusions(grid, {})
        assert assembly is None and all(not intervals for intervals in mask.values())


def testPhysicalFilterGrid():
    defaultWidths = [
        500,
        700,
        900,
        1100,
        1300,
        1500,
        1900,
        2500,
        3100,
        3700,
        4700,
        5900,
        7300,
        9100,
        11500,
        14300,
        17900,
        22300,
        27900,
        34700,
        43500,
        54300,
        67900,
        84700,
        105900,
        132300,
        165500,
        206900,
        258500,
        323100,
        403900,
    ]
    threeBinWidths = [300, 500, 700, 900, 1100, 1500]
    options = cc.LengthScaleOptions(method="music")
    assert options.scaleEndBP == options.blockWidthBP == 500000
    assert (options.scaleStartBP, options.scaleFactor) == (500, 1.25)
    assert options.pValueWindowBP == 2500

    for binSizeBP, fields, expected in (
        (100, {}, defaultWidths),
        (100, {"scaleStartBP": 500, "scaleEndBP": 500000}, defaultWidths),
        (100, {"scaleStartBP": 1, "scaleEndBP": 1500}, threeBinWidths),
        (100, {"scaleStartBP": None, "scaleEndBP": 1500}, threeBinWidths),
        (100, {"scaleEndBP": 125000}, defaultWidths[:25]),
        (100, {"scaleEndBP": 1000000}, defaultWidths),
        (
            100,
            {"blockWidthBP": 1000000, "scaleEndBP": None},
            defaultWidths + [504900, 631100, 788900, 986100],
        ),
        (
            100,
            {"scaleStartBP": 301, "scaleEndBP": 2500, "scaleFactor": 1.5},
            [500, 700, 1100, 1500, 2300],
        ),
        (
            100,
            {"scaleStartBP": 500, "scaleEndBP": 2500, "scaleFactor": 1.5},
            [500, 900, 1100, 1700],
        ),
        (
            2000,
            {"scaleStartBP": 100000, "scaleEndBP": 250000, "scaleFactor": 1.25},
            [102000, 126000, 158000, 198000, 246000],
        ),
        (41666, {"blockWidthBP": 416660}, [124998, 208330, 291662, 374994]),
        (41667, {"blockWidthBP": 416670}, [125001, 208335, 291669, 375003]),
    ):
        configured = replace(options, **fields)
        counts = np.zeros((1, 1, configured.blockWidthBP // binSizeBP), dtype=np.int64)

        result = cc.estimateLengthScaleCounts(counts, binSizeBP, options=configured)

        widths = result["settings"]["filterWidthsBP"]
        lower = max(3 * binSizeBP, configured.scaleStartBP or 0)
        upper = min(configured.scaleEndBP, configured.blockWidthBP)
        assert widths == expected
        assert result["settings"]["scaleStartBP"] == lower
        assert result["settings"]["scaleEndBP"] == configured.scaleEndBP
        assert all(
            lower <= width <= upper
            and width % binSizeBP == 0
            and (width // binSizeBP) % 2 == 1
            for width in widths
        )

    for binSizeBP, fields in (
        (100, {"blockWidthBP": 200, "scaleStartBP": None}),
        (2000, {"scaleStartBP": 125000, "scaleEndBP": 125000}),
    ):
        configured = replace(options, **fields)
        counts = np.zeros((1, 1, configured.blockWidthBP // binSizeBP), dtype=np.int64)

        with pytest.raises(cc.InputError):
            cc.estimateLengthScaleCounts(counts, binSizeBP, options=configured)


def testMappabilityCorrection():
    counts = np.array(
        [
            [[0, 8, 0, 20, 0, 4, 0], [0, 0, 0, 0, 0, 0, 0]],
            [[2, 0, 6, 0, 10, 0, 4], [9, 1, 0, 3, 0, 0, 0]],
        ],
        dtype=np.int64,
    )
    donors = np.array(
        [
            [[False, True, False, True, False, True, False], [True] * 7],
            [[True, False, True, False, True, False, True], [False] * 7],
        ],
        dtype=bool,
    )
    stridedCounts = counts.astype(np.float64)[:, :, ::-1]
    stridedDonors = donors.copy()[:, :, ::-1]
    stridedCounts.setflags(write=False)
    stridedDonors.setflags(write=False)
    for values, eligible in (
        (counts.astype(np.int16), donors),
        ((counts * 2**40).astype(np.uint64), donors),
        (stridedCounts, stridedDonors),
        (counts, donors),
    ):
        saved = values.copy()
        outputDtype = values.dtype if values.dtype.kind in "iu" else np.dtype("int64")
        for windowBP in (100, 200, 400, 2000):
            radius = windowBP // 200
            expected = values.astype(outputDtype, copy=True)
            for block, sample, index in np.ndindex(values.shape):
                left, right = max(0, index - radius), min(7, index + radius + 1)
                selected = np.sort(
                    values[block, sample, left:right][
                        eligible[block, sample, left:right]
                    ]
                )
                if len(selected):
                    expected[block, sample, index] = max(
                        values[block, sample, index], selected[len(selected) // 2]
                    )
            corrected = _musicCorrectMappabilityCounts(
                values, eligible, 100, windowBP=windowBP
            )
            np.testing.assert_array_equal(corrected, expected)
            np.testing.assert_array_equal(values, saved)
            assert corrected.dtype == outputDtype
            assert not np.shares_memory(corrected, values)

    options = cc.LengthScaleOptions(method="music", blockWidthBP=700)
    for filterType in ("median", "mean"):
        configured = replace(options, filterType=filterType)
        plain = cc.estimateLengthScaleCounts(counts, 100, options=configured)
        identity = cc.estimateLengthScaleCounts(
            counts, 100, options=configured, smoothingCounts=counts.copy()
        )
        assert plain["sampleResults"] == identity["sampleResults"]
        correctedResult = cc.estimateLengthScaleCounts(
            counts, 100, options=configured, smoothingCounts=corrected
        )
        assert [
            row["totalEvents"] for row in correctedResult["sampleResults"]
        ] == counts.sum(axis=(0, 2)).tolist()
        assert correctedResult["settings"]["smoothingCountsProvided"] is True

    for invalid in (donors[0], donors.astype(int)):
        with pytest.raises(cc.InputError):
            _musicCorrectMappabilityCounts(counts, invalid, 100)
    with pytest.raises(cc.CountError):
        _musicCorrectMappabilityCounts(-counts, donors, 100)
    with pytest.raises(cc.InputError):
        cc.estimateLengthScaleCounts(
            counts, 100, options=options, smoothingCounts=counts[0]
        )


def testInvalidCountsOptionsAndRegions():
    options = cc.LengthScaleOptions(method="music", blockWidthBP=600)
    assert options.backgroundWindowBP == 50000

    for width, expected in (
        (2000000, 200000),
        (2000009, 200000),
        (60000000, 5000000),
    ):
        resolved = cc.LengthScaleOptions(blockWidthBP=width)
        assert (type(resolved.backgroundWindowBP), resolved.backgroundWindowBP) == (
            int,
            expected,
        )

    for width in (1, 6000000):
        resolved = cc.LengthScaleOptions(backgroundWindowBP=width)
        assert resolved.backgroundWindowBP == width

    for width, error in (
        (0, cc.InputError),
        (-1, cc.InputError),
        (True, cc.InputError),
        (1.5, cc.InputError),
    ):
        for field in ("backgroundWindowBP", "scaleEndBP"):
            with pytest.raises(error):
                cc.LengthScaleOptions(**{field: width})

    for counts in (
        np.zeros((1, 2)),
        np.zeros((0, 1, 6)),
        [[[-1, 0, 0, 0, 0, 0]]],
        [[[0.5, 0, 0, 0, 0, 0]]],
        [[[np.nan, 0, 0, 0, 0, 0]]],
        [[[1j, 0, 0, 0, 0, 0]]],
        [[[2**52, 1, 0, 0, 0, 0]]],
    ):
        with pytest.raises(ValueError):
            cc.estimateLengthScaleCounts(counts, 100, options=options)

    for fields in (
        {"scaleFactor": 1},
        {"blockWidthBP": 1000, "scaleStartBP": 1001, "scaleEndBP": None},
        {"confidenceLevel": 1},
        {"returnProfiles": 1},
        {"binSizeBP": 200, "blockWidthBP": 150, "scaleStartBP": None},
        {"filterType": "average"},
        {"filterType": "Mean"},
        {"filterType": " mean "},
        {"filterType": None},
        {"filterType": ["mean"]},
    ):
        with pytest.raises(ValueError):
            cc.LengthScaleOptions(**fields)

    with pytest.raises(TypeError):
        cc.LengthScaleOptions(bootstrapReplicates=2)

    for fields in (
        {"sampleIDs": ("s", "s")},
        {"summaryFunction": None},
        {"summaryFunction": "mean"},
        {"regions": [("chr1", 0, 600)] * 2},
        {"regions": [("chr1", 50, 650)]},
        {"options": replace(options, binSizeBP=50)},
        {"options": replace(options, scaleFactor=np.nextafter(1.0, 2.0))},
    ):
        with pytest.raises(ValueError):
            cc.estimateLengthScaleCounts(
                np.zeros((1, 1, 6)), 100, **({"options": options} | fields)
            )

    supported = np.array([[[0, 50, 50, 0, 0, 0]]] * 2)
    configured = replace(options, significanceLevel=0.99)
    for value in (None, True, [1.0], 1j, np.nan, np.inf):
        with pytest.raises((TypeError, ValueError)):
            cc.estimateLengthScaleCounts(
                supported,
                100,
                options=configured,
                summaryFunction=lambda values, *, weights: value,
            )
    with pytest.raises(TypeError):
        cc.estimateLengthScaleCounts(
            supported, 100, options=configured, summaryFunction=lambda values: 0.0
        )
    result = cc.estimateLengthScaleCounts(
        supported,
        100,
        options=configured,
        summaryFunction=lambda values, *, weights: 0.0,
    )
    assert result["logScale"] == 0.0
    assert result["scaleBP"] == 1.0
    assert result["logSE"] == 0.0
    assert result["CILowerBP"] == 1.0 and result["CIUpperBP"] == 1.0
    np.testing.assert_array_equal(result["blockInfluenceLog"], [0.0, 0.0])

    with pytest.raises(cc.NumericalError):
        cc.estimateLengthScaleCounts(
            supported,
            100,
            options=configured,
            summaryFunction=lambda values, *, weights: 1000.0,
        )

    gridLimited = cc.estimateLengthScaleCounts(supported, 100, options=configured)
    assert gridLimited["lowerGridLimited"] and gridLimited["upperGridLimited"]
    assert gridLimited["sampleResults"][0]["lowerGridLimited"]
    assert gridLimited["sampleResults"][0]["upperGridLimited"]


def testDefaultBinSizeAndTrimmedBlocks(countSources, caplog):
    assert cc.LengthScaleOptions().binSizeBP is None
    assert cc.LengthScaleOptions(binSizeBP=150).blockWidthBP == 500000

    options = cc.LengthScaleOptions(
        method="music", blockCount=2, blockWidthBP=500, scaleStartBP=None
    )
    source = cc.SourceSpec(countSources["events"], "FRAGMENTS", "s")
    with cc.openSources([source], cc.GridSpec({"chr1": 1200}, 25)) as reader:
        with caplog.at_level(logging.INFO, logger="ccounts.lengthScale"):
            result = reader.estimateLengthScale(options=options, excludeRanges={})
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert caplog.records[0].getMessage() == (
            "Length scale estimation is using 150 bp bins, the default when "
            "LengthScaleOptions.binSizeBP is None and every source is BAM or "
            "FRAGMENTS. The Reader's grid (GridSpec.binSizeBP=25) isn't used for "
            "this estimate."
        )
        settings = result["settings"]
        assert settings["binSizeBP"] == 150
        assert settings["blockWidthBP"] == 450
        assert settings["filterWidthsBP"] == [450]
        assert settings["sampling"]["eligibleBlockCount"] == 6
        assert len(settings["regions"]) == 2
        assert all(
            start % 150 == 0 and end - start == 450
            for _, start, end in settings["regions"]
        )
        assert result["sampleResults"][0]["analyzedBP"] == 2 * 450

        for width in (500, 450):
            explicit = reader.estimateLengthScale(
                options=options, regions=[("chr1", 150, 150 + width)], excludeRanges={}
            )
            assert explicit["settings"]["regions"] == [["chr1", 150, 600]]
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="ccounts.lengthScale"):
            moved = reader.estimateLengthScale(
                options=options,
                regions=[("chr1", 100, 600), ("chr1", 200, 650), ("chr1", 600, 1100)],
                excludeRanges={},
            )
        assert moved["settings"]["regions"] == [
            ["chr1", 0, 450],
            ["chr1", 150, 600],
            ["chr1", 600, 1050],
        ]
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert caplog.records[1].getMessage() == (
            "Length scale estimation moved 2 of 3 region starts down to the "
            "nearest 150 bp bin boundary. The regions actually used are in the "
            'result\'s settings["regions"].'
        )

        for region in (("chr1", 150, 560), ("chr1", 750, 1250)):
            with pytest.raises(cc.InputError):
                reader.estimateLengthScale(
                    options=options, regions=[region], excludeRanges={}
                )
        with pytest.raises(cc.SourceError):
            reader.estimateLengthScale(
                options=options, regions=[("chr2", 0, 500)], excludeRanges={}
            )

        gridBin = reader.estimateLengthScale(
            options=replace(options, binSizeBP=25), excludeRanges={}
        )
        assert gridBin["settings"]["binSizeBP"] == 25
        assert gridBin["settings"]["blockWidthBP"] == 500

        with pytest.raises(cc.InputError):
            reader.estimateLengthScale(
                options=replace(options, blockWidthBP=100), excludeRanges={}
            )

    counts = np.zeros((1, 1, 3), dtype=np.int64)
    for width in (500, 450):
        trimmed = cc.estimateLengthScaleCounts(
            counts, 150, options=options, regions=[("chr1", 0, width)]
        )
        assert trimmed["settings"]["blockWidthBP"] == 450
        assert trimmed["settings"]["regions"] == [["chr1", 0, 450]]
        assert trimmed["sampleResults"][0]["analyzedBP"] == 450
    with pytest.raises(cc.InputError):
        cc.estimateLengthScaleCounts(np.zeros((1, 1, 4)), 150, options=options)


def testDoBInvariantsGridAndReader(countSources):
    from ccounts.lengthScale import _blockDoBVariance

    rng = np.random.default_rng(7)
    valuesMat = rng.integers(0, 12, size=(2, 40), dtype=np.int64)
    widthBinVec = np.array([4, 6, 8, 12], dtype=np.intp)
    actualMat = _blockDoBVariance(valuesMat, widthBinVec)
    expectedMat = np.empty_like(actualMat)
    for sample, sigVec in enumerate(valuesMat.astype(float)):
        for k, w in enumerate(widthBinVec):
            w, h = int(w), int(w) // 2
            segs = [sigVec[i : i + 3 * w] for i in range(len(sigVec) - 3 * w + 1)]
            even = [s[0::2] if i % 2 == 0 else s[1::2] for i, s in enumerate(segs)]
            odd = [s[1::2] if i % 2 == 0 else s[0::2] for i, s in enumerate(segs)]
            yE = [e[h : 2 * h].mean() - 0.5 * (e[:h].mean() + e[2 * h :].mean()) for e in even]
            yO = [o[h : 2 * h].mean() - 0.5 * (o[:h].mean() + o[2 * h :].mean()) for o in odd]
            expectedMat[sample, k] = np.mean(np.multiply(yE, yO))
    np.testing.assert_allclose(actualMat, expectedMat, rtol=1e-12, atol=1e-12)

    # constant baselines and linear ramps yield zero scale variance
    rampVec = np.arange(120, dtype=np.int64)
    flatArr = np.stack([np.full((4, 120), 5), np.broadcast_to(2 * rampVec + 3, (4, 120))], axis=1)
    flatRes = cc.estimateLengthScaleCounts(flatArr, 100, options=cc.LengthScaleOptions(blockWidthBP=12000, scaleStartBP=400))
    assert flatRes["status"] == "noPositiveVariance" and flatRes["CIStatus"] == "noSupport"
    assert flatRes["scaleBP"] is flatRes["logScale"] is None
    for row in flatRes["sampleResults"]:
        assert row["status"] == "noPositiveVariance" and row["excessCV2"] == 0.0
        np.testing.assert_allclose(row["varianceByScale"], 0.0, atol=1e-12)

    # broad > narrow calibration, exact 2x scaling invariance, and 10% thinning stability
    lamNarrowMat = np.full((32, 2000), 0.8)
    lamBroadMat = np.full((32, 2000), 0.8)
    for center in (300, 900, 1500):
        lamNarrowMat[:, center : center + 12] += 8.0
        lamBroadMat[:, center : center + 140] += 4.0
    narrowArr = rng.poisson(lamNarrowMat)[:, None, :]
    broadArr = rng.poisson(lamBroadMat)[:, None, :]
    opts = cc.LengthScaleOptions(blockWidthBP=300000, scaleStartBP=600, scaleEndBP=100000)
    resN = cc.estimateLengthScaleCounts(narrowArr, 150, options=opts)
    resB = cc.estimateLengthScaleCounts(broadArr, 150, options=opts)
    resDup = cc.estimateLengthScaleCounts(2 * broadArr, 150, options=opts)
    resThin = cc.estimateLengthScaleCounts(rng.binomial(broadArr, 0.10), 150, options=opts)
    assert resB["scaleBP"] > 4.0 * resN["scaleBP"]
    assert resB["sampleResults"][0]["q50BP"] > resN["sampleResults"][0]["q50BP"]
    for key in ("scaleBP", "logScale", "logSE", "CILowerBP", "CIUpperBP"):
        assert resDup[key] == pytest.approx(resB[key], rel=1e-12)
    assert resDup["sampleResults"][0]["excessCV2"] == pytest.approx(resB["sampleResults"][0]["excessCV2"], rel=1e-12)
    assert abs(resThin["scaleBP"] - resB["scaleBP"]) / resB["scaleBP"] < 0.12

    # even-bin filter grid bounds and invalid option/grid checks
    resHg38 = cc.estimateLengthScaleCounts(np.zeros((1, 1, 3333), dtype=np.int64), 150)
    widths = resHg38["settings"]["filterWidthsBP"]
    assert (widths[0], widths[-1], len(widths)) == (600, 158700, 25)
    assert all(w % 150 == 0 and (w // 150) % 2 == 0 and 4 <= w // 150 <= 1111 for w in widths)
    for badMethod in ("evenOddDoB", "MUSIC", " dob ", None, 1):
        with pytest.raises(cc.InputError):
            cc.LengthScaleOptions(method=badMethod)
    for binSizeBP, fields in (
        (100, {"blockWidthBP": 1100, "scaleStartBP": None}),
        (150, {"blockWidthBP": 3000, "scaleStartBP": 1000, "scaleEndBP": 900}),
        (100, {"blockWidthBP": 2400, "scaleStartBP": 400, "scaleFactor": np.nextafter(1.0, 2.0)}),
    ):
        with pytest.raises(cc.InputError):
            cfg = cc.LengthScaleOptions(**fields)
            cc.estimateLengthScaleCounts(np.zeros((1, 1, cfg.blockWidthBP // binSizeBP), dtype=np.int64), binSizeBP, options=cfg)
    with pytest.raises(cc.InputError):
        cc.estimateLengthScaleCounts(broadArr[:1], 150, options=opts, smoothingCounts=broadArr[:1])

    # reader integration with default method='dob'
    sources = [
        cc.SourceSpec(countSources["eventsBAM"], "BAM", "bam", cc.CountOptions(countMode="coverage", bamInputMode="fragments"), selection=("A",)),
        cc.SourceSpec(countSources["events"], "FRAGMENTS", "frag", cc.CountOptions(countMode="coverage", fragmentsUseReadSupport=True), selection=("A",)),
    ]
    with cc.openSources(sources, cc.GridSpec({"chr1": 115}, 5)) as reader:
        res = reader.estimateLengthScale(
            options=cc.LengthScaleOptions(binSizeBP=5, blockWidthBP=100, scaleStartBP=None, scaleFactor=1.5),
            regions=[("chr1", 0, 100)],
            excludeRanges={},
        )
        assert res["settings"]["method"] == "dob" and res["settings"]["filterWidthsBP"] == [20, 30]
        assert [r["totalEvents"] for r in res["sampleResults"]] == [5, 5]


@pytest.mark.parametrize("summaryFunction,confidenceLevel", [(np.mean, 0.8), (weightedRMS, 0.95)])
def testDoBEstimatorAndIJ(summaryFunction, confidenceLevel):
    rng = np.random.default_rng(11)
    nBlocks, nBins = 16, 400
    countsArr = np.zeros((nBlocks, 5, nBins), dtype=np.int64)
    for b in range(nBlocks):
        lamN, lamW = np.full(nBins, 1.0), np.full(nBins, 1.0)
        for pos in (60, 220):
            lamN[pos : pos + 6 + 2 * (b % 4)] += 10.0
            lamW[pos : pos + 30 + 8 * (b % 4)] += 6.0
        countsArr[b, 0] = countsArr[b, 1] = rng.poisson(lamN)
        countsArr[b, 2] = rng.poisson(lamW)
    countsArr[0, 4] = countsArr[0, 0]
    savedArr = countsArr.copy()

    opts = cc.LengthScaleOptions(blockWidthBP=nBins * 100, scaleStartBP=400, scaleFactor=1.4, confidenceLevel=confidenceLevel)
    kw = {} if summaryFunction is np.mean else {"summaryFunction": summaryFunction}
    res = cc.estimateLengthScaleCounts(countsArr, 100, sampleIDs=("narrow", "copy", "wide", "empty", "rare"), options=opts, **kw)
    rows = res["sampleResults"]

    assert rows[0]["scaleBP"] == pytest.approx(rows[1]["scaleBP"], rel=1e-12)
    assert rows[2]["scaleBP"] > 2.0 * rows[0]["scaleBP"]
    assert rows[3]["status"] == "noPositiveVariance" and rows[3]["CIStatus"] == "noSupport"
    assert rows[4]["status"] == "estimated" and rows[4]["CIStatus"] == "insufficientBlocks"
    assert res["pointDefinedSampleIDs"] == ["narrow", "copy", "wide", "rare"] and res["CIStatus"] == "insufficientBlocks"

    # check analytical and FD block IJ against leave-one-block-out jackknife
    looVec = np.array([
        cc.estimateLengthScaleCounts(countsArr[np.arange(nBlocks) != i, 2:3], 100, options=opts, **kw)["logScale"]
        for i in range(nBlocks)
    ])
    looSE = float(np.sqrt(((nBlocks - 1) / nBlocks) * np.sum(np.square(looVec - looVec.mean()))))
    assert rows[2]["CIStatus"] == "ok" and rows[2]["logSE"] == pytest.approx(looSE, rel=0.06)

    agg = cc.estimateLengthScaleCounts(countsArr[:, :4], 100, options=opts, **kw)
    aggSE = np.linalg.norm(agg["blockInfluenceLog"]) / nBlocks
    z = norm.isf((1 - confidenceLevel) / 2)
    assert agg["CIStatus"] == "ok" and agg["logSE"] == pytest.approx(aggSE, rel=1e-12)
    np.testing.assert_allclose(
        [agg["CILowerBP"], agg["CIUpperBP"]],
        [np.exp(agg["logScale"] - z * aggSE), np.exp(agg["logScale"] + z * aggSE)],
        rtol=1e-12,
    )
    assert cc.estimateLengthScaleCounts(countsArr[:1, :1], 100, options=opts)["CIStatus"] == "insufficientBlocks"
    json.dumps(res, allow_nan=False)
    np.testing.assert_array_equal(countsArr, savedArr)
