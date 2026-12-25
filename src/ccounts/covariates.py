from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import wraps
import gzip
from importlib.resources import files
import math
from pathlib import Path
from threading import RLock
from types import MappingProxyType
import zipfile
import zlib

import numpy as np

from .checks import (
    checkedBaseMask,
    checkedCovariateSizes,
    checkedFlankBP,
    checkedInteger,
    checkedIntervalArrays,
    checkedMappabilityEdges,
    checkedReal,
    validIdentifier,
)
from .counting import CountBlock, bedGraphIndex
from .exceptions import InputError, SourceError
from .genomes import assemblyBlacklistRanges
from .covariateCache import ensureAssemblyMappability, ensureAssemblyTwoBit
from .sources import GridSpec

_UNSET = object()

_mappabilityMeasures = ("multiRead", "meanMultiRead", "singleRead", "uniqueStart")
_sequenceDenominators = {"valid": 0, "total": 1}
_sequenceModes = ("fraction", "count")
_trackStats = {"mean": 0, "var": 1, "std": 2, "coveredFraction": 3, "moments": 4}
_maskModes = {"fraction": 0, "count": 1, "any": 2}
_reservedNames = frozenset({"mappability"})
_baseLetters = frozenset("ACGT")
_twoBitSignatures = (b"\x43\x27\x41\x1a", b"\x1a\x41\x27\x43")


def _locked(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return call


def _checkedPath(value, name):
    if not isinstance(value, (str, Path)) or (isinstance(value, str) and not value):
        raise SourceError(kind="file", context=name)
    text = str(Path(value))
    if "\0" in text:
        raise SourceError(kind="file", context=name)
    return text


def _checkedColumns(columns, expectedLength, header):
    if isinstance(columns, (str, bytes)) or not isinstance(columns, Iterable):
        raise InputError(kind="option", context="columns")
    items = tuple(columns)
    if len(items) != expectedLength:
        raise InputError(kind="option", context="columns")
    normalized = []
    hasString = False
    for entry in items:
        if isinstance(entry, (bool, np.bool_)):
            raise InputError(kind="option", context="columns")
        if isinstance(entry, (int, np.integer)):
            normalized.append(checkedInteger(entry, "columns", 0))
        elif (
            type(entry) is str
            and entry.strip()
            and "\0" not in entry
            and "\n" not in entry
            and "\r" not in entry
        ):
            hasString = True
            normalized.append(entry)
        else:
            raise InputError(kind="option", context="columns")
    if hasString and header is False:
        raise InputError(kind="option", context="header")
    return tuple(normalized)


def _checkedTableOptions(header, delimiter, commentPrefix, oneBased):
    if header != "auto" and type(header) is not bool:
        raise InputError(kind="option", context="header")
    if delimiter is not None and (
        type(delimiter) is not str
        or len(delimiter) != 1
        or ord(delimiter) >= 128
        or delimiter in ("\0", "\r", "\n")
    ):
        raise InputError(kind="option", context="delimiter")
    if (
        type(commentPrefix) is not str
        or len(commentPrefix) > 1
        or (
            commentPrefix
            and (ord(commentPrefix) >= 128 or commentPrefix in ("\0", "\r", "\n"))
        )
    ):
        raise InputError(kind="option", context="commentPrefix")
    if type(oneBased) is not bool:
        raise InputError(kind="option", context="oneBased")


def _checkFeatureName(name, existing, reserved=_reservedNames):
    if not validIdentifier(name):
        raise InputError(kind="identifiers", context=str(name))
    # reject names conflicting with default names or ACGT subsets
    if (
        name in reserved
        or name in existing
        or set(name.upper()).issubset(_baseLetters)
    ):
        raise InputError(kind="identifiers", context=name)


def _openText(path):
    try:
        with open(path, "rb") as raw:
            magic = raw.read(2)
        if magic == b"\x1f\x8b":
            return gzip.open(path, "rt", encoding="utf-8", errors="replace")
        return open(path, "rt", encoding="utf-8", errors="replace")
    except OSError as exc:
        raise SourceError(kind="file", context=path) from exc


def _isIntToken(text):
    if not text or text[0].isspace():
        return False
    try:
        int(text, 10)
    except ValueError:
        return False
    return True


def _resolveTableLayout(path, columns, header, delimiter, commentPrefix, isMask):
    if header is False:
        return columns[0], columns[1], columns[2], -1 if isMask else columns[3], 0

    needsHeader = header is True or any(isinstance(col, str) for col in columns)
    with _openText(path) as handle:
        for rawIndex, rawLine in enumerate(handle):
            line = rawLine.rstrip("\r\n")
            stripped = line.lstrip()
            if not stripped or (commentPrefix and stripped.startswith(commentPrefix)):
                continue
            if (
                stripped in ("track", "browser")
                or stripped.startswith("track ")
                or stripped.startswith("browser ")
            ):
                continue

            fields = line.split() if delimiter is None else line.split(delimiter)
            if needsHeader:
                # parse header line to map column names to 0-based indices
                nameToIndex = {}
                for index, colName in enumerate(fields):
                    nameToIndex.setdefault(colName, index)
                resolved = []
                for col in columns:
                    if isinstance(col, str):
                        mapped = nameToIndex.get(col)
                        if mapped is None:
                            raise SourceError(
                                kind="file", context=f"missing column {col!r}"
                            )
                        resolved.append(mapped)
                    else:
                        resolved.append(col)
                valueCol = -1 if isMask else resolved[3]
                return resolved[0], resolved[1], resolved[2], valueCol, rawIndex + 1

            startCol, endCol = columns[1], columns[2]
            skipLines = 0
            if len(fields) > max(startCol, endCol) and not (
                _isIntToken(fields[startCol]) and _isIntToken(fields[endCol])
            ):
                skipLines = rawIndex + 1
            return columns[0], columns[1], columns[2], -1 if isMask else columns[3], skipLines

    if any(isinstance(col, str) for col in columns):
        raise SourceError(kind="file", context=path)
    return columns[0], columns[1], columns[2], -1 if isMask else columns[3], 0


def _mergeIntervalList(intervals, length):
    clipped = []
    for start, end in intervals:
        low = 0 if start < 0 else start
        high = length if end > length else end
        if high > low:
            clipped.append((low, high))
    if not clipped:
        return (
            np.array([length], dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.array([0], dtype=np.int64),
        )
    # merge overlapping intervals before building prefix totals
    clipped.sort()
    merged = [clipped[0]]
    for start, end in clipped[1:]:
        prevStart, prevEnd = merged[-1]
        if start <= prevEnd:
            if end > prevEnd:
                merged[-1] = (prevStart, end)
        else:
            merged.append((start, end))
    starts = np.fromiter((item[0] for item in merged), dtype=np.int64, count=len(merged))
    ends = np.fromiter((item[1] for item in merged), dtype=np.int64, count=len(merged))
    return (
        np.r_[starts, np.int64(length)],
        ends,
        np.r_[np.int64(0), np.cumsum(ends - starts, dtype=np.int64)],
    )


def _normalizeMaskMapping(mapping, chromosomeSizes, oneBased):
    normalized = {}
    minStart = 1 if oneBased else 0
    for chrom, rawIntervals in mapping.items():
        if not validIdentifier(chrom):
            raise InputError(kind="identifiers", context=str(chrom))
        if chrom not in chromosomeSizes:
            continue
        if isinstance(rawIntervals, (str, bytes)) or not isinstance(rawIntervals, Iterable):
            raise InputError(kind="region", context=chrom)
        pairs = []
        for item in rawIntervals:
            try:
                rawStart, rawEnd = item
            except (TypeError, ValueError) as exc:
                raise InputError(kind="region", context=chrom) from exc
            start = checkedInteger(rawStart, "mask start", minStart)
            end = checkedInteger(rawEnd, "mask end", 1)
            if oneBased:
                start -= 1
            if end <= start:
                raise InputError(kind="region", context=chrom)
            pairs.append((start, end))
        normalized[chrom] = tuple(pairs)
    return normalized


def _normalizeTrackMapping(mapping, chromosomeSizes, oneBased, strict):
    normalized = {}
    minStart = 1 if oneBased else 0
    for chrom, rawIntervals in mapping.items():
        if not validIdentifier(chrom):
            raise InputError(kind="identifiers", context=str(chrom))
        if chrom not in chromosomeSizes:
            continue
        if isinstance(rawIntervals, (str, bytes)) or not isinstance(rawIntervals, Iterable):
            raise InputError(kind="region", context=chrom)
        chromLength = chromosomeSizes[chrom]
        rows = []
        invalidRows = []
        for item in rawIntervals:
            try:
                rawStart, rawEnd, rawValue = item
            except (TypeError, ValueError) as exc:
                raise InputError(kind="region", context=chrom) from exc
            start = checkedInteger(rawStart, "track start", minStart)
            end = checkedInteger(rawEnd, "track end", 1)
            if oneBased:
                start -= 1
            if end <= start:
                raise InputError(kind="region", context=chrom)
            if end > chromLength:
                if strict:
                    raise InputError(kind="region", context=chrom)
                start = min(start, chromLength)
                end = chromLength
                if end <= start:
                    continue
            if isinstance(rawValue, (bool, np.bool_)):
                raise InputError(kind="scalar", context="track value")
            try:
                val = float(rawValue)
            except (TypeError, ValueError) as exc:
                raise InputError(kind="scalar", context="track value") from exc
            if math.isfinite(val):
                rows.append((start, end, val))
            else:
                invalidRows.append((start, end))

        rows.sort(key=lambda r: (r[0], r[1]))
        # reject overlapping numeric intervals so prefix integrals stay disjoint
        for idx in range(1, len(rows)):
            if rows[idx][0] < rows[idx - 1][1]:
                raise InputError(kind="region", context=chrom)

        if invalidRows:
            invalidRows.sort()
            if strict:
                for idx in range(1, len(invalidRows)):
                    if invalidRows[idx][0] < invalidRows[idx - 1][1]:
                        raise InputError(kind="region", context=chrom)
            # merge invalid intervals before overlap check
            mergedInvalid = [invalidRows[0]]
            for start, end in invalidRows[1:]:
                prevStart, prevEnd = mergedInvalid[-1]
                if start <= prevEnd:
                    if end > prevEnd:
                        mergedInvalid[-1] = (prevStart, end)
                else:
                    mergedInvalid.append((start, end))
            if strict and rows:
                rowIdx = 0
                invIdx = 0
                while rowIdx < len(rows) and invIdx < len(mergedInvalid):
                    rStart, rEnd, _ = rows[rowIdx]
                    iStart, iEnd = mergedInvalid[invIdx]
                    if rEnd <= iStart:
                        rowIdx += 1
                    elif iEnd <= rStart:
                        invIdx += 1
                    else:
                        raise InputError(kind="region", context=chrom)
            invStarts = np.fromiter(
                (item[0] for item in mergedInvalid), dtype=np.int64, count=len(mergedInvalid)
            )
            invEnds = np.fromiter(
                (item[1] for item in mergedInvalid), dtype=np.int64, count=len(mergedInvalid)
            )
        else:
            invStarts = np.empty(0, dtype=np.int64)
            invEnds = np.empty(0, dtype=np.int64)

        starts = np.fromiter((item[0] for item in rows), dtype=np.int64, count=len(rows))
        ends = np.fromiter((item[1] for item in rows), dtype=np.int64, count=len(rows))
        values = np.fromiter((item[2] for item in rows), dtype=np.float64, count=len(rows))
        normalized[chrom] = (starts, ends, values, invStarts, invEnds)
    return normalized


@dataclass(frozen=True)
class IntervalMoments:
    """Per-interval overlap-weighted sums, squared sums, and covered bases."""

    weightedSum: np.ndarray
    weightedSumSquares: np.ndarray
    coveredBP: np.ndarray
    invalidMask: np.ndarray


@dataclass(frozen=True)
class TrackSpec:
    """Configuration for reading a continuous genomic track from a file or interval map."""

    source: str | Path | Mapping
    columns: tuple[int | str, int | str, int | str, int | str] = (0, 1, 2, 3)
    header: str | bool = "auto"
    delimiter: str | None = None
    commentPrefix: str = "#"
    oneBased: bool = False
    fill: float | None = None
    strict: bool = True

    def __post_init__(self):
        if not isinstance(self.source, Mapping):
            object.__setattr__(self, "source", _checkedPath(self.source, "source"))
        _checkedTableOptions(self.header, self.delimiter, self.commentPrefix, self.oneBased)
        object.__setattr__(self, "columns", _checkedColumns(self.columns, 4, self.header))
        if self.fill is not None:
            object.__setattr__(self, "fill", checkedReal(self.fill, "fill"))
        if type(self.strict) is not bool:
            raise InputError(kind="option", context="strict")


@dataclass(frozen=True)
class MaskSpec:
    """Configuration for reading a genomic mask from a file or interval map."""

    source: str | Path | Mapping
    columns: tuple[int | str, int | str, int | str] = (0, 1, 2)
    header: str | bool = "auto"
    delimiter: str | None = None
    commentPrefix: str = "#"
    oneBased: bool = False

    def __post_init__(self):
        if not isinstance(self.source, Mapping):
            object.__setattr__(self, "source", _checkedPath(self.source, "source"))
        _checkedTableOptions(self.header, self.delimiter, self.commentPrefix, self.oneBased)
        object.__setattr__(self, "columns", _checkedColumns(self.columns, 3, self.header))


@dataclass(frozen=True)
class MappabilityQuery:
    """Query specification for mappability within GenomicCovariates.query."""

    measure: str = "multiRead"
    flankBP: int = 0

    def __post_init__(self):
        if type(self.measure) is not str or self.measure not in _mappabilityMeasures:
            raise InputError(kind="option", context="measure")
        object.__setattr__(self, "flankBP", checkedFlankBP(self.flankBP))


@dataclass(frozen=True)
class SequenceQuery:
    """Query specification for base-subset sequence composition within GenomicCovariates.query."""

    bases: str = "GC"
    denominator: str = "valid"
    mode: str = "fraction"
    flankBP: int = 0

    def __post_init__(self):
        checkedBaseMask(self.bases)
        if type(self.denominator) is not str or self.denominator not in _sequenceDenominators:
            raise InputError(kind="option", context="denominator")
        if type(self.mode) is not str or self.mode not in _sequenceModes:
            raise InputError(kind="option", context="mode")
        object.__setattr__(self, "flankBP", checkedFlankBP(self.flankBP))


@dataclass(frozen=True)
class TrackQuery:
    """Query specification for a registered continuous track within GenomicCovariates.query."""

    name: str
    stat: str = "mean"
    fill: float | None | object = _UNSET
    flankBP: int = 0

    def __post_init__(self):
        if not validIdentifier(self.name):
            raise InputError(kind="identifiers", context="name")
        if type(self.stat) is not str or self.stat not in _trackStats:
            raise InputError(kind="option", context="stat")
        if self.fill is not _UNSET and self.fill is not None:
            object.__setattr__(self, "fill", checkedReal(self.fill, "fill"))
        object.__setattr__(self, "flankBP", checkedFlankBP(self.flankBP))


@dataclass(frozen=True)
class MaskQuery:
    """Query specification for a default or registered mask within GenomicCovariates.query."""

    name: str
    mode: str = "fraction"
    flankBP: int = 0

    def __post_init__(self):
        if not validIdentifier(self.name):
            raise InputError(kind="identifiers", context="name")
        if type(self.mode) is not str or self.mode not in _maskModes:
            raise InputError(kind="option", context="mode")
        object.__setattr__(self, "flankBP", checkedFlankBP(self.flankBP))


@dataclass(frozen=True)
class _MappabilityTable:
    starts: np.ndarray
    ends: np.ndarray
    totals: np.ndarray
    moments: np.ndarray
    coveredStarts: np.ndarray
    coveredEnds: np.ndarray
    coveredTotals: np.ndarray


@dataclass(frozen=True)
class _MaskTable:
    starts: np.ndarray
    ends: np.ndarray
    totals: np.ndarray


@dataclass(frozen=True)
class _TrackTable:
    starts: np.ndarray
    ends: np.ndarray
    values: np.ndarray
    coveredTotals: np.ndarray
    shiftSums: np.ndarray
    shiftSumSq: np.ndarray
    shift: float
    invalidStarts: np.ndarray
    invalidEnds: np.ndarray
    invalidTotals: np.ndarray


def _buildTrackTable(starts, ends, values, invalidStarts, invalidEnds, length):
    starts = np.ascontiguousarray(starts, dtype=np.int64)
    ends = np.ascontiguousarray(ends, dtype=np.int64)
    values = np.ascontiguousarray(values, dtype=np.float64)
    invalidStarts = np.ascontiguousarray(invalidStarts, dtype=np.int64)
    invalidEnds = np.ascontiguousarray(invalidEnds, dtype=np.int64)

    widths = ends - starts
    # set chromosome shift c to first track value
    shift = float(values[0]) if values.size else 0.0
    shifted = values - shift
    widthFloat = widths.astype(np.float64)
    # build cumulative coveredBP, shifted sum, and shifted sum of squares
    coveredTotals = np.r_[np.int64(0), np.cumsum(widths, dtype=np.int64)]
    shiftSums = np.r_[0.0, np.cumsum(widthFloat * shifted, dtype=np.float64)]
    shiftSumSq = np.r_[0.0, np.cumsum(widthFloat * shifted * shifted, dtype=np.float64)]
    invalidTotals = np.r_[np.int64(0), np.cumsum(invalidEnds - invalidStarts, dtype=np.int64)]
    return _TrackTable(
        starts=np.r_[starts, np.int64(length)],
        ends=ends,
        values=values,
        coveredTotals=coveredTotals,
        shiftSums=shiftSums,
        shiftSumSq=shiftSumSq,
        shift=shift,
        invalidStarts=np.r_[invalidStarts, np.int64(length)],
        invalidEnds=invalidEnds,
        invalidTotals=invalidTotals,
    )


class GenomicCovariates:
    """Query local genomic covariates at arbitrary intervals across a genome assembly.

    - Unique mappability maps across 15 assemblies (hg38 and mm10 bundled; others
      downloaded on demand into the cache), or from a local .npz path via ``mappability``.
    - Sequence composition from local .2bit or indexed FASTA files, or cached assembly .2bit downloads.
    - Generic continuous tracks.
    - Genomic masks.
    """

    k = 50

    def __init__(
        self,
        assembly: str | None = None,
        *,
        chromosomeSizes: Mapping[str, int] | None = None,
        mappability: str | Path | None = None,
        sequence: str | Path | None = None,
        tracks: Mapping[str, str | Path | TrackSpec | Mapping] | None = None,
        masks: Mapping[str, str | Path | MaskSpec | Mapping] | None = None,
        cacheDir: str | Path | None = None,
        allowDownload: bool | None = None,
        maxCachedChromosomes: int = 2,
    ):
        sizes = checkedCovariateSizes(assembly, chromosomeSizes)
        maxCached = checkedInteger(maxCachedChromosomes, "maxCachedChromosomes", 1)
        if allowDownload is not None and type(allowDownload) is not bool:
            raise InputError(kind="option", context="allowDownload")
        mappabilityPath = None if mappability is None else _checkedPath(mappability, "mappability")
        sequencePath = None if sequence is None else _checkedPath(sequence, "sequence")
        if cacheDir is not None and (
            not isinstance(cacheDir, (str, Path))
            or (isinstance(cacheDir, str) and not cacheDir)
            or "\0" in str(cacheDir)
        ):
            raise SourceError(kind="file", context="cacheDir")

        bundledMasks = set()
        if assembly is not None:
            if assembly in assemblyBlacklistRanges:
                bundledMasks.add("blacklist")
            bundledMasks.add("gaps")
        trackReserved = _reservedNames | bundledMasks

        registered = set()
        trackSpecs = {}
        trackMappings = {}
        if tracks is not None:
            if not isinstance(tracks, Mapping):
                raise InputError(kind="option", context="tracks")
            for name, entry in tracks.items():
                _checkFeatureName(name, registered, trackReserved)
                if isinstance(entry, TrackSpec):
                    spec = entry
                elif isinstance(entry, (str, Path, Mapping)):
                    spec = TrackSpec(source=entry)
                else:
                    raise InputError(kind="option", context=f"track {name}")
                if isinstance(spec.source, Mapping):
                    trackMappings[name] = _normalizeTrackMapping(
                        spec.source, sizes, spec.oneBased, spec.strict
                    )
                trackSpecs[name] = spec
                registered.add(name)

        maskSpecs = {}
        maskMappings = {}
        if masks is not None:
            if not isinstance(masks, Mapping):
                raise InputError(kind="option", context="masks")
            for name, entry in masks.items():
                _checkFeatureName(name, registered, _reservedNames)
                if isinstance(entry, MaskSpec):
                    spec = entry
                elif isinstance(entry, (str, Path, Mapping)):
                    spec = MaskSpec(source=entry)
                else:
                    raise InputError(kind="option", context=f"mask {name}")
                if isinstance(spec.source, Mapping):
                    maskMappings[name] = _normalizeMaskMapping(spec.source, sizes, spec.oneBased)
                maskSpecs[name] = spec
                registered.add(name)

        self._lock = RLock()
        self._closed = False
        self._assembly = assembly
        self._chromosomeSizes = sizes
        self._mappabilityPath = mappabilityPath
        self._sequencePath = sequencePath
        self._cacheDir = cacheDir
        self._allowDownload = allowDownload
        self._maxCachedChromosomes = maxCached
        self._tracks = trackSpecs
        self._trackMappings = trackMappings
        self._masks = maskSpecs
        self._maskMappings = maskMappings

        self._sequenceReader = None
        self._sequenceIsTwoBit = False
        self._mappabilityCache: OrderedDict[str, _MappabilityTable] = OrderedDict()
        self._sequenceCache: OrderedDict[str, object] = OrderedDict()
        self._trackCaches: dict[str, OrderedDict[str, _TrackTable]] = {
            name: OrderedDict() for name in trackSpecs
        }
        self._maskCaches: dict[str, OrderedDict[str, _MaskTable]] = {}
        self._fileLayouts: dict[tuple[bool, str], tuple] = {}
        self._unindexedData: dict[tuple[bool, str], dict] = {}
        self._gapsData: dict[str, list[tuple[int, int]]] | None = None

    @_locked
    def __enter__(self) -> GenomicCovariates:
        self._checkOpen()
        return self

    def __exit__(self, excType, excValue, traceback) -> None:
        self.close()

    @_locked
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        reader = self._sequenceReader
        self._sequenceReader = None
        if reader is not None:
            reader.close()
        self._mappabilityCache.clear()
        self._sequenceCache.clear()
        for cache in self._trackCaches.values():
            cache.clear()
        for cache in self._maskCaches.values():
            cache.clear()
        self._unindexedData.clear()
        self._gapsData = None

    @property
    def assembly(self) -> str | None:
        return self._assembly

    @property
    def chromosomeSizes(self) -> MappingProxyType:
        return self._chromosomeSizes

    @property
    def trackNames(self) -> tuple[str, ...]:
        return tuple(self._tracks)

    @property
    def maskNames(self) -> tuple[str, ...]:
        names = []
        if self._assembly is not None:
            if self._assembly in assemblyBlacklistRanges:
                names.append("blacklist")
            names.append("gaps")
        for name in self._masks:
            if name not in names:
                names.append(name)
        return tuple(names)

    def _checkOpen(self) -> None:
        if self._closed:
            raise SourceError(kind="closed")

    def _chromosomeLength(self, chromosome) -> int:
        if type(chromosome) is not str or chromosome not in self._chromosomeSizes:
            raise SourceError(kind="missing", context=str(chromosome))
        return self._chromosomeSizes[chromosome]

    def _cacheGet(self, cache, key):
        value = cache.get(key)
        if value is not None:
            cache.move_to_end(key)
        return value

    def _cachePut(self, cache, key, value):
        cache[key] = value
        cache.move_to_end(key)
        # remove oldest chromosome entry when cache exceeds limit
        while len(cache) > self._maxCachedChromosomes:
            cache.popitem(last=False)
        return value

    def _loadMappability(self, chromosome: str) -> _MappabilityTable:
        cached = self._cacheGet(self._mappabilityCache, chromosome)
        if cached is not None:
            return cached

        length = self._chromosomeSizes[chromosome]
        # use local file, bundled resource, or cached download
        if self._mappabilityPath is not None:
            target = Path(self._mappabilityPath)
            fileContext = self._mappabilityPath
            missingPrefix = self._mappabilityPath
        else:
            resource = files("ccounts") / "mappability" / f"{self._assembly}.k50.npz"
            if resource.is_file():
                target = resource
                fileContext = str(resource)
            else:
                target = ensureAssemblyMappability(
                    self._assembly, cacheDir=self._cacheDir, allowDownload=self._allowDownload
                )
                fileContext = str(target)
            missingPrefix = self._assembly

        try:
            with target.open("rb") as source:
                loaded = np.load(source, allow_pickle=False)
                if not isinstance(loaded, np.lib.npyio.NpzFile):
                    raise SourceError(kind="file", context=fileContext)
                with loaded as archive:
                    if chromosome not in archive:
                        raise SourceError(kind="missing", context=f"{missingPrefix}/{chromosome}")
                    runBytes = archive[chromosome]
        except SourceError:
            raise
        except (OSError, EOFError, ValueError, zipfile.BadZipFile, zlib.error) as exc:
            raise SourceError(kind="file", context=fileContext) from exc

        edges = checkedMappabilityEdges(runBytes, length, self.k)
        starts = edges[1:-1:2]
        ends = edges[2::2]
        widths = ends - starts
        if starts.size:
            extendedEnds = np.minimum(ends + self.k - 1, length)
            groups = np.flatnonzero(np.r_[True, starts[1:] > extendedEnds[:-1]])
            coveredStarts = starts[groups]
            coveredEnds = extendedEnds[np.r_[groups[1:] - 1, ends.size - 1]]
        else:
            coveredStarts = np.empty(0, dtype=np.int64)
            coveredEnds = np.empty(0, dtype=np.int64)

        table = _MappabilityTable(
            starts=np.r_[starts, np.int64(length)],
            ends=np.ascontiguousarray(ends, dtype=np.int64),
            totals=np.r_[np.int64(0), np.cumsum(widths, dtype=np.int64)],
            moments=np.r_[np.int64(0), np.cumsum(widths * (starts + ends - 1) // 2, dtype=np.int64)],
            coveredStarts=np.r_[coveredStarts, np.int64(length)],
            coveredEnds=np.ascontiguousarray(coveredEnds, dtype=np.int64),
            coveredTotals=np.r_[np.int64(0), np.cumsum(coveredEnds - coveredStarts, dtype=np.int64)],
        )
        return self._cachePut(self._mappabilityCache, chromosome, table)

    def _openSequenceReader(self):
        if self._sequenceReader is not None:
            return self._sequenceReader

        from . import _covariates, _native

        # open sequence reader on first sequence query only
        if self._sequencePath is None:
            if self._assembly is None:
                raise SourceError(kind="missing", context="sequence")
            path = str(
                ensureAssemblyTwoBit(
                    self._assembly, cacheDir=self._cacheDir, allowDownload=self._allowDownload
                )
            )
        else:
            path = self._sequencePath

        # detect 2bit format from name or 4-byte header
        try:
            with open(path, "rb") as handle:
                headerBytes = handle.read(4)
        except OSError as exc:
            raise SourceError(kind="file", context=path) from exc
        isTwoBit = path.lower().endswith(".2bit") or headerBytes in _twoBitSignatures

        if isTwoBit:
            self._sequenceReader = _covariates._TwoBitFile(path)
            self._sequenceIsTwoBit = True
        else:
            self._sequenceReader = _native._FastaSource(path)
            self._sequenceIsTwoBit = False
        return self._sequenceReader

    def _loadSequence(self, chromosome: str):
        cached = self._cacheGet(self._sequenceCache, chromosome)
        if cached is not None:
            return cached

        from . import _covariates

        reader = self._openSequenceReader()
        sourceSizes = reader.chromosomeSizes
        if chromosome not in sourceSizes:
            raise SourceError(kind="missing", context=chromosome)
        expectedLength = self._chromosomeSizes[chromosome]
        if sourceSizes[chromosome] != expectedLength:
            raise InputError(kind="grid", context=chromosome)

        if self._sequenceIsTwoBit:
            table = reader.loadChromosome(chromosome)
        else:
            validWords, highWords, lowWords, blockCounts = reader.loadBitplanes(
                chromosome, expectedLength
            )
            table = _covariates._SequenceTable.fromBitplanes(
                expectedLength, validWords, highWords, lowWords, blockCounts
            )
        return self._cachePut(self._sequenceCache, chromosome, table)

    def _readIntervalFile(self, name: str, path: str, spec, chromosome: str, isMask: bool):
        from . import _native

        key = (isMask, name)
        layout = self._fileLayouts.get(key)
        if layout is None:
            chromCol, startCol, endCol, valueCol, skipLines = _resolveTableLayout(
                path, spec.columns, spec.header, spec.delimiter, spec.commentPrefix, isMask
            )
            indexPath = bedGraphIndex(path)
            useTabix = (
                indexPath is not None
                and chromCol == 0
                and startCol == 1
                and endCol == 2
                and skipLines == 0
                and not spec.oneBased
            )
            layout = (chromCol, startCol, endCol, valueCol, skipLines, indexPath if useTabix else None)
            self._fileLayouts[key] = layout

        chromCol, startCol, endCol, valueCol, skipLines, indexPath = layout
        strict = False if isMask else spec.strict
        length = self._chromosomeSizes[chromosome]
        if indexPath is not None:
            return _native._readTrackIntervals(
                path, indexPath, chromosome, length, chromCol, startCol, endCol, valueCol,
                spec.delimiter, spec.commentPrefix, skipLines, spec.oneBased, strict, isMask,
            )

        allData = self._unindexedData.get(key)
        if allData is None:
            allData = _native._readAllTrackIntervals(
                path, dict(self._chromosomeSizes), chromCol, startCol, endCol, valueCol,
                spec.delimiter, spec.commentPrefix, skipLines, spec.oneBased, strict, isMask,
            )
            self._unindexedData[key] = allData
        entry = allData.get(chromosome)
        if entry is not None:
            return entry
        emptyInt = np.empty(0, dtype=np.int64)
        return emptyInt, emptyInt, None if isMask else np.empty(0, dtype=np.float64), emptyInt, emptyInt

    def _loadTrack(self, name: str, chromosome: str) -> _TrackTable:
        cache = self._trackCaches[name]
        cached = self._cacheGet(cache, chromosome)
        if cached is not None:
            return cached

        if name in self._trackMappings:
            entry = self._trackMappings[name].get(chromosome)
            if entry is None:
                emptyInt = np.empty(0, dtype=np.int64)
                starts, ends, values, invalidStarts, invalidEnds = (
                    emptyInt, emptyInt, np.empty(0, dtype=np.float64), emptyInt, emptyInt
                )
            else:
                starts, ends, values, invalidStarts, invalidEnds = entry
        else:
            spec = self._tracks[name]
            starts, ends, values, invalidStarts, invalidEnds = self._readIntervalFile(
                name, spec.source, spec, chromosome, False
            )
        table = _buildTrackTable(
            starts, ends, values, invalidStarts, invalidEnds, self._chromosomeSizes[chromosome]
        )
        return self._cachePut(cache, chromosome, table)

    def _loadGapsData(self) -> dict[str, list[tuple[int, int]]]:
        if self._gapsData is not None:
            return self._gapsData
        grouped: dict[str, list[tuple[int, int]]] = {}
        resource = files("ccounts") / "data" / "gaps" / f"{self._assembly}.bed.gz"
        with resource.open("rb") as raw, gzip.open(raw, "rt", encoding="utf-8") as handle:
            for line in handle:
                fields = line.split()
                if fields and fields[0] in self._chromosomeSizes:
                    grouped.setdefault(fields[0], []).append((int(fields[1]), int(fields[2])))
        self._gapsData = grouped
        return grouped

    def _loadMask(self, name: str, chromosome: str) -> _MaskTable:
        cache = self._maskCaches.setdefault(name, OrderedDict())
        cached = self._cacheGet(cache, chromosome)
        if cached is not None:
            return cached

        length = self._chromosomeSizes[chromosome]
        if name in self._maskMappings:
            intervals = self._maskMappings[name].get(chromosome, ())
            return self._cachePut(cache, chromosome, _MaskTable(*_mergeIntervalList(intervals, length)))
        if name in self._masks:
            spec = self._masks[name]
            starts, ends, _, _, _ = self._readIntervalFile(name, spec.source, spec, chromosome, True)
            starts = np.ascontiguousarray(starts, dtype=np.int64)
            ends = np.ascontiguousarray(ends, dtype=np.int64)
            table = _MaskTable(
                starts=np.r_[starts, np.int64(length)],
                ends=ends,
                totals=np.r_[np.int64(0), np.cumsum(ends - starts, dtype=np.int64)],
            )
            return self._cachePut(cache, chromosome, table)
        if name == "blacklist":
            intervals = assemblyBlacklistRanges[self._assembly].get(chromosome, ())
            return self._cachePut(cache, chromosome, _MaskTable(*_mergeIntervalList(intervals, length)))
        intervals = self._loadGapsData().get(chromosome, ())
        return self._cachePut(cache, chromosome, _MaskTable(*_mergeIntervalList(intervals, length)))

    def _scoreMappability(self, chromosome, starts, ends, measure, flankBP):
        if self._assembly is None and self._mappabilityPath is None:
            raise SourceError(kind="missing", context="mappability")
        from . import _covariates

        table = self._loadMappability(chromosome)
        if measure == "singleRead":
            return _covariates._scoreIntervals(
                starts, ends, table.coveredStarts, table.coveredEnds, table.coveredTotals,
                flankBP=flankBP,
            )
        return _covariates._scoreIntervals(
            starts,
            ends,
            table.starts,
            table.ends,
            table.totals,
            startShift=self.k - 1 if measure == "multiRead" else 0,
            moments=table.moments if measure == "meanMultiRead" else None,
            k=self.k,
            flankBP=flankBP,
        )

    def _scoreSequence(
        self, chromosome, starts, ends, baseMask, denominatorMode, countMode, flankBP
    ):
        return self._loadSequence(chromosome).score(
            starts, ends, baseMask, denominatorMode, countMode, flankBP=flankBP
        )

    def _scoreTrack(self, name, chromosome, starts, ends, stat, fill, flankBP):
        if name not in self._tracks:
            raise SourceError(kind="missing", context=str(name))
        from . import _covariates

        spec = self._tracks[name]
        effectiveFill = spec.fill if fill is _UNSET else fill
        hasFill = effectiveFill is not None
        fillValue = 0.0 if effectiveFill is None else effectiveFill
        table = self._loadTrack(name, chromosome)
        result = _covariates._scoreTrackIntervals(
            starts, ends, table.starts, table.ends, table.values,
            table.coveredTotals, table.shiftSums, table.shiftSumSq, table.shift,
            table.invalidStarts, table.invalidEnds, table.invalidTotals,
            _trackStats[stat], hasFill, fillValue, flankBP=flankBP,
        )
        if stat == "moments":
            return IntervalMoments(*result)
        return result

    def _scoreMask(self, name, chromosome, starts, ends, mode, flankBP):
        if name not in self._masks:
            if name == "blacklist":
                if self._assembly is None or self._assembly not in assemblyBlacklistRanges:
                    raise SourceError(kind="missing", context="blacklist")
            elif name == "gaps":
                if self._assembly is None:
                    raise SourceError(kind="missing", context="gaps")
            else:
                raise SourceError(kind="missing", context=str(name))

        from . import _covariates

        table = self._loadMask(name, chromosome)
        return _covariates._scoreIntervals(
            starts, ends, table.starts, table.ends, table.totals,
            flankBP=flankBP, returnMode=_maskModes[mode],
        )

    def _resolveFeatureToken(self, token):
        if type(token) is not str or not token:
            raise InputError(kind="option", context=str(token))
        # map string feature names to typed query objects
        if token == "mappability":
            return MappabilityQuery()
        if token in self._masks:
            return MaskQuery(name=token)
        if token in self._tracks:
            return TrackQuery(name=token)
        if token in ("blacklist", "gaps"):
            return MaskQuery(name=token)
        if set(token.upper()).issubset(_baseLetters):
            return SequenceQuery(bases=token)
        raise InputError(kind="option", context=token)

    def _resolveFeatures(self, features):
        resolved = []
        if isinstance(features, Mapping):
            if not features:
                raise InputError(kind="option", context="features")
            for key, spec in features.items():
                if type(key) is not str or not key:
                    raise InputError(kind="identifiers", context=str(key))
                if isinstance(spec, str):
                    querySpec = self._resolveFeatureToken(spec)
                elif isinstance(spec, (MappabilityQuery, SequenceQuery, TrackQuery, MaskQuery)):
                    querySpec = spec
                else:
                    raise InputError(kind="option", context=f"feature {key}")
                resolved.append((key, querySpec))
            return resolved

        if isinstance(features, (str, bytes)) or not isinstance(features, Iterable):
            raise InputError(kind="option", context="features")
        seen = set()
        for token in features:
            if type(token) is not str or not token:
                raise InputError(kind="option", context="features")
            if token in seen:
                raise InputError(kind="identifiers", context=token)
            seen.add(token)
            resolved.append((token, self._resolveFeatureToken(token)))
        if not resolved:
            raise InputError(kind="option", context="features")
        return resolved

    @_locked
    def mappability(self, chromosome, starts, ends, *, measure="multiRead", flankBP=0):
        """Score 50-bp unique mappability over arbitrary intervals on a chromosome.

        Reads a local .npz path from ``mappability`` if given; otherwise uses bundled
        maps for hg38 and mm10 or downloads other assemblies on demand into the cache.

        Measures:

        - ``multiRead``: fraction of unique 50-mer starts overlapping each interval.
        - ``meanMultiRead``: mean per-base 50-mer coverage fraction across each interval.
        - ``singleRead``: fraction of bases covered by at least one unique 50-mer.
        - ``uniqueStart``: fraction of bases starting a unique 50-mer.
        - ``flankBP`` expands each interval symmetrically within chromosome bounds.
        """
        self._checkOpen()
        if type(measure) is not str or measure not in _mappabilityMeasures:
            raise InputError(kind="option", context="measure")
        flankBP = checkedFlankBP(flankBP)
        length = self._chromosomeLength(chromosome)
        starts, ends = checkedIntervalArrays(starts, ends, length)
        return self._scoreMappability(chromosome, starts, ends, measure, flankBP)

    @_locked
    def sequence(
        self, chromosome, starts, ends, bases="GC", *,
        denominator="valid", mode="fraction", flankBP=0,
    ):
        """Compute base-subset sequence composition over arbitrary intervals on a chromosome.

        Evaluates any nonempty, case-insensitive subset of ``'ACGT'`` (for example, ``'GC'`` or ``'AT'``):

        - ``mode='fraction'`` divides matching bases by valid ``A/C/G/T`` bases (``denominator='valid'``) or by interval width (``denominator='total'``).
        - ``mode='count'`` returns exact integer counts of matching bases.
        - ``flankBP`` expands each interval symmetrically within chromosome bounds.
        """
        self._checkOpen()
        baseMask = checkedBaseMask(bases)
        if type(denominator) is not str or denominator not in _sequenceDenominators:
            raise InputError(kind="option", context="denominator")
        if type(mode) is not str or mode not in _sequenceModes:
            raise InputError(kind="option", context="mode")
        flankBP = checkedFlankBP(flankBP)
        length = self._chromosomeLength(chromosome)
        starts, ends = checkedIntervalArrays(starts, ends, length)
        return self._scoreSequence(
            chromosome, starts, ends, baseMask, _sequenceDenominators[denominator],
            mode == "count", flankBP,
        )

    @_locked
    def track(
        self, chromosome, starts, ends, name, *,
        stat="mean", fill=_UNSET, flankBP=0,
    ):
        """Summarize a registered continuous track over arbitrary intervals on a chromosome.

        Statistics:

        - ``mean``, ``var``, and ``std``: overlap-weighted moments over covered bases (or filled with ``fill`` across missing bases).
        - ``coveredFraction``: fraction of bases covered by track intervals.
        - ``moments``: ``IntervalMoments`` holding overlap-weighted sums, squared sums, and covered bases.
        - ``flankBP`` expands each interval symmetrically within chromosome bounds.
        """
        self._checkOpen()
        if type(stat) is not str or stat not in _trackStats:
            raise InputError(kind="option", context="stat")
        if fill is not _UNSET and fill is not None:
            fill = checkedReal(fill, "fill")
        flankBP = checkedFlankBP(flankBP)
        if type(name) is not str or name not in self._tracks:
            raise SourceError(kind="missing", context=str(name))
        length = self._chromosomeLength(chromosome)
        starts, ends = checkedIntervalArrays(starts, ends, length)
        return self._scoreTrack(name, chromosome, starts, ends, stat, fill, flankBP)

    @_locked
    def mask(
        self, chromosome, starts, ends, name, *,
        mode="fraction", flankBP=0,
    ):
        """Summarize a default or registered mask over arbitrary intervals on a chromosome.

        Modes:

        - ``fraction``: fraction of bases covered by the mask.
        - ``count``: integer count of covered bases.
        - ``any``: boolean indicator of non-zero overlap.
        - ``flankBP`` expands each interval symmetrically within chromosome bounds.
        """
        self._checkOpen()
        if type(mode) is not str or mode not in _maskModes:
            raise InputError(kind="option", context="mode")
        flankBP = checkedFlankBP(flankBP)
        if type(name) is not str:
            raise SourceError(kind="missing", context=str(name))
        length = self._chromosomeLength(chromosome)
        starts, ends = checkedIntervalArrays(starts, ends, length)
        return self._scoreMask(name, chromosome, starts, ends, mode, flankBP)

    @_locked
    def query(self, chromosome, starts, ends, features):
        """Evaluate multiple covariates over shared intervals and return a dictionary of result arrays."""
        self._checkOpen()
        length = self._chromosomeLength(chromosome)
        starts, ends = checkedIntervalArrays(starts, ends, length)
        resolved = self._resolveFeatures(features)

        results = {}
        for key, spec in resolved:
            if isinstance(spec, MappabilityQuery):
                results[key] = self._scoreMappability(
                    chromosome, starts, ends, spec.measure, spec.flankBP
                )
            elif isinstance(spec, SequenceQuery):
                results[key] = self._scoreSequence(
                    chromosome, starts, ends, checkedBaseMask(spec.bases),
                    _sequenceDenominators[spec.denominator], spec.mode == "count", spec.flankBP,
                )
            elif isinstance(spec, TrackQuery):
                results[key] = self._scoreTrack(
                    spec.name, chromosome, starts, ends, spec.stat, spec.fill, spec.flankBP
                )
            else:
                results[key] = self._scoreMask(
                    spec.name, chromosome, starts, ends, spec.mode, spec.flankBP
                )
        return results

    @_locked
    def forGrid(self, grid, chromosome, features, *, startBP=0, endBP=None):
        """Evaluate multiple covariates over a GridSpec region on one chromosome."""
        self._checkOpen()
        if not isinstance(grid, GridSpec):
            raise InputError(kind="grid")
        if (
            type(chromosome) is not str
            or chromosome not in grid.chromosomeSizes
            or chromosome not in self._chromosomeSizes
        ):
            raise SourceError(kind="missing", context=str(chromosome))
        if grid.chromosomeSizes[chromosome] != self._chromosomeSizes[chromosome]:
            raise InputError(kind="grid", context=chromosome)
        starts, ends = grid.binEdges(chromosome, startBP, endBP)
        return self.query(chromosome, starts, ends, features)

    @_locked
    def forBlock(self, block, features):
        """Evaluate multiple covariates over the bins of a CountBlock."""
        self._checkOpen()
        if not isinstance(block, CountBlock):
            raise InputError(kind="option", context="block")
        return self.forGrid(
            block.grid,
            block.chromosome,
            features,
            startBP=block.startBP,
            endBP=block.endBP,
        )
