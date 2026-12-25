from collections.abc import Mapping
import math
import operator
from types import MappingProxyType

import numpy as np

from .exceptions import CountError, InputError, SourceError
from .genomes import assemblyChromosomeSizes

coordinateLimit = 2**31 - 1
_baseBit = {"T": 1, "C": 2, "A": 4, "G": 8}


def validIdentifier(value):
    return (
        isinstance(value, str)
        and bool(value)
        and "\0" not in value
        and not any(c.isspace() for c in value)
    )


def checkedInteger(value, name, minimum=0, maximum=coordinateLimit):
    if isinstance(value, (bool, np.bool_)):
        raise InputError(kind="integer", context=name)
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise InputError(kind="integer", context=name) from exc
    if result < minimum or result > maximum:
        raise InputError(kind="integer", context=name)
    return int(result)


def checkedReal(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise InputError(kind="scalar", context=name)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise InputError(kind="scalar", context=name) from exc
    if not math.isfinite(result):
        raise InputError(kind="scalar", context=name)
    return result


def selectedSamples(requested, available):
    selected = tuple(available if requested is None else requested)
    if not selected or len(set(selected)) != len(selected):
        raise InputError(kind="identifiers")
    if any(sampleID not in available for sampleID in selected):
        raise SourceError(kind="missing")
    return selected


def checkCountValues(values):
    if values.dtype.kind not in "biuf":
        raise CountError()
    if values.dtype.kind == "f" and (
        not np.isfinite(values).all() or np.any(values != np.rint(values))
    ):
        raise CountError()
    if np.any(values < 0):
        raise CountError()
    return values


def checkOutputArray(out, shape, dtype):
    if (
        out.shape != shape
        or out.dtype != dtype
        or not out.flags.c_contiguous
        or not out.flags.writeable
    ):
        raise InputError(kind="output")
    return out


def checkedCovariateSizes(assembly, chromosomeSizes):
    if assembly is None and chromosomeSizes is None:
        raise InputError(kind="grid")
    if assembly is not None and (
        type(assembly) is not str or assembly not in assemblyChromosomeSizes
    ):
        raise SourceError(kind="missing", context=str(assembly))
    if chromosomeSizes is None:
        return assemblyChromosomeSizes[assembly]
    if not isinstance(chromosomeSizes, Mapping):
        raise InputError(kind="grid", context="chromosomeSizes")
    sizes = {}
    for name, value in chromosomeSizes.items():
        if not validIdentifier(name):
            raise InputError(kind="identifiers")
        sizes[name] = checkedInteger(value, "chromosome length", 1)
    if not sizes:
        raise InputError(kind="grid", context="chromosomeSizes")
    if assembly is not None:
        assemblySizes = assemblyChromosomeSizes[assembly]
        for name, length in sizes.items():
            if assemblySizes.get(name) != length:
                raise InputError(kind="grid", context="covariate reference")
    return MappingProxyType(sizes)


def checkedMappabilityEdges(runBytes, chromosomeLength, k):
    if runBytes.dtype != np.uint8 or runBytes.ndim != 2 or runBytes.shape[0] != 4:
        raise SourceError(kind="metadata", context="mappability encoding")
    runLengths = np.ascontiguousarray(runBytes.T).view("<u4").reshape(-1)
    if (
        runLengths.size % 2 == 0
        or (runLengths[1:] == 0).any()
        or runLengths[-1] < min(chromosomeLength, k - 1)
    ):
        raise SourceError(kind="metadata", context="mappability runs")
    edges = np.r_[np.int64(0), np.cumsum(runLengths, dtype=np.int64)]
    if edges[-1] != chromosomeLength:
        raise SourceError(kind="metadata", context="mappability runs")
    return edges


def checkedIntervalArrays(starts, ends, chromosomeLength):
    starts, ends = np.broadcast_arrays(np.asarray(starts), np.asarray(ends))
    if starts.dtype.kind not in "iu" or ends.dtype.kind not in "iu":
        raise InputError(kind="integer", context="intervals")
    if (starts < 0).any() or (ends > chromosomeLength).any() or (ends <= starts).any():
        raise InputError(kind="region", context="intervals")
    return starts.astype(np.int64, copy=False), ends.astype(np.int64, copy=False)


def checkedBaseMask(bases):
    if type(bases) is not str or not bases:
        raise InputError(kind="option", context="bases")
    # map A, C, G, T letters to UCSC 4-bit base mask
    mask = 0
    for letter in bases.upper():
        bit = _baseBit.get(letter)
        if bit is None:
            raise InputError(kind="option", context="bases")
        mask |= bit
    return mask


def checkedFlankBP(flankBP):
    return checkedInteger(flankBP, "flankBP", 0)
