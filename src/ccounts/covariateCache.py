from dataclasses import dataclass
import hashlib
import http.client
import os
from pathlib import Path
import sys
import tempfile
from types import MappingProxyType
import urllib.error
import urllib.request

from tqdm import tqdm

from .exceptions import InputError, SourceError


@dataclass(frozen=True)
class _CachedSource:
    url: str
    sha256: str
    filename: str


assemblySequenceSources = MappingProxyType(
    {
        "hg19": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.2bit",
            sha256="797bdb4391cbe23bd30268d41d0d86676fd7b36b7f8e76797b1882d585766fa3",
            filename="hg19.2bit",
        ),
        "hg38": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
            sha256="1f67aaa17a77b327738fe750ab37430a85dddf73c7d9189385ad1839259acec0",
            filename="hg38.2bit",
        ),
        "hs1": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/hs1/bigZips/hs1.2bit",
            sha256="cc9de47ce524d49fb7b85bbd915d50e2a3d3c7ca5bfbc1f8f155fa339e4044cf",
            filename="hs1.2bit",
        ),
        "mm10": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit",
            sha256="4de06ca0bfca5417ae3782c09cf2caf7afc97c190172f60dc07b783f1bc6f39d",
            filename="mm10.2bit",
        ),
        "mm39": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.2bit",
            sha256="40b4c36f83e761a40ba6d1b5357435ae56dd4df4db6cbafd7f5b1a4c85c2e360",
            filename="mm39.2bit",
        ),
        "rn6": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/rn6/bigZips/rn6.2bit",
            sha256="a9d42d94b81c20caa7eeb74c4a16f36806948224a39efc43d0c6b949cf49004c",
            filename="rn6.2bit",
        ),
        "rn7": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/rn7/bigZips/rn7.2bit",
            sha256="5e889e630606e6671c3c5304d6dde749d688612c3b30d89c0637e3f2d17ae04a",
            filename="rn7.2bit",
        ),
        "rn8": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/hubs/GCF/036/323/735/GCF_036323735.1/GCF_036323735.1.2bit",
            sha256="6bf0ef84dfe5b5f77d17c8781ed22714ddf79f2bbafd388bf248493a01ea3cb8",
            filename="rn8.2bit",
        ),
        "dm3": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/dm3/bigZips/dm3.2bit",
            sha256="b72fe445961b3d86a33426f42a38c082f5b3f575cdda8334d49262c7774a2fe4",
            filename="dm3.2bit",
        ),
        "dm6": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.2bit",
            sha256="b3398a77b4ec61372fdd3cb9af158fa8ec38e0d16a4d3e4cca4646932afb5096",
            filename="dm6.2bit",
        ),
        "ce10": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/ce10/bigZips/ce10.2bit",
            sha256="03bd33b457143ab888228ce3009acc95bab74c922ef8102d79477adbe1b6798d",
            filename="ce10.2bit",
        ),
        "ce11": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/ce11/bigZips/ce11.2bit",
            sha256="18de2f321a1324a00968154bb62dadc78ac6469f5ac4933ab28f10bf57733d7c",
            filename="ce11.2bit",
        ),
        "sacCer2": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/sacCer2/bigZips/sacCer2.2bit",
            sha256="b15c9d49333cb1803f6f2ee3b453cb81bbe5aa604e3733131d26555c9b77a36f",
            filename="sacCer2.2bit",
        ),
        "sacCer3": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/sacCer3/bigZips/sacCer3.2bit",
            sha256="b061b22fdce3cb82c24d85101bc6eae98d23ea7194c1888c966b5446dd7909ab",
            filename="sacCer3.2bit",
        ),
        "danRer11": _CachedSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/danRer11/bigZips/danRer11.2bit",
            sha256="a4cdd495a49cd5c0c63657534fdc8c4f140b785f4ac478ba693022e560537461",
            filename="danRer11.2bit",
        ),
    }
)

_mappabilityBaseURL = (
    "https://raw.githubusercontent.com/nolan-h-hamilton/ccounts/"
    "7d8a7836c693c2b36322fa27026d6af1eb4e3db1/src/ccounts/mappability"
)

assemblyMappabilitySources = MappingProxyType(
    {
        "hg19": _CachedSource(
            url=f"{_mappabilityBaseURL}/hg19.k50.npz",
            sha256="475f5e49b62e4c10a0a417f6bc37fdb66b8bedb44beb733f08cbd2a52ac091e6",
            filename="hg19.k50.npz",
        ),
        "hg38": _CachedSource(
            url=f"{_mappabilityBaseURL}/hg38.k50.npz",
            sha256="e3f64dcdf60b02181209f0b31db32b5da7f260fe14536436634d1e7324a91520",
            filename="hg38.k50.npz",
        ),
        "hs1": _CachedSource(
            url=f"{_mappabilityBaseURL}/hs1.k50.npz",
            sha256="916ab08be0447fab07c07ab186abd382dbb29d46fe210ab7cff38731e8fa5a72",
            filename="hs1.k50.npz",
        ),
        "mm10": _CachedSource(
            url=f"{_mappabilityBaseURL}/mm10.k50.npz",
            sha256="ef2ea7c78acb1288b3f5ad00fba18b315130c1d8519c60dc740313fa3e075780",
            filename="mm10.k50.npz",
        ),
        "mm39": _CachedSource(
            url=f"{_mappabilityBaseURL}/mm39.k50.npz",
            sha256="88e37ca9e9235f7a625b02c29c636a00ddf6232c9cb2534903604e1118577dd8",
            filename="mm39.k50.npz",
        ),
        "rn6": _CachedSource(
            url=f"{_mappabilityBaseURL}/rn6.k50.npz",
            sha256="25b753f7221c23d0fb38887a4f119fc21194a1a474c41590efc9490da6b664b7",
            filename="rn6.k50.npz",
        ),
        "rn7": _CachedSource(
            url=f"{_mappabilityBaseURL}/rn7.k50.npz",
            sha256="d7f2d4805b0f1697b7d807f8b1232bfb3a5799082099b35ab616cebf54daf945",
            filename="rn7.k50.npz",
        ),
        "rn8": _CachedSource(
            url=f"{_mappabilityBaseURL}/rn8.k50.npz",
            sha256="cfb8e7c16a30e0298bad26a2f24935d2747fa92788943bd2d4cf189d6f226bca",
            filename="rn8.k50.npz",
        ),
        "dm3": _CachedSource(
            url=f"{_mappabilityBaseURL}/dm3.k50.npz",
            sha256="191b53142006f3711c1a37f2bee34548ec9078d987a48e7531084407d609b00b",
            filename="dm3.k50.npz",
        ),
        "dm6": _CachedSource(
            url=f"{_mappabilityBaseURL}/dm6.k50.npz",
            sha256="db4d787f4b77d469b62e4e15bdb15811d29e80734e6014881b20a06c4801f00d",
            filename="dm6.k50.npz",
        ),
        "ce10": _CachedSource(
            url=f"{_mappabilityBaseURL}/ce10.k50.npz",
            sha256="e0361ac979ea340d4e6502c64a3160d5f441bdd21b8027996449c877b31f3de1",
            filename="ce10.k50.npz",
        ),
        "ce11": _CachedSource(
            url=f"{_mappabilityBaseURL}/ce11.k50.npz",
            sha256="b5da54bc45a3470f06b28b00aa3e909c12ccd8d0e420201f6f63799575f6ce3e",
            filename="ce11.k50.npz",
        ),
        "sacCer2": _CachedSource(
            url=f"{_mappabilityBaseURL}/sacCer2.k50.npz",
            sha256="3e96e62d0bf64c8958daab6e91aa140c48118a7b949bca1b3f23fdbca4ea5b02",
            filename="sacCer2.k50.npz",
        ),
        "sacCer3": _CachedSource(
            url=f"{_mappabilityBaseURL}/sacCer3.k50.npz",
            sha256="e14b7c81819b76f998d8a393b2563f9f192e8a332b4b2a2493544db656dbc865",
            filename="sacCer3.k50.npz",
        ),
        "danRer11": _CachedSource(
            url=f"{_mappabilityBaseURL}/danRer11.k50.npz",
            sha256="8448af06ca1395b6c24aecba15257d0ed8c4b68be94f4b970d57eca757fa00ee",
            filename="danRer11.k50.npz",
        ),
    }
)


def resolveCacheDir(cacheDir=None, *, subdir="sequences") -> Path:
    """Resolve the cache directory for downloaded assembly covariate files."""
    if cacheDir is not None:
        return Path(cacheDir).expanduser()
    envCache = os.environ.get("CCOUNTS_CACHE_DIR", "").strip()
    if envCache:
        return Path(envCache).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "ccounts" / subdir
    return Path.home() / ".cache" / "ccounts" / subdir


def resolveAllowDownload(allowDownload=None) -> bool:
    if allowDownload is not None:
        if type(allowDownload) is not bool:
            raise InputError(kind="option", context="allowDownload")
        return allowDownload
    return os.environ.get("CCOUNTS_OFFLINE", "").strip().lower() not in (
        "1",
        "true",
        "yes",
    )


_sequenceManualSource = "UCSC Genome Browser: https://hgdownload.soe.ucsc.edu/goldenPath/"
_mappabilityManualSource = (
    "ccounts repository: https://github.com/nolan-h-hamilton/ccounts/tree/main/src/ccounts/mappability"
)


def _manualDownloadContext(
    assembly, source, target, manualSource, localOption, localFormat
) -> str:
    return (
        f"{assembly}. Download {source.url} ({manualSource}) and save to {target}, "
        f"or pass a local {localFormat} via GenomicCovariates(..., {localOption}=...)"
    )


def _ensureCachedFile(
    assembly,
    sources,
    *,
    subdir,
    covariateName,
    resourceType,
    manualSource,
    localOption,
    localFormat,
    cacheDir=None,
    allowDownload=None,
    timeoutSeconds=60,
) -> Path:
    if type(assembly) is not str or assembly not in sources:
        raise SourceError(kind="missing", context=str(assembly))

    source = sources[assembly]
    resolvedDir = resolveCacheDir(cacheDir, subdir=subdir)
    target = resolvedDir / source.filename

    # return cached file without network access when present
    if target.is_file():
        return target

    errorContext = _manualDownloadContext(
        assembly, source, target, manualSource, localOption, localFormat
    )

    # check download flag before opening network connection
    if not resolveAllowDownload(allowDownload):
        raise SourceError(kind="offline", context=errorContext)

    tmpPath = None
    started = False
    try:
        resolvedDir.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        with tempfile.NamedTemporaryFile(
            dir=resolvedDir,
            prefix=f".{source.filename}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmpPath = Path(handle.name)
            sys.stderr.write(
                f"Covariate {covariateName} requires a {resourceType} "
                f"and none was specified...downloading from {source.url}\n"
            )
            sys.stderr.flush()
            started = True
            with urllib.request.urlopen(source.url, timeout=timeoutSeconds) as response:
                totalBytes = None
                rawLength = response.headers.get("Content-Length")
                if rawLength is not None:
                    try:
                        parsedLength = int(rawLength)
                    except ValueError:
                        parsedLength = 0
                    if parsedLength > 0:
                        totalBytes = parsedLength

                # read 64 KiB blocks while updating SHA-256 and progress
                with tqdm(
                    total=totalBytes,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=source.filename,
                    file=sys.stderr,
                ) as progress:
                    while True:
                        block = response.read(1 << 16)
                        if not block:
                            break
                        handle.write(block)
                        hasher.update(block)
                        progress.update(len(block))
            handle.flush()
            os.fsync(handle.fileno())

        # verify digest before replacing target
        if hasher.hexdigest() != source.sha256:
            tmpPath.unlink(missing_ok=True)
            tmpPath = None
            sys.stderr.write("FAILED.\n")
            sys.stderr.flush()
            raise SourceError(kind="checksum", context=errorContext)

        sys.stderr.write("DONE.\n")
        sys.stderr.write(f"Writing to cache: {target}\n")
        sys.stderr.flush()
        os.replace(tmpPath, target)
        tmpPath = None
        return target
    except SourceError:
        raise
    except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
        if started:
            sys.stderr.write("FAILED.\n")
            sys.stderr.flush()
        raise SourceError(kind="io", context=errorContext) from exc
    finally:
        if tmpPath is not None:
            try:
                tmpPath.unlink(missing_ok=True)
            except OSError:
                pass


def ensureAssemblyTwoBit(
    assembly,
    *,
    cacheDir=None,
    allowDownload=None,
    timeoutSeconds=60,
) -> Path:
    """Return a local .2bit path for a supported assembly, downloading and verifying it if absent."""
    return _ensureCachedFile(
        assembly,
        assemblySequenceSources,
        subdir="sequences",
        covariateName="sequence",
        resourceType="sequence (.2bit) file",
        manualSource=_sequenceManualSource,
        localOption="sequence",
        localFormat=".2bit or indexed FASTA file",
        cacheDir=cacheDir,
        allowDownload=allowDownload,
        timeoutSeconds=timeoutSeconds,
    )


def ensureAssemblyMappability(
    assembly,
    *,
    cacheDir=None,
    allowDownload=None,
    timeoutSeconds=60,
) -> Path:
    """Return a local mappability path for a supported assembly, downloading and verifying it if absent."""
    return _ensureCachedFile(
        assembly,
        assemblyMappabilitySources,
        subdir="mappability",
        covariateName="mappability",
        resourceType="mappability (.k50.npz) file",
        manualSource=_mappabilityManualSource,
        localOption="mappability",
        localFormat=".k50.npz file",
        cacheDir=cacheDir,
        allowDownload=allowDownload,
        timeoutSeconds=timeoutSeconds,
    )
