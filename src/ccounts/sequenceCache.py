from dataclasses import dataclass
import hashlib
import http.client
import os
from pathlib import Path
import tempfile
from types import MappingProxyType
import urllib.error
import urllib.request

from .exceptions import InputError, SourceError


@dataclass(frozen=True)
class _SequenceSource:
    url: str
    sha256: str
    filename: str


assemblySequenceSources = MappingProxyType(
    {
        "hg19": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.2bit",
            sha256="797bdb4391cbe23bd30268d41d0d86676fd7b36b7f8e76797b1882d585766fa3",
            filename="hg19.2bit",
        ),
        "hg38": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.2bit",
            sha256="1f67aaa17a77b327738fe750ab37430a85dddf73c7d9189385ad1839259acec0",
            filename="hg38.2bit",
        ),
        "hs1": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/hs1/bigZips/hs1.2bit",
            sha256="cc9de47ce524d49fb7b85bbd915d50e2a3d3c7ca5bfbc1f8f155fa339e4044cf",
            filename="hs1.2bit",
        ),
        "mm10": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/mm10/bigZips/mm10.2bit",
            sha256="4de06ca0bfca5417ae3782c09cf2caf7afc97c190172f60dc07b783f1bc6f39d",
            filename="mm10.2bit",
        ),
        "mm39": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/mm39/bigZips/mm39.2bit",
            sha256="40b4c36f83e761a40ba6d1b5357435ae56dd4df4db6cbafd7f5b1a4c85c2e360",
            filename="mm39.2bit",
        ),
        "rn6": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/rn6/bigZips/rn6.2bit",
            sha256="a9d42d94b81c20caa7eeb74c4a16f36806948224a39efc43d0c6b949cf49004c",
            filename="rn6.2bit",
        ),
        "rn7": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/rn7/bigZips/rn7.2bit",
            sha256="5e889e630606e6671c3c5304d6dde749d688612c3b30d89c0637e3f2d17ae04a",
            filename="rn7.2bit",
        ),
        "rn8": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/hubs/GCF/036/323/735/GCF_036323735.1/GCF_036323735.1.2bit",
            sha256="6bf0ef84dfe5b5f77d17c8781ed22714ddf79f2bbafd388bf248493a01ea3cb8",
            filename="rn8.2bit",
        ),
        "dm3": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/dm3/bigZips/dm3.2bit",
            sha256="b72fe445961b3d86a33426f42a38c082f5b3f575cdda8334d49262c7774a2fe4",
            filename="dm3.2bit",
        ),
        "dm6": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/dm6/bigZips/dm6.2bit",
            sha256="b3398a77b4ec61372fdd3cb9af158fa8ec38e0d16a4d3e4cca4646932afb5096",
            filename="dm6.2bit",
        ),
        "ce10": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/ce10/bigZips/ce10.2bit",
            sha256="03bd33b457143ab888228ce3009acc95bab74c922ef8102d79477adbe1b6798d",
            filename="ce10.2bit",
        ),
        "ce11": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/ce11/bigZips/ce11.2bit",
            sha256="18de2f321a1324a00968154bb62dadc78ac6469f5ac4933ab28f10bf57733d7c",
            filename="ce11.2bit",
        ),
        "sacCer2": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/sacCer2/bigZips/sacCer2.2bit",
            sha256="b15c9d49333cb1803f6f2ee3b453cb81bbe5aa604e3733131d26555c9b77a36f",
            filename="sacCer2.2bit",
        ),
        "sacCer3": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/sacCer3/bigZips/sacCer3.2bit",
            sha256="b061b22fdce3cb82c24d85101bc6eae98d23ea7194c1888c966b5446dd7909ab",
            filename="sacCer3.2bit",
        ),
        "danRer11": _SequenceSource(
            url="https://hgdownload.soe.ucsc.edu/goldenPath/danRer11/bigZips/danRer11.2bit",
            sha256="a4cdd495a49cd5c0c63657534fdc8c4f140b785f4ac478ba693022e560537461",
            filename="danRer11.2bit",
        ),
    }
)


def resolveCacheDir(cacheDir=None) -> Path:
    """Resolve the cache dir for downloaded assembly sequence files."""
    if cacheDir is not None:
        return Path(cacheDir).expanduser()
    envCache = os.environ.get("CCOUNTS_CACHE_DIR", "").strip()
    if envCache:
        return Path(envCache).expanduser()
    xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "ccounts" / "sequences"
    return Path.home() / ".cache" / "ccounts" / "sequences"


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


def ensureAssemblyTwoBit(
    assembly,
    *,
    cacheDir=None,
    allowDownload=None,
    timeoutSeconds=60,
) -> Path:
    """Return a local .2bit path for a bundled assembly, downloading and verifying it if absent."""
    if type(assembly) is not str or assembly not in assemblySequenceSources:
        raise SourceError(kind="missing", context=str(assembly))

    source = assemblySequenceSources[assembly]
    resolvedDir = resolveCacheDir(cacheDir)
    target = resolvedDir / source.filename

    # return cached file without network access when present
    if target.is_file():
        return target

    # check offline flag before opening network connection
    if not resolveAllowDownload(allowDownload):
        raise SourceError(kind="offline", context=assembly)

    tmpPath = None
    try:
        resolvedDir.mkdir(parents=True, exist_ok=True)
        hasher = hashlib.sha256()
        with tempfile.NamedTemporaryFile(
            dir=resolvedDir,
            prefix=f".{assembly}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmpPath = Path(handle.name)
            # read download in 1 MiB blocks while updating SHA-256
            with urllib.request.urlopen(source.url, timeout=timeoutSeconds) as response:
                while True:
                    block = response.read(1 << 20)
                    if not block:
                        break
                    handle.write(block)
                    hasher.update(block)
            handle.flush()
            os.fsync(handle.fileno())

        # verify before atomic replace
        if hasher.hexdigest() != source.sha256:
            tmpPath.unlink(missing_ok=True)
            tmpPath = None
            raise SourceError(kind="checksum", context=assembly)

        os.replace(tmpPath, target)
        tmpPath = None
        return target
    except SourceError:
        raise
    except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
        raise SourceError(kind="io", context=assembly) from exc
    finally:
        if tmpPath is not None:
            try:
                tmpPath.unlink(missing_ok=True)
            except OSError:
                pass
