#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif

#include "twoBit.h"
#include "messages.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    ccTwoBitSignature = 0x1A412743U,
    ccTwoBitSignatureSwapped = 0x4327411AU,
    ccTwoBitHeaderBytes = 16,
    ccTwoBitMinRecordBytes = 16
};

typedef struct {
    char *name;
    uint64_t offset;
    int64_t length;
} ccTwoBitEntry;

struct ccTwoBit {
    FILE *file;
    uint64_t fileSize;
    uint32_t version;
    int swapped;
    size_t seqCount;
    ccTwoBitEntry *entries;
    const ccTwoBitEntry **sorted;
};

static int ccFail(const char **error, const char *message) {
    if (error) *error = message;
    return -1;
}

static uint32_t ccSwap32(uint32_t x) {
    return ((x & 0x000000FFU) << 24) | ((x & 0x0000FF00U) << 8) |
           ((x & 0x00FF0000U) >> 8) | ((x & 0xFF000000U) >> 24);
}

static uint64_t ccSwap64(uint64_t x) {
    return ((uint64_t)ccSwap32((uint32_t)x) << 32) |
           (uint64_t)ccSwap32((uint32_t)(x >> 32));
}

static int ccReadExact(FILE *fp, void *buf, size_t size, const char **error) {
    if (size == 0) return 0;
    if (fread(buf, 1, size, fp) != size) {
        return ccFail(error, ferror(fp) ? ccInputReadFailed : ccInvalidTwoBit);
    }
    return 0;
}

static int ccReadU32(FILE *fp, int swapped, uint32_t *out, const char **error) {
    uint32_t value;
    if (ccReadExact(fp, &value, sizeof(value), error) != 0) return -1;
    *out = swapped ? ccSwap32(value) : value;
    return 0;
}

static int ccReadU64(FILE *fp, int swapped, uint64_t *out, const char **error) {
    uint64_t value;
    if (ccReadExact(fp, &value, sizeof(value), error) != 0) return -1;
    *out = swapped ? ccSwap64(value) : value;
    return 0;
}

static int ccCompareEntryPtr(const void *a, const void *b) {
    const ccTwoBitEntry *ea = *(const ccTwoBitEntry *const *)a;
    const ccTwoBitEntry *eb = *(const ccTwoBitEntry *const *)b;
    return strcmp(ea->name, eb->name);
}

static const ccTwoBitEntry *ccFindEntry(const ccTwoBit *handle, const char *name) {
    size_t low = 0, high = handle->seqCount;

    while (low < high) {
        size_t mid = low + (high - low) / 2;
        int cmp = strcmp(handle->sorted[mid]->name, name);
        if (cmp == 0) return handle->sorted[mid];
        if (cmp < 0) low = mid + 1;
        else high = mid;
    }
    return NULL;
}

int ccTwoBitOpen(const char *path, ccTwoBit **out, const char **error) {
    ccTwoBit *handle;
    uint32_t header[4];
    uint32_t version, seqCount, reserved;
    off_t endOffset, indexEnd;
    uint64_t minEntryBytes;

    *out = NULL;
    if (!path) return ccFail(error, ccInputOpenFailed);

    handle = calloc(1, sizeof(*handle));
    if (!handle) return ccFail(error, ccAllocationFailed);

    handle->file = fopen(path, "rb");
    if (!handle->file) {
        ccFail(error, ccInputOpenFailed);
        goto fail;
    }
    if (ccReadExact(handle->file, header, sizeof(header), error) != 0) goto fail;

    // detect byte order from 2bit signature
    if (header[0] == ccTwoBitSignature) handle->swapped = 0;
    else if (header[0] == ccTwoBitSignatureSwapped) handle->swapped = 1;
    else {
        ccFail(error, ccInvalidTwoBit);
        goto fail;
    }

    version = handle->swapped ? ccSwap32(header[1]) : header[1];
    seqCount = handle->swapped ? ccSwap32(header[2]) : header[2];
    reserved = handle->swapped ? ccSwap32(header[3]) : header[3];
    if (version > 1 || reserved != 0) {
        ccFail(error, ccInvalidTwoBit);
        goto fail;
    }
    handle->version = version;

    if (fseeko(handle->file, 0, SEEK_END) != 0) {
        ccFail(error, ccInputReadFailed);
        goto fail;
    }
    endOffset = ftello(handle->file);
    if (endOffset < ccTwoBitHeaderBytes) {
        ccFail(error, endOffset < 0 ? ccInputReadFailed : ccInvalidTwoBit);
        goto fail;
    }
    handle->fileSize = (uint64_t)endOffset;

    if (fseeko(handle->file, ccTwoBitHeaderBytes, SEEK_SET) != 0) {
        ccFail(error, ccInputReadFailed);
        goto fail;
    }

    minEntryBytes = version == 0 ? 5ULL : 9ULL;
    if ((uint64_t)seqCount > (handle->fileSize - ccTwoBitHeaderBytes) / minEntryBytes) {
        ccFail(error, ccInvalidTwoBit);
        goto fail;
    }

    handle->seqCount = (size_t)seqCount;
    if (handle->seqCount > 0) {
        handle->entries = calloc(handle->seqCount, sizeof(*handle->entries));
        handle->sorted = malloc(handle->seqCount * sizeof(*handle->sorted));
        if (!handle->entries || !handle->sorted) {
            ccFail(error, ccAllocationFailed);
            goto fail;
        }

        // read 32-bit offsets for version 0 and 64-bit for version 1
        for (size_t i = 0; i < handle->seqCount; ++i) {
            uint8_t nameSize = 0;
            uint64_t offset;
            char *name;

            if (ccReadExact(handle->file, &nameSize, 1, error) != 0) goto fail;
            name = malloc((size_t)nameSize + 1);
            if (!name) {
                ccFail(error, ccAllocationFailed);
                goto fail;
            }
            if (ccReadExact(handle->file, name, (size_t)nameSize, error) != 0) {
                free(name);
                goto fail;
            }
            name[nameSize] = '\0';
            handle->entries[i].name = name;

            if (version == 0) {
                uint32_t offset32 = 0;
                if (ccReadU32(handle->file, handle->swapped, &offset32, error) != 0) goto fail;
                offset = (uint64_t)offset32;
            } else {
                if (ccReadU64(handle->file, handle->swapped, &offset, error) != 0) goto fail;
            }
            handle->entries[i].offset = offset;
            handle->sorted[i] = &handle->entries[i];
        }

        indexEnd = ftello(handle->file);
        if (indexEnd < ccTwoBitHeaderBytes) {
            ccFail(error, ccInputReadFailed);
            goto fail;
        }

        for (size_t i = 0; i < handle->seqCount; ++i) {
            uint64_t offset = handle->entries[i].offset;
            uint32_t dnaSize = 0;

            if (offset < (uint64_t)indexEnd || offset > handle->fileSize ||
                handle->fileSize - offset < ccTwoBitMinRecordBytes) {
                ccFail(error, ccInvalidTwoBit);
                goto fail;
            }
            if (fseeko(handle->file, (off_t)offset, SEEK_SET) != 0) {
                ccFail(error, ccInputReadFailed);
                goto fail;
            }
            if (ccReadU32(handle->file, handle->swapped, &dnaSize, error) != 0) goto fail;
            if (handle->fileSize - offset - ccTwoBitMinRecordBytes <
                ((uint64_t)dnaSize + 3ULL) / 4ULL) {
                ccFail(error, ccInvalidTwoBit);
                goto fail;
            }
            handle->entries[i].length = (int64_t)dnaSize;
        }

        // sort name index for O(log N) binary search
        if (handle->seqCount > 1) {
            qsort(handle->sorted, handle->seqCount, sizeof(*handle->sorted), ccCompareEntryPtr);
        }
    }

    *out = handle;
    return 0;

fail:
    ccTwoBitClose(handle);
    return -1;
}

void ccTwoBitClose(ccTwoBit *handle) {
    if (!handle) return;
    if (handle->file) fclose(handle->file);
    if (handle->entries) {
        for (size_t i = 0; i < handle->seqCount; ++i) free(handle->entries[i].name);
        free(handle->entries);
    }
    free(handle->sorted);
    free(handle);
}

size_t ccTwoBitSeqCount(const ccTwoBit *handle) {
    return handle ? handle->seqCount : 0;
}

const char *ccTwoBitSeqName(const ccTwoBit *handle, size_t index) {
    if (!handle || index >= handle->seqCount) return NULL;
    return handle->entries[index].name;
}

int64_t ccTwoBitSeqLength(const ccTwoBit *handle, size_t index) {
    if (!handle || index >= handle->seqCount) return -1;
    return handle->entries[index].length;
}

int ccTwoBitLoadIndex(ccTwoBit *handle, const char *chromosome,
                      ccSequenceIndex *out, const char **error) {
    const ccTwoBitEntry *entry;
    uint32_t dnaSize = 0, nBlockCount = 0, maskBlockCount = 0;
    uint32_t *nStarts = NULL, *nSizes = NULL;
    uint8_t *packedDna = NULL;
    uint64_t pos, nBlockBytes, skipBytes, packedBytes;
    int status = -1;

    memset(out, 0, sizeof(*out));
    if (!handle || !handle->file) return ccFail(error, ccClosedSource);
    if (!chromosome) return ccFail(error, ccMissingSource);

    entry = ccFindEntry(handle, chromosome);
    if (!entry) return ccFail(error, ccMissingSource);

    if (fseeko(handle->file, (off_t)entry->offset, SEEK_SET) != 0) {
        return ccFail(error, ccInputReadFailed);
    }
    if (ccReadU32(handle->file, handle->swapped, &dnaSize, error) != 0 ||
        ccReadU32(handle->file, handle->swapped, &nBlockCount, error) != 0) {
        return -1;
    }
    if ((int64_t)dnaSize != entry->length) return ccFail(error, ccInvalidTwoBit);

    pos = entry->offset + 8ULL;
    nBlockBytes = (uint64_t)nBlockCount * 8ULL;
    if (pos > handle->fileSize || handle->fileSize - pos < nBlockBytes + 8ULL) {
        return ccFail(error, ccInvalidTwoBit);
    }

    if (nBlockCount > 0) {
        size_t arrayBytes;
        if ((uint64_t)nBlockCount > SIZE_MAX / sizeof(uint32_t)) {
            return ccFail(error, ccAllocationFailed);
        }
        arrayBytes = (size_t)nBlockCount * sizeof(uint32_t);
        nStarts = malloc(arrayBytes);
        nSizes = malloc(arrayBytes);
        if (!nStarts || !nSizes) {
            ccFail(error, ccAllocationFailed);
            goto cleanup;
        }
        if (ccReadExact(handle->file, nStarts, arrayBytes, error) != 0 ||
            ccReadExact(handle->file, nSizes, arrayBytes, error) != 0) {
            goto cleanup;
        }
        if (handle->swapped) {
            for (uint32_t k = 0; k < nBlockCount; ++k) {
                nStarts[k] = ccSwap32(nStarts[k]);
                nSizes[k] = ccSwap32(nSizes[k]);
            }
        }
        pos += nBlockBytes;
    }

    if (ccReadU32(handle->file, handle->swapped, &maskBlockCount, error) != 0) goto cleanup;
    pos += 4ULL;

    // skip mask blocks and unused field before DNA bytes
    skipBytes = (uint64_t)maskBlockCount * 8ULL + 4ULL;
    packedBytes = ((uint64_t)dnaSize + 3ULL) / 4ULL;

    // check file bounds before reading packed DNA
    if (pos > handle->fileSize || handle->fileSize - pos < skipBytes ||
        handle->fileSize - pos - skipBytes < packedBytes) {
        ccFail(error, ccInvalidTwoBit);
        goto cleanup;
    }
    pos += skipBytes;

    if (fseeko(handle->file, (off_t)pos, SEEK_SET) != 0) {
        ccFail(error, ccInputReadFailed);
        goto cleanup;
    }
    if (packedBytes > 0) {
        packedDna = malloc((size_t)packedBytes);
        if (!packedDna) {
            ccFail(error, ccAllocationFailed);
            goto cleanup;
        }
        if (ccReadExact(handle->file, packedDna, (size_t)packedBytes, error) != 0) goto cleanup;
    }

    // decode DNA bytes directly into sequence bitplanes
    if (ccSequenceIndexFromPacked2Bit(packedDna, (int64_t)dnaSize,
                                      nStarts, nSizes, nBlockCount, out) != 0) {
        ccFail(error, ccAllocationFailed);
        goto cleanup;
    }
    status = 0;

cleanup:
    free(packedDna);
    free(nStarts);
    free(nSizes);
    return status;
}
