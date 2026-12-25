#include "fastaIndex.h"
#include "messages.h"
#include "sequenceIndex.h"

#include <htslib/faidx.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct ccFasta {
    faidx_t *fai;
};

static int ccFail(const char **error, const char *message) {
    if (error) *error = message;
    return -1;
}

int ccFastaOpen(const char *path, ccFasta **out, const char **error) {
    faidx_t *fai;
    ccFasta *handle;

    *out = NULL;
    if (!path) return ccFail(error, ccInputOpenFailed);

    // open existing index without writing to reference directory
    fai = fai_load3_format(path, NULL, NULL, 0, FAI_FASTA);
    if (!fai) {
        FILE *probe = fopen(path, "rb");
        if (probe) {
            fclose(probe);
            return ccFail(error, ccMissingIndex);
        }
        return ccFail(error, ccInputOpenFailed);
    }

    handle = (ccFasta *)malloc(sizeof(*handle));
    if (!handle) {
        fai_destroy(fai);
        return ccFail(error, ccAllocationFailed);
    }

    handle->fai = fai;
    *out = handle;
    return 0;
}

void ccFastaClose(ccFasta *handle) {
    if (!handle) return;
    fai_destroy(handle->fai);
    free(handle);
}

int ccFastaSeqCount(const ccFasta *handle) {
    if (!handle || !handle->fai) return 0;
    return faidx_nseq(handle->fai);
}

const char *ccFastaSeqName(const ccFasta *handle, int index) {
    if (!handle || !handle->fai) return NULL;
    if (index < 0 || index >= faidx_nseq(handle->fai)) return NULL;
    return faidx_iseq(handle->fai, index);
}

int64_t ccFastaSeqLength(const ccFasta *handle, int index) {
    const char *name = ccFastaSeqName(handle, index);
    if (!name) return -1;
    return (int64_t)faidx_seq_len64(handle->fai, name);
}

int ccFastaLoadBitplanes(ccFasta *handle, const char *chromosome,
                         int64_t expectedLength, uint64_t *validWords,
                         uint64_t *highWords, uint64_t *lowWords,
                         uint32_t *blockCounts, const char **error) {
    const int64_t chunkSize = (int64_t)4 * 1024 * 1024;
    hts_pos_t seqLength;
    size_t wordCount;
    size_t blockCount;
    ccSequenceIndex view;

    if (!handle || !handle->fai) return ccFail(error, ccClosedSource);
    if (!chromosome || !faidx_has_seq(handle->fai, chromosome)) {
        return ccFail(error, ccMissingSource);
    }

    seqLength = faidx_seq_len64(handle->fai, chromosome);
    if (expectedLength < 0 || seqLength != (hts_pos_t)expectedLength) {
        return ccFail(error, ccInvalidFasta);
    }

    wordCount = (size_t)(((uint64_t)expectedLength + 63ULL) / 64ULL);
    blockCount = (size_t)(expectedLength / ccSeqBlockBases + 1);
    if (wordCount > 0) {
        memset(validWords, 0, wordCount * sizeof(uint64_t));
        memset(highWords, 0, wordCount * sizeof(uint64_t));
        memset(lowWords, 0, wordCount * sizeof(uint64_t));
    }
    memset(blockCounts, 0, blockCount * 4 * sizeof(uint32_t));

    ccSequenceIndexInitView(&view, expectedLength, validWords,
                            highWords, lowWords, blockCounts);

    // read chromosome in 4 MiB blocks to bound peak memory
    for (int64_t chunkStart = 0; chunkStart < expectedLength; chunkStart += chunkSize) {
        int64_t chunkEnd = chunkStart + chunkSize;
        hts_pos_t fetched = 0;
        char *seq;

        if (chunkEnd > expectedLength) chunkEnd = expectedLength;
        seq = faidx_fetch_seq64(handle->fai, chromosome,
                                (hts_pos_t)chunkStart,
                                (hts_pos_t)(chunkEnd - 1),
                                &fetched);
        if (!seq || fetched != (hts_pos_t)(chunkEnd - chunkStart)) {
            free(seq);
            return ccFail(error, ccInputReadFailed);
        }

        // encode ASCII block directly into caller bitplane arrays
        ccSequenceIndexEncodeAsciiChunk(&view, chunkStart, seq, (int64_t)fetched);
        free(seq);
    }

    // build 256-bp block prefix table after final block
    ccSequenceIndexFinalize(&view);
    return 0;
}
