#ifndef CCOUNTS_SEQUENCE_INDEX_H
#define CCOUNTS_SEQUENCE_INDEX_H

#include <stddef.h>
#include <stdint.h>

enum { ccSeqBlockBases = 256, ccSeqBlockWords = 4 };
enum { ccSeqDenomValid = 0, ccSeqDenomTotal = 1 };

typedef struct {
    int64_t length;
    size_t wordCount;       // (length + 63) / 64
    size_t blockCount;      // length / 256 + 1
    uint64_t *validWords;   // 1 when base is A, C, G, or T
    uint64_t *highWords;    // 1 when base is A or G
    uint64_t *lowWords;     // 1 when base is C or G
    uint32_t *blockCounts;  // cumulative [block * 4 + code] counts before block
} ccSequenceIndex;

void ccSequenceIndexInitView(ccSequenceIndex *index, int64_t length,
                             uint64_t *validWords, uint64_t *highWords,
                             uint64_t *lowWords, uint32_t *blockCounts);
int ccSequenceIndexAlloc(ccSequenceIndex *index, int64_t length);
void ccSequenceIndexDestroy(ccSequenceIndex *index);
void ccSequenceIndexEncodeAsciiChunk(ccSequenceIndex *index, int64_t offset,
                                     const char *seq, int64_t chunkLength);
int ccSequenceIndexFromPacked2Bit(const uint8_t *packedDna, int64_t length,
                                  const uint32_t *nStarts, const uint32_t *nSizes,
                                  uint32_t nBlockCount, ccSequenceIndex *out);
void ccSequenceIndexFinalize(ccSequenceIndex *index);
void ccSequencePrefix(const ccSequenceIndex *index, int64_t position,
                      uint8_t baseMask, int64_t *matchOut, int64_t *validOut);

#endif
