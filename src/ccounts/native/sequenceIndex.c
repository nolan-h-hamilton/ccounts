#include "sequenceIndex.h"

#include <stdlib.h>
#include <string.h>

#define ccPopMask1    0x5555555555555555ULL  // alternating 1-bit mask 0101
#define ccPopMask2    0x3333333333333333ULL  // alternating 2-bit mask 0011
#define ccPopMask4    0x0F0F0F0F0F0F0F0FULL  // alternating 4-bit mask 00001111
#define ccPopSumMul   0x0101010101010101ULL  // horizontal byte-sum multiplier
#define ccBaseMaskAll 0x0FU                  // 4-bit mask for T, C, A, G

static inline uint64_t ccPopcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint64_t)__builtin_popcountll(x);
#else
    x -= (x >> 1) & ccPopMask1;
    x = (x & ccPopMask2) + ((x >> 2) & ccPopMask2);
    x = (x + (x >> 4)) & ccPopMask4;
    return (x * ccPopSumMul) >> 56;
#endif
}

/**
 * @brief Compute a 64-base match bitmask from three 1-bit sequence planes.
 *
 * Each bit position i in [0, 63] encodes one genomic base across three
 * parallel 64-bit planes (v, high, low), while baseMask selects any subset
 * of {T, C, A, G} using UCSC 2-bit codes:
 *
 *   base | v high low | baseMask bit
 *   -----+------------+-------------
 *    T   | 1  0    0  | 0x01 (bit 0)
 *    C   | 1  0    1  | 0x02 (bit 1)
 *    A   | 1  1    0  | 0x04 (bit 2)
 *    G   | 1  1    1  | 0x08 (bit 3)
 *    N   | 0  0    0  | none
 *
 * Three 1-bit planes (v, high, low) give the minimum 3 bits/base for 5 states
 * {A, C, G, T, N}: parallel planes test 64 bases in 1-2 bitwise operations
 * plus one popcount without decoding 2-bit words, save 25% memory over 4
 * indicator planes, and count valid bases via popcount(v).
 *
 * Example for 6 bases [T, C, A, G, N, G] with baseMask = 0x0A (C | G):
 *
 *   pos  :  0  1  2  3  4  5
 *   base :  T  C  A  G  N  G
 *   v    :  1  1  1  1  0  1
 *   high :  0  0  1  1  0  1
 *   low  :  0  1  0  1  0  1
 *           ----------------
 *   v&low:  0  1  0  1  0  1  -> popcount = 3 matching bases
 *
 * @param v        Validity plane (1 for A, C, G, T and 0 for N or padding).
 * @param high     High bit plane (1 for A or G).
 * @param low      Low bit plane (1 for C or G).
 * @param baseMask 4-bit subset selector (bit 0=T, bit 1=C, bit 2=A, bit 3=G).
 * @return 64-bit word with bit i set when base i is valid and in baseMask.
 */
static inline uint64_t ccMatchWord(uint64_t v, uint64_t high, uint64_t low,
                                   uint8_t baseMask) {
    switch (baseMask & ccBaseMaskAll) {
        case 0x01: return v & ~(high | low);
        case 0x02: return v & ~high & low;
        case 0x03: return v & ~high;
        case 0x04: return v & high & ~low;
        case 0x05: return v & ~low;
        case 0x06: return v & (high ^ low);
        case 0x07: return v & ~(high & low);
        case 0x08: return v & high & low;
        case 0x09: return v & ~(high ^ low);
        case 0x0A: return v & low;
        case 0x0B: return v & (~high | low);
        case 0x0C: return v & high;
        case 0x0D: return v & (high | ~low);
        case 0x0E: return v & (high | low);
        case 0x0F: return v;
        default: return 0;
    }
}

/**
 * @brief Clear all three bitplanes over the interval [start, end).
 *
 * Used to mark N blocks as missing after decoding 2-bit DNA. Clears masked
 * edge bits in the first and last 64-bit words and zeros full words between
 * them.
 *
 * @param index Sequence index with allocated bitplanes.
 * @param start Inclusive 0-based start coordinate (start < end <= length).
 * @param end   Exclusive 0-based end coordinate.
 */
static void ccClearBitRange(ccSequenceIndex *index, uint64_t start, uint64_t end) {
    size_t firstWord = (size_t)(start >> 6);
    size_t lastWord = (size_t)((end - 1ULL) >> 6);
    uint64_t headMask = ~0ULL << (unsigned)(start & 63ULL);
    uint64_t tailMask = ~0ULL >> (63U - (unsigned)((end - 1ULL) & 63ULL));

    if (firstWord == lastWord) {
        uint64_t keepMask = ~(headMask & tailMask);
        index->validWords[firstWord] &= keepMask;
        index->highWords[firstWord] &= keepMask;
        index->lowWords[firstWord] &= keepMask;
        return;
    }
    index->validWords[firstWord] &= ~headMask;
    index->highWords[firstWord] &= ~headMask;
    index->lowWords[firstWord] &= ~headMask;
    for (size_t w = firstWord + 1; w < lastWord; ++w) {
        index->validWords[w] = 0;
        index->highWords[w] = 0;
        index->lowWords[w] = 0;
    }
    index->validWords[lastWord] &= ~tailMask;
    index->highWords[lastWord] &= ~tailMask;
    index->lowWords[lastWord] &= ~tailMask;
}

void ccSequenceIndexInitView(ccSequenceIndex *index, int64_t length,
                             uint64_t *validWords, uint64_t *highWords,
                             uint64_t *lowWords, uint32_t *blockCounts) {
    if (length < 0) length = 0;
    index->length = length;
    index->wordCount = (size_t)(((uint64_t)length + 63ULL) / 64ULL);
    index->blockCount = (size_t)((uint64_t)length / ccSeqBlockBases) + 1;
    index->validWords = validWords;
    index->highWords = highWords;
    index->lowWords = lowWords;
    index->blockCounts = blockCounts;
}

int ccSequenceIndexAlloc(ccSequenceIndex *index, int64_t length) {
    size_t wordCount, blockCount;

    memset(index, 0, sizeof(*index));
    if (length < 0) return -1;

    wordCount = (size_t)(((uint64_t)length + 63ULL) / 64ULL);
    blockCount = (size_t)((uint64_t)length / ccSeqBlockBases) + 1;
    if (blockCount > SIZE_MAX / (4 * sizeof(uint32_t))) return -1;

    if (wordCount > 0) {
        index->validWords = calloc(wordCount, sizeof(uint64_t));
        index->highWords = calloc(wordCount, sizeof(uint64_t));
        index->lowWords = calloc(wordCount, sizeof(uint64_t));
        if (!index->validWords || !index->highWords || !index->lowWords) {
            ccSequenceIndexDestroy(index);
            return -1;
        }
    }
    index->blockCounts = calloc(blockCount * 4, sizeof(uint32_t));
    if (!index->blockCounts) {
        ccSequenceIndexDestroy(index);
        return -1;
    }

    index->length = length;
    index->wordCount = wordCount;
    index->blockCount = blockCount;
    return 0;
}

void ccSequenceIndexDestroy(ccSequenceIndex *index) {
    if (!index) return;
    free(index->validWords);
    free(index->highWords);
    free(index->lowWords);
    free(index->blockCounts);
    memset(index, 0, sizeof(*index));
}

void ccSequenceIndexEncodeAsciiChunk(ccSequenceIndex *index, int64_t offset,
                                     const char *seq, int64_t chunkLength) {
    int64_t pos, end;

    if (chunkLength <= 0 || offset >= index->length) return;
    if (offset < 0) {
        seq -= offset;
        chunkLength += offset;
        offset = 0;
        if (chunkLength <= 0) return;
    }
    end = offset + chunkLength;
    if (end > index->length) end = index->length;

    for (pos = offset; pos < end;) {
        size_t wordIndex = (size_t)((uint64_t)pos >> 6);
        unsigned bitStart = (unsigned)((uint64_t)pos & 63ULL);
        int64_t wordLimit = (int64_t)((uint64_t)(wordIndex + 1) << 6);
        int64_t stop = end < wordLimit ? end : wordLimit;
        unsigned count = (unsigned)(stop - pos);
        uint64_t validWord = 0, highWord = 0, lowWord = 0;

        for (unsigned b = 0; b < count; ++b) {
            unsigned char u = (unsigned char)seq[pos - offset + (int64_t)b] | 32U;
            uint64_t isT = (uint64_t)(u == 't'), isC = (uint64_t)(u == 'c');
            uint64_t isA = (uint64_t)(u == 'a'), isG = (uint64_t)(u == 'g');
            unsigned shift = bitStart + b;
            validWord |= (isT | isC | isA | isG) << shift;
            highWord |= (isA | isG) << shift;
            lowWord |= (isC | isG) << shift;
        }
        if (count == 64) {
            index->validWords[wordIndex] = validWord;
            index->highWords[wordIndex] = highWord;
            index->lowWords[wordIndex] = lowWord;
        } else {
            uint64_t mask = ((1ULL << count) - 1ULL) << bitStart;
            index->validWords[wordIndex] = (index->validWords[wordIndex] & ~mask) | validWord;
            index->highWords[wordIndex] = (index->highWords[wordIndex] & ~mask) | highWord;
            index->lowWords[wordIndex] = (index->lowWords[wordIndex] & ~mask) | lowWord;
        }
        pos = stop;
    }
}

int ccSequenceIndexFromPacked2Bit(const uint8_t *packedDna, int64_t length,
                                  const uint32_t *nStarts, const uint32_t *nSizes,
                                  uint32_t nBlockCount, ccSequenceIndex *out) {
    size_t packedBytes;

    if (ccSequenceIndexAlloc(out, length) != 0) return -1;

    packedBytes = (size_t)(((uint64_t)length + 3ULL) / 4ULL);
    for (size_t w = 0; w < out->wordCount; ++w) {
        size_t byteStart = w * 16;
        size_t byteStop = byteStart + 16 < packedBytes ? byteStart + 16 : packedBytes;
        uint64_t highWord = 0, lowWord = 0;

        // decode 4 bases per byte from high bits
        for (size_t i = byteStart; i < byteStop; ++i) {
            uint64_t byteVal = packedDna[i];
            unsigned shift = (unsigned)((i - byteStart) * 4);
            uint64_t high4 = ((byteVal >> 7) & 1ULL) | (((byteVal >> 5) & 1ULL) << 1) |
                             (((byteVal >> 3) & 1ULL) << 2) | (((byteVal >> 1) & 1ULL) << 3);
            uint64_t low4 = ((byteVal >> 6) & 1ULL) | (((byteVal >> 4) & 1ULL) << 1) |
                            (((byteVal >> 2) & 1ULL) << 2) | ((byteVal & 1ULL) << 3);
            highWord |= high4 << shift;
            lowWord |= low4 << shift;
        }
        out->validWords[w] = ~0ULL;
        out->highWords[w] = highWord;
        out->lowWords[w] = lowWord;
    }

    // clear valid bits across each N block
    for (uint32_t k = 0; k < nBlockCount; ++k) {
        uint64_t start = nStarts[k], size = nSizes[k], end;
        if (size == 0 || start >= (uint64_t)length) continue;
        end = start + size;
        if (end > (uint64_t)length) end = (uint64_t)length;
        ccClearBitRange(out, start, end);
    }

    ccSequenceIndexFinalize(out);
    return 0;
}

void ccSequenceIndexFinalize(ccSequenceIndex *index) {
    uint32_t totals[4] = {0, 0, 0, 0};
    unsigned tailBits;

    if (index->blockCounts) memset(index->blockCounts, 0, 4 * sizeof(uint32_t));
    if (index->length <= 0) return;

    tailBits = (unsigned)((uint64_t)index->length & 63ULL);
    if (tailBits != 0) {
        // clear extra bits past chromosome length in final word
        uint64_t tailMask = (1ULL << tailBits) - 1ULL;
        size_t last = index->wordCount - 1;
        index->validWords[last] &= tailMask;
        index->highWords[last] &= tailMask;
        index->lowWords[last] &= tailMask;
    }

    // sum 4 base counts per 256-bp block
    for (size_t b = 0; b + 1 < index->blockCount; ++b) {
        size_t baseWord = b * ccSeqBlockWords;
        for (size_t j = 0; j < ccSeqBlockWords; ++j) {
            uint64_t v = index->validWords[baseWord + j];
            uint64_t high = index->highWords[baseWord + j];
            uint64_t low = index->lowWords[baseWord + j];
            totals[0] += (uint32_t)ccPopcount64(v & ~(high | low));
            totals[1] += (uint32_t)ccPopcount64(v & ~high & low);
            totals[2] += (uint32_t)ccPopcount64(v & high & ~low);
            totals[3] += (uint32_t)ccPopcount64(v & high & low);
        }
        memcpy(index->blockCounts + (b + 1) * 4, totals, sizeof(totals));
    }
}

/**
 * @brief Count matching and valid bases in the prefix [0, position) in O(1) time.
 *
 * Reads cumulative 256-bp block totals before position, then adds popcounts
 * over at most three full 64-bit words and one masked partial word. Positions
 * outside [0, index->length] are bounded to [0, index->length].
 *
 * @param index    Sequence index prepared by ccSequenceIndexFinalize.
 * @param position Exclusive 0-based end coordinate of the prefix.
 * @param baseMask 4-bit subset mask (bit 0=T, bit 1=C, bit 2=A, bit 3=G).
 * @param matchOut Optional output for matching base count (may be NULL).
 * @param validOut Optional output for valid A/C/G/T base count (may be NULL).
 */
void ccSequencePrefix(const ccSequenceIndex *index, int64_t position,
                      uint8_t baseMask, int64_t *matchOut, int64_t *validOut) {
    size_t block, wordBase;
    unsigned remBases, fullWords, remBits;
    const uint32_t *counts;
    int64_t matchCount = 0, validCount;

    if (position <= 0 || index->length <= 0) {
        if (matchOut) *matchOut = 0;
        if (validOut) *validOut = 0;
        return;
    }
    if (position > index->length) position = index->length;

    // sum full block prefix then remaining words in [0, 3]
    block = (size_t)((uint64_t)position / ccSeqBlockBases);
    remBases = (unsigned)((uint64_t)position % ccSeqBlockBases);
    counts = index->blockCounts + block * 4;
    validCount = (int64_t)counts[0] + (int64_t)counts[1] +
                 (int64_t)counts[2] + (int64_t)counts[3];
    for (unsigned c = 0; c < 4; ++c) {
        if (baseMask & (1U << c)) matchCount += (int64_t)counts[c];
    }

    wordBase = block * ccSeqBlockWords;
    fullWords = remBases >> 6;
    remBits = remBases & 63U;

    for (unsigned w = 0; w < fullWords; ++w) {
        uint64_t v = index->validWords[wordBase + w];
        validCount += (int64_t)ccPopcount64(v);
        matchCount += (int64_t)ccPopcount64(
            ccMatchWord(v, index->highWords[wordBase + w],
                        index->lowWords[wordBase + w], baseMask));
    }
    if (remBits != 0) {
        uint64_t v = index->validWords[wordBase + fullWords] & ((1ULL << remBits) - 1ULL);
        validCount += (int64_t)ccPopcount64(v);
        matchCount += (int64_t)ccPopcount64(
            ccMatchWord(v, index->highWords[wordBase + fullWords],
                        index->lowWords[wordBase + fullWords], baseMask));
    }

    if (matchOut) *matchOut = matchCount;
    if (validOut) *validOut = validCount;
}
