#ifndef CCOUNTS_FASTA_INDEX_H
#define CCOUNTS_FASTA_INDEX_H

#include <stdint.h>

typedef struct ccFasta ccFasta;

int ccFastaOpen(const char *path, ccFasta **out, const char **error);
void ccFastaClose(ccFasta *handle);
int ccFastaSeqCount(const ccFasta *handle);
const char *ccFastaSeqName(const ccFasta *handle, int index);
int64_t ccFastaSeqLength(const ccFasta *handle, int index);
int ccFastaLoadBitplanes(ccFasta *handle, const char *chromosome,
                         int64_t expectedLength, uint64_t *validWords,
                         uint64_t *highWords, uint64_t *lowWords,
                         uint32_t *blockCounts, const char **error);

#endif
