#ifndef CCOUNTS_TWOBIT_H
#define CCOUNTS_TWOBIT_H

#include "sequenceIndex.h"
#include <stddef.h>
#include <stdint.h>

typedef struct ccTwoBit ccTwoBit;

int ccTwoBitOpen(const char *path, ccTwoBit **out, const char **error);
void ccTwoBitClose(ccTwoBit *handle);
size_t ccTwoBitSeqCount(const ccTwoBit *handle);
const char *ccTwoBitSeqName(const ccTwoBit *handle, size_t index);
int64_t ccTwoBitSeqLength(const ccTwoBit *handle, size_t index);
int ccTwoBitLoadIndex(ccTwoBit *handle, const char *chromosome,
                      ccSequenceIndex *out, const char **error);

#endif
