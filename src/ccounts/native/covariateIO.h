#ifndef CCOUNTS_COVARIATE_IO_H
#define CCOUNTS_COVARIATE_IO_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int64_t *starts;
    int64_t *ends;
    double *values;         // unused for mask loads
    size_t count;
    int64_t *invalidStarts;
    int64_t *invalidEnds;
    size_t invalidCount;
} ccIntervalData;

typedef struct {
    int chromCol;           // 0-based column index
    int startCol;
    int endCol;
    int valueCol;           // -1 for mask loads
    char delimiter;         // 0 for ASCII whitespace, else exact separator
    char commentChar;       // leading comment character
    int skipLines;          // header rows skipped on unindexed reads
    int oneBased;           // 1 for closed [start-1, end), 0 for half-open [start, end)
    int strict;             // 1 rejects overlapping or out-of-bounds intervals
    int isMask;             // 1 merges overlapping intervals into disjoint runs
} ccParseSpec;

int ccReadIntervalsForChrom(const char *path, const char *indexPath,
                            const char *chromosome, int64_t chromLength,
                            const ccParseSpec *spec, ccIntervalData *out,
                            const char **error);
int ccReadAllIntervals(const char *path, const char *const *chromNames,
                       const int64_t *chromLengths, size_t chromCount,
                       const ccParseSpec *spec, ccIntervalData *outs,
                       const char **error);
void ccIntervalDataDestroy(ccIntervalData *data);

#endif
