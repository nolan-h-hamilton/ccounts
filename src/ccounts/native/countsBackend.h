#ifndef CONSENRICH_COUNTS_BACKEND_H
#define CONSENRICH_COUNTS_BACKEND_H
#include <stdint.h>
#include <stddef.h>

typedef struct ccSource ccSource;
typedef struct {
    int countMode;
    int bamInputMode;
    uint16_t flagExclude;
    int minMappingQuality;
    int64_t minTemplateLengthBP;
    int64_t maxTemplateLengthBP;
    int64_t shiftForward5p;
    int64_t shiftReverse5p;
    int64_t extendFrom5pBP;
    int fragmentsUseReadSupport;
} ccOptions;
typedef struct {
    uint64_t scannedRecords;
    double eventMass;
    double spanBP;
    int64_t rangeStart;
    int64_t rangeEnd;
} ccTotals;
typedef struct {
    ccSource *source;
    ccOptions options;
    const char *error;
} ccFragmentTarget;
typedef struct {
    const char *chromosome;
    int64_t length;
    int64_t lastEnd;
    double *weightedSum;
    double *weightedSumSquares;
    int64_t *coveredBP;
    uint8_t *invalidMask;
} ccBedGraphTarget;

int ccReadBedGraphMoments(const char *path, const char *indexPath,
                          ccBedGraphTarget *targets, size_t targetCount,
                          int64_t binSize, int requireNonnegative, int strict, int threads,
                          size_t *negativeTarget, int64_t *row, double *negativeValue,
                          const char **error);

int ccOpen(const char *path, int kind, const char *allowPath, const char *tag,
           int threads, ccSource **out, const char **error);
void ccClose(ccSource *source);
int ccChromosomeCount(ccSource *source);
const char *ccChromosomeName(ccSource *source, int index);
int64_t ccChromosomeLength(ccSource *source, int index);
int ccCount(ccSource *source, const char *chromosome, int64_t chromosomeLength,
            int64_t start, int64_t end, int64_t binSize, const ccOptions *options,
            double *values, double *mass, size_t count,
            int64_t *rangeStart, int64_t *rangeEnd, const char **error);
int ccRegionTotals(ccSource *source, const char *chromosome, int64_t chromosomeLength,
                   int64_t start, int64_t end, const ccOptions *options,
                   ccTotals *totals, const char **error);
int ccFragmentsBatch(ccFragmentTarget *targets, size_t targetCount,
                     const char *chromosome, int64_t chromosomeLength,
                     int64_t start, int64_t end, int64_t binSize, size_t count,
                     double *values, double *mass, ccTotals *totals,
                     int64_t *rangeStarts, int64_t *rangeEnds, const char **error);
int ccRegionEndpointTotal(ccSource *source, const char *chromosome,
                          int64_t chromosomeLength, const int64_t *regions,
                          size_t regionCount, const ccOptions *options,
                          double *total, const char **error);
int ccInspect(ccSource *source, const ccOptions *options, int maxRecords,
              int *paired, const char **error);
int ccReadLength(ccSource *source, const ccOptions *options, uint32_t *readLength,
                 const char **error);
int ccSourceRange(ccSource *source, const char *chromosome, uint64_t chromLength,
                  uint16_t flagExclude, uint64_t *start, uint64_t *end,
                  const char **error);
int ccChromRange(ccSource *source, const char *chromosome, int64_t chromosomeLength,
                 const ccOptions *options, int64_t *start, int64_t *end,
                 const char **error);
int ccChromosomeCorrelations(ccSource *source, const char *chromosome,
                             const ccOptions *options, size_t maxLag,
                             double *curve, uint64_t *readCounts, const char **error);
int ccBuildIndex(const char *path, int kind, const char *targetPath,
                 int threads, const char **error);
#endif
