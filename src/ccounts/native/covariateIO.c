#include "covariateIO.h"
#include "messages.h"

#include <htslib/hts.h>
#include <htslib/kstring.h>
#include <htslib/tbx.h>

#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    int64_t start;
    int64_t end;
    double value;
} ccTrackRow;

typedef struct {
    int64_t start;
    int64_t end;
} ccSpanRow;

typedef struct {
    ccSpanRow *items;
    size_t count;
    size_t capacity;
} ccSpanVec;

typedef struct {
    ccTrackRow *rows;
    size_t count;
    size_t capacity;
    ccSpanVec spans;
    ccSpanVec invalid;
} ccIntervalBuilder;

typedef struct {
    const char *name;
    size_t index;
} ccChromEntry;

static int ccFail(const char **error, const char *message) {
    if (error) *error = message;
    return -1;
}

static void ccBuilderDestroy(ccIntervalBuilder *builder) {
    free(builder->rows);
    free(builder->spans.items);
    free(builder->invalid.items);
    memset(builder, 0, sizeof(*builder));
}

static int ccGrowArray(void **data, size_t *capacity, size_t elemSize,
                       const char **error) {
    size_t nextCap = *capacity ? *capacity * 2 : 64;
    void *grown;
    if (nextCap < *capacity || nextCap > SIZE_MAX / elemSize) {
        return ccFail(error, ccAllocationFailed);
    }
    grown = realloc(*data, nextCap * elemSize);
    if (!grown) return ccFail(error, ccAllocationFailed);
    *data = grown;
    *capacity = nextCap;
    return 0;
}

static int ccSpanVecPush(ccSpanVec *vec, int64_t start, int64_t end,
                         const char **error) {
    if (vec->count == vec->capacity &&
        ccGrowArray((void **)&vec->items, &vec->capacity, sizeof(*vec->items), error) != 0) {
        return -1;
    }
    vec->items[vec->count].start = start;
    vec->items[vec->count].end = end;
    ++vec->count;
    return 0;
}

static int ccBuilderPushTrack(ccIntervalBuilder *builder, int64_t start,
                              int64_t end, double value, const char **error) {
    if (builder->count == builder->capacity &&
        ccGrowArray((void **)&builder->rows, &builder->capacity, sizeof(*builder->rows), error) != 0) {
        return -1;
    }
    builder->rows[builder->count].start = start;
    builder->rows[builder->count].end = end;
    builder->rows[builder->count].value = value;
    ++builder->count;
    return 0;
}

static int ccCompareTrackRow(const void *a, const void *b) {
    const ccTrackRow *x = (const ccTrackRow *)a;
    const ccTrackRow *y = (const ccTrackRow *)b;
    if (x->start != y->start) return x->start < y->start ? -1 : 1;
    if (x->end != y->end) return x->end < y->end ? -1 : 1;
    return 0;
}

static int ccCompareSpanRow(const void *a, const void *b) {
    const ccSpanRow *x = (const ccSpanRow *)a;
    const ccSpanRow *y = (const ccSpanRow *)b;
    if (x->start != y->start) return x->start < y->start ? -1 : 1;
    if (x->end != y->end) return x->end < y->end ? -1 : 1;
    return 0;
}

static int ccCompareChromEntry(const void *a, const void *b) {
    const ccChromEntry *x = (const ccChromEntry *)a;
    const ccChromEntry *y = (const ccChromEntry *)b;
    return strcmp(x->name, y->name);
}

static ptrdiff_t ccFindChrom(const ccChromEntry *entries, size_t count,
                             const char *name) {
    size_t low = 0;
    size_t high = count;
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        int cmp = strcmp(entries[mid].name, name);
        if (cmp == 0) return (ptrdiff_t)entries[mid].index;
        if (cmp < 0) low = mid + 1;
        else high = mid;
    }
    return -1;
}

static void ccStripLineEnding(kstring_t *line) {
    while (line->l > 0 &&
           (line->s[line->l - 1] == '\r' || line->s[line->l - 1] == '\n')) {
        line->s[--line->l] = '\0';
    }
}

static int ccIsMetaLine(const char *line, char commentChar) {
    while (*line && isspace((unsigned char)*line)) ++line;
    if (!*line) return 1;
    if (commentChar != '\0' && *line == commentChar) return 1;
    return !strncmp(line, "track ", 6) || !strcmp(line, "track") ||
           !strncmp(line, "browser ", 8) || !strcmp(line, "browser");
}

static int ccSplitLine(char *line, char delimiter, char **fields, int limit) {
    int count = 0;
    char *cursor = line;

    if (delimiter == '\0') {
        while (*cursor && count < limit) {
            while (*cursor && isspace((unsigned char)*cursor)) ++cursor;
            if (!*cursor) break;
            fields[count++] = cursor;
            while (*cursor && !isspace((unsigned char)*cursor)) ++cursor;
            if (*cursor) *cursor++ = '\0';
        }
        return count;
    }

    while (count < limit) {
        char *sep = strchr(cursor, delimiter);
        fields[count++] = cursor;
        if (!sep) break;
        *sep = '\0';
        cursor = sep + 1;
    }
    return count;
}

static int ccParseInt64(const char *text, int64_t *out) {
    char *stop = NULL;
    long long parsed;
    if (!text || !*text || isspace((unsigned char)*text)) return -1;
    errno = 0;
    parsed = strtoll(text, &stop, 10);
    if (stop == text || *stop != '\0' || errno == ERANGE) return -1;
    *out = (int64_t)parsed;
    return 0;
}

static int ccParseDouble(const char *text, double *out) {
    char *stop = NULL;
    double parsed;
    if (!text || !*text || isspace((unsigned char)*text)) return -1;
    errno = 0;
    parsed = strtod(text, &stop);
    if (stop == text || *stop != '\0') return -1;
    *out = parsed;
    return 0;
}

static int ccSpecMaxColumn(const ccParseSpec *spec, int *maxColOut,
                           const char **error) {
    int maxCol;
    if (!spec || spec->chromCol < 0 || spec->startCol < 0 || spec->endCol < 0 ||
        (!spec->isMask && spec->valueCol < 0)) {
        return ccFail(error, ccInvalidFile);
    }
    maxCol = spec->chromCol;
    if (spec->startCol > maxCol) maxCol = spec->startCol;
    if (spec->endCol > maxCol) maxCol = spec->endCol;
    if (!spec->isMask && spec->valueCol > maxCol) maxCol = spec->valueCol;
    *maxColOut = maxCol;
    return 0;
}

static int ccAppendParsedRow(char **fields, int fieldCount, int maxCol,
                             int64_t chromLength, const ccParseSpec *spec,
                             ccIntervalBuilder *builder, const char **error) {
    int64_t start, end;
    double value = 0.0;

    if (fieldCount <= maxCol ||
        ccParseInt64(fields[spec->startCol], &start) != 0 ||
        ccParseInt64(fields[spec->endCol], &end) != 0) {
        return ccFail(error, ccInvalidBEDGRAPH);
    }

    // convert 1-based closed coordinates to 0-based half-open
    if (spec->oneBased) {
        if (start == INT64_MIN) return ccFail(error, ccInvalidBEDGRAPH);
        start -= 1;
    }

    if (end <= start) return ccFail(error, ccInvalidBEDGRAPH);
    if (!spec->isMask && ccParseDouble(fields[spec->valueCol], &value) != 0) {
        return ccFail(error, ccInvalidBEDGRAPH);
    }

    // restrict intervals to [0, chromLength)
    if (!spec->isMask && spec->strict) {
        if (start < 0 || end > chromLength) return ccFail(error, ccInvalidBEDGRAPH);
    } else {
        if (start < 0) start = 0;
        if (end > chromLength) end = chromLength;
        if (end <= start) return 0;
    }

    if (spec->isMask) return ccSpanVecPush(&builder->spans, start, end, error);

    // separate NaN and Inf spans from numeric intervals
    if (!isfinite(value)) return ccSpanVecPush(&builder->invalid, start, end, error);
    return ccBuilderPushTrack(builder, start, end, value, error);
}

static size_t ccMergeSpans(ccSpanRow *spans, size_t count) {
    size_t write = 0;
    if (count <= 1) return count;
    qsort(spans, count, sizeof(*spans), ccCompareSpanRow);

    // merge overlapping intervals in place
    for (size_t i = 1; i < count; ++i) {
        if (spans[i].start <= spans[write].end) {
            if (spans[i].end > spans[write].end) spans[write].end = spans[i].end;
        } else {
            spans[++write] = spans[i];
        }
    }
    return write + 1;
}

static int ccCopySpans(const ccSpanRow *spans, size_t count,
                       int64_t **startsOut, int64_t **endsOut,
                       const char **error) {
    int64_t *starts = (int64_t *)malloc(count * sizeof(int64_t));
    int64_t *ends = (int64_t *)malloc(count * sizeof(int64_t));
    if (!starts || !ends) {
        free(starts);
        free(ends);
        return ccFail(error, ccAllocationFailed);
    }
    for (size_t i = 0; i < count; ++i) {
        starts[i] = spans[i].start;
        ends[i] = spans[i].end;
    }
    *startsOut = starts;
    *endsOut = ends;
    return 0;
}

static int ccFinalizeBuilder(ccIntervalBuilder *builder, const ccParseSpec *spec,
                             ccIntervalData *out, const char **error) {
    memset(out, 0, sizeof(*out));

    if (spec->isMask) {
        size_t merged = ccMergeSpans(builder->spans.items, builder->spans.count);
        if (merged == 0) return 0;
        if (ccCopySpans(builder->spans.items, merged,
                        &out->starts, &out->ends, error) != 0) {
            return -1;
        }
        out->count = merged;
        return 0;
    }

    // sort intervals by start then end
    if (builder->count > 1) {
        qsort(builder->rows, builder->count, sizeof(*builder->rows), ccCompareTrackRow);
    }

    // reject overlapping intervals so prefix integrals stay disjoint
    for (size_t i = 1; i < builder->count; ++i) {
        if (builder->rows[i].start < builder->rows[i - 1].end) {
            return ccFail(error, ccInvalidIntervalOverlap);
        }
    }

    size_t mergedInvalid = 0;
    if (builder->invalid.count > 0) {
        if (spec->strict && builder->invalid.count > 1) {
            qsort(builder->invalid.items, builder->invalid.count,
                  sizeof(*builder->invalid.items), ccCompareSpanRow);
            for (size_t i = 1; i < builder->invalid.count; ++i) {
                if (builder->invalid.items[i].start < builder->invalid.items[i - 1].end) {
                    return ccFail(error, ccInvalidIntervalOverlap);
                }
            }
        }
        mergedInvalid = ccMergeSpans(builder->invalid.items, builder->invalid.count);
        if (spec->strict && builder->count > 0) {
            size_t rowIdx = 0;
            size_t invIdx = 0;
            while (rowIdx < builder->count && invIdx < mergedInvalid) {
                int64_t rStart = builder->rows[rowIdx].start;
                int64_t rEnd = builder->rows[rowIdx].end;
                int64_t iStart = builder->invalid.items[invIdx].start;
                int64_t iEnd = builder->invalid.items[invIdx].end;
                if (rEnd <= iStart) {
                    ++rowIdx;
                } else if (iEnd <= rStart) {
                    ++invIdx;
                } else {
                    return ccFail(error, ccInvalidIntervalOverlap);
                }
            }
        }
    }

    if (builder->count > 0) {
        out->starts = (int64_t *)malloc(builder->count * sizeof(int64_t));
        out->ends = (int64_t *)malloc(builder->count * sizeof(int64_t));
        out->values = (double *)malloc(builder->count * sizeof(double));
        if (!out->starts || !out->ends || !out->values) {
            ccIntervalDataDestroy(out);
            return ccFail(error, ccAllocationFailed);
        }
        for (size_t i = 0; i < builder->count; ++i) {
            out->starts[i] = builder->rows[i].start;
            out->ends[i] = builder->rows[i].end;
            out->values[i] = builder->rows[i].value;
        }
        out->count = builder->count;
    }

    if (mergedInvalid > 0) {
        if (ccCopySpans(builder->invalid.items, mergedInvalid,
                        &out->invalidStarts, &out->invalidEnds, error) != 0) {
            ccIntervalDataDestroy(out);
            return -1;
        }
        out->invalidCount = mergedInvalid;
    }

    return 0;
}

void ccIntervalDataDestroy(ccIntervalData *data) {
    if (!data) return;
    free(data->starts);
    free(data->ends);
    free(data->values);
    free(data->invalidStarts);
    free(data->invalidEnds);
    memset(data, 0, sizeof(*data));
}

int ccReadIntervalsForChrom(const char *path, const char *indexPath,
                            const char *chromosome, int64_t chromLength,
                            const ccParseSpec *spec, ccIntervalData *out,
                            const char **error) {
    htsFile *file = NULL;
    tbx_t *tabix = NULL;
    hts_itr_t *iterator = NULL;
    kstring_t line = {0, 0, NULL};
    char **fields = NULL;
    ccIntervalBuilder builder;
    int maxCol = 0;
    int status = -1;
    int result = -1;
    int tid;

    if (!indexPath || !indexPath[0]) {
        return ccReadAllIntervals(path, &chromosome, &chromLength, 1, spec, out, error);
    }

    memset(out, 0, sizeof(*out));
    memset(&builder, 0, sizeof(builder));
    if (ccSpecMaxColumn(spec, &maxCol, error) != 0) return -1;

    fields = (char **)malloc((size_t)(maxCol + 1) * sizeof(char *));
    if (!fields) return ccFail(error, ccAllocationFailed);

    file = hts_open(path, "r");
    if (!file) {
        ccFail(error, ccInputOpenFailed);
        goto cleanup;
    }

    // query selected chromosome via tabix when indexed
    if (hts_get_format(file)->compression != bgzf ||
        !(tabix = tbx_index_load2(path, indexPath))) {
        ccFail(error, ccInputQueryFailed);
        goto cleanup;
    }
    tabix->conf.ec = tabix->conf.bc;
    tid = tbx_name2id(tabix, chromosome);
    if (tid < 0) {
        result = 0;
        goto cleanup;
    }
    iterator = tbx_itr_queryi(tabix, tid, 0, HTS_POS_MAX);
    if (!iterator) {
        ccFail(error, ccInputQueryFailed);
        goto cleanup;
    }

    while ((status = tbx_itr_next(file, tabix, iterator, &line)) >= 0) {
        int fieldCount;
        ccStripLineEnding(&line);
        if (ccIsMetaLine(line.s, spec->commentChar)) continue;

        fieldCount = ccSplitLine(line.s, spec->delimiter, fields, maxCol + 1);
        if (fieldCount <= spec->chromCol || strcmp(fields[spec->chromCol], chromosome) != 0) {
            ccFail(error, ccInvalidBEDGRAPH);
            goto cleanup;
        }
        if (ccAppendParsedRow(fields, fieldCount, maxCol, chromLength, spec,
                              &builder, error) != 0) {
            goto cleanup;
        }
    }

    if (status < -1) {
        ccFail(error, ccInputReadFailed);
        goto cleanup;
    }
    result = ccFinalizeBuilder(&builder, spec, out, error);

cleanup:
    ccBuilderDestroy(&builder);
    free(line.s);
    free(fields);
    if (iterator) tbx_itr_destroy(iterator);
    if (tabix) tbx_destroy(tabix);
    if (file) hts_close(file);
    return result;
}

int ccReadAllIntervals(const char *path, const char *const *chromNames,
                       const int64_t *chromLengths, size_t chromCount,
                       const ccParseSpec *spec, ccIntervalData *outs,
                       const char **error) {
    htsFile *file = NULL;
    kstring_t line = {0, 0, NULL};
    kstring_t skipped = {0, 0, NULL};
    char **fields = NULL;
    ccChromEntry *sortedChroms = NULL;
    ccIntervalBuilder *builders = NULL;
    int maxCol = 0;
    int status = -1;
    int result = -1;
    int64_t lineIndex = 0;
    ptrdiff_t lastChrom = -1;

    for (size_t i = 0; i < chromCount; ++i) memset(&outs[i], 0, sizeof(outs[i]));
    if (ccSpecMaxColumn(spec, &maxCol, error) != 0) return -1;

    fields = (char **)malloc((size_t)(maxCol + 1) * sizeof(char *));
    if (!fields) return ccFail(error, ccAllocationFailed);

    if (chromCount > 0) {
        sortedChroms = (ccChromEntry *)malloc(chromCount * sizeof(*sortedChroms));
        builders = (ccIntervalBuilder *)calloc(chromCount, sizeof(*builders));
        if (!sortedChroms || !builders) {
            ccFail(error, ccAllocationFailed);
            goto cleanup;
        }
        for (size_t i = 0; i < chromCount; ++i) {
            sortedChroms[i].name = chromNames[i];
            sortedChroms[i].index = i;
        }
        qsort(sortedChroms, chromCount, sizeof(*sortedChroms), ccCompareChromEntry);
    }

    file = hts_open(path, "r");
    if (!file) {
        ccFail(error, ccInputOpenFailed);
        goto cleanup;
    }

    while ((status = hts_getline(file, '\n', &line)) >= 0) {
        int fieldCount;
        const char *chrom;
        ptrdiff_t targetIdx;

        ccStripLineEnding(&line);

        // skip comments, track lines, and leading header rows
        if (lineIndex < spec->skipLines) {
            ++lineIndex;
            continue;
        }
        ++lineIndex;
        if (ccIsMetaLine(line.s, spec->commentChar)) continue;

        fieldCount = ccSplitLine(line.s, spec->delimiter, fields, maxCol + 1);
        if (fieldCount <= spec->chromCol) {
            ccFail(error, ccInvalidBEDGRAPH);
            goto cleanup;
        }
        chrom = fields[spec->chromCol];

        if (lastChrom >= 0 && strcmp(chromNames[lastChrom], chrom) == 0) {
            targetIdx = lastChrom;
        } else if (skipped.l > 0 && strcmp(skipped.s, chrom) == 0) {
            continue;
        } else {
            targetIdx = ccFindChrom(sortedChroms, chromCount, chrom);
            if (targetIdx < 0) {
                skipped.l = 0;
                if (kputs(chrom, &skipped) < 0) {
                    ccFail(error, ccAllocationFailed);
                    goto cleanup;
                }
                continue;
            }
            lastChrom = targetIdx;
        }

        if (ccAppendParsedRow(fields, fieldCount, maxCol, chromLengths[targetIdx],
                              spec, &builders[targetIdx], error) != 0) {
            goto cleanup;
        }
    }

    if (status < -1) {
        ccFail(error, ccInputReadFailed);
        goto cleanup;
    }

    for (size_t i = 0; i < chromCount; ++i) {
        if (ccFinalizeBuilder(&builders[i], spec, &outs[i], error) != 0) {
            for (size_t j = 0; j <= i; ++j) ccIntervalDataDestroy(&outs[j]);
            goto cleanup;
        }
    }
    result = 0;

cleanup:
    if (builders) {
        for (size_t i = 0; i < chromCount; ++i) ccBuilderDestroy(&builders[i]);
        free(builders);
    }
    free(sortedChroms);
    free(line.s);
    free(skipped.s);
    free(fields);
    if (file) hts_close(file);
    return result;
}
