// Build beside kernel_profile.py with CUDA 12 CUPTI headers and library:
// cc -shared -O2 -fPIC -pthread -I"$CUDA_HOME/include" cuda_profile.c -L"$CUDA_HOME/lib64" -Wl,-rpath,"$CUDA_HOME/lib64" -lcupti -o cuda_profile.so
#define _POSIX_C_SOURCE 200809L
#include <cupti.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// CUPTI supplies completed GPU timestamps in nanoseconds, independently of Python timers.
typedef struct Entry {
    char *name;
    unsigned long long calls, ns;
    struct Entry *next;
} Entry;
static Entry *entries;
static size_t lost;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

static void CUPTIAPI request_buffer(uint8_t **buffer, size_t *size, size_t *limit) {
    *size = 4 * 1024 * 1024;
    *buffer = malloc(*size);
    if (!*buffer) *size = 0;
    *limit = 0;
}

static void CUPTIAPI collect(CUcontext ctx, uint32_t stream, uint8_t *buffer,
                             size_t capacity, size_t valid) {
    CUpti_Activity *record = NULL;
    pthread_mutex_lock(&lock);
    while (cuptiActivityGetNextRecord(buffer, valid, &record) == CUPTI_SUCCESS) {
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        CUpti_ActivityKernel9 *kernel = (CUpti_ActivityKernel9 *)record;
        if (!kernel->start || kernel->end < kernel->start) { ++lost; continue; }
        Entry *e = entries;
        while (e && strcmp(e->name, kernel->name)) e = e->next;
        if (!e) {
            e = calloc(1, sizeof(*e));
            if (!e || !(e->name = strdup(kernel->name))) { free(e); ++lost; continue; }
            e->next = entries;
            entries = e;
        }
        e->calls++;
        e->ns += kernel->end - kernel->start;
    }
    size_t dropped = 0;
    cuptiActivityGetNumDroppedRecords(ctx, stream, &dropped);
    lost += dropped;
    pthread_mutex_unlock(&lock);
    free(buffer);
}

const char *start_profile(void) {
    CUptiResult result = cuptiActivityRegisterCallbacks(request_buffer, collect);
    if (result == CUPTI_SUCCESS)
        result = cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    if (result == CUPTI_SUCCESS) return NULL;
    const char *message = "CUPTI initialization failed";
    cuptiGetResultString(result, &message);
    return message;
}

int finish_profile(const char *path) {
    CUptiResult disable = cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    CUptiResult flush = cuptiActivityFlushAll(0);
    if (disable != CUPTI_SUCCESS || flush != CUPTI_SUCCESS) return -1;
    FILE *out = fopen(path, "w");
    if (!out) return -1;
    pthread_mutex_lock(&lock);
    while (entries) {
        Entry *e = entries;
        fprintf(out, "%llu\t%llu\t%s\n", e->ns, e->calls, e->name);
        entries = e->next;
        free(e->name);
        free(e);
    }
    pthread_mutex_unlock(&lock);
    if (fclose(out)) return -1;
    return (int)lost;
}
