#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <errno.h>
#include <string.h>

#define CACHE_SIZE_BYTES (48 * 1024)
#define LINE_SIZE 64
#define ASSOCIATIVITY 12
#define NUM_SETS (CACHE_SIZE_BYTES / (LINE_SIZE * ASSOCIATIVITY))
#define ADDRS_PER_SET (ASSOCIATIVITY * 2) // Exceed associativity for conflicts
#define REPEAT 10000

static FILE *data_map_file = NULL;

static void open_data_object_map(void) {
    const char *path = getenv("DATA_OBJECT_MAP");
    if (path == NULL || path[0] == '\0') {
        path = "data_objects.map";
    }

    data_map_file = fopen(path, "w");
    if (data_map_file == NULL) {
        fprintf(stderr, "warning: could not open data object map '%s': %s\n",
                path, strerror(errno));
        return;
    }

    fprintf(data_map_file, "# Data object map for conflict benchmark\n");
    fprintf(data_map_file, "# Format: DATA_OBJECT name=<name> kind=<kind> index=<slot> base=<hex> size=<bytes> elem_size=<bytes>\n");
    fflush(data_map_file);
}

static void close_data_object_map(void) {
    if (data_map_file != NULL) {
        fclose(data_map_file);
        data_map_file = NULL;
    }
}

static void register_data_region(const char *name,
                                 const char *kind,
                                 int index,
                                 const void *ptr,
                                 size_t size_bytes,
                                 size_t elem_size) {
    if (data_map_file == NULL || ptr == NULL || size_bytes == 0) {
        return;
    }

    fprintf(data_map_file,
            "DATA_OBJECT name=%s kind=%s index=%d base=0x%llx size=%zu elem_size=%zu\n",
            name,
            kind,
            index,
            (unsigned long long)(uintptr_t)ptr,
            size_bytes,
            elem_size);
    fflush(data_map_file);
}

int main() {
    // Allocate enough lines so that each address is at least a cache line apart (avoid overlap)
    size_t total_lines = ADDRS_PER_SET * NUM_SETS;
    size_t total_ints = total_lines * (LINE_SIZE / sizeof(int));
    int *array = (int*)calloc(total_ints, sizeof(int));
    if (!array) {
        printf("Memory allocation failed!\n");
        return 1;
    }

    // For set 0: indices spaced NUM_SETS cache lines apart
    int indices[ADDRS_PER_SET];
    for (int i = 0; i < ADDRS_PER_SET; ++i) {
        indices[i] = i * NUM_SETS * (LINE_SIZE / sizeof(int));
    }

    open_data_object_map();
    for (int i = 0; i < ADDRS_PER_SET; ++i) {
        register_data_region("array", "conflict_set0_slot", i,
                             &array[indices[i]], sizeof(int), sizeof(int));
    }
    register_data_region("indices", "stack_array", -1,
                         indices, sizeof(indices), sizeof(int));
    register_data_region("array_storage", "allocation", -1,
                         array, total_ints * sizeof(int), sizeof(int));

    volatile int sink = 0;
    for (int r = 0; r < REPEAT; ++r) {
        for (int i = 0; i < ADDRS_PER_SET; ++i) {
            sink += array[indices[i]];
        }
    }

    printf("Done. Each inner loop iteration generates at least %d conflict misses in set 0.\n", ADDRS_PER_SET - ASSOCIATIVITY);
    close_data_object_map();
    free(array);
    return 0;
}
