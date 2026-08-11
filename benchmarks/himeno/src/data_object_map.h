#ifndef DATA_OBJECT_MAP_H
#define DATA_OBJECT_MAP_H

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE *data_object_map_fp = NULL;

static void data_object_map_open(const char *requested_path,
                                 const char *default_path,
                                 const char *variant)
{
  const char *env_path = getenv("DATA_OBJECT_MAP");
  const char *path = NULL;

  if(env_path != NULL && env_path[0] != '\0') {
    path = env_path;
  } else if(requested_path != NULL && requested_path[0] != '\0') {
    path = requested_path;
  } else {
    path = default_path;
  }

  data_object_map_fp = fopen(path, "w");
  if(data_object_map_fp == NULL) {
    fprintf(stderr, "warning: could not open data object map '%s': %s\n",
            path, strerror(errno));
    return;
  }

  fprintf(data_object_map_fp, "# Data object map for Himeno benchmark\n");
  fprintf(data_object_map_fp, "# variant=%s\n", variant ? variant : "unknown");
  fprintf(data_object_map_fp, "# Format: DATA_OBJECT name=<name> kind=<kind> index=<component> base=<hex> size=<bytes> elem_size=<bytes>\n");
  fflush(data_object_map_fp);
}

static void data_object_map_close(void)
{
  if(data_object_map_fp != NULL) {
    fclose(data_object_map_fp);
    data_object_map_fp = NULL;
  }
}

static void data_object_map_region(const char *name,
                                   const char *kind,
                                   int index,
                                   const void *base,
                                   size_t size_bytes,
                                   size_t elem_size)
{
  if(data_object_map_fp == NULL || base == NULL || size_bytes == 0) {
    return;
  }

  fprintf(data_object_map_fp,
          "DATA_OBJECT name=%s kind=%s index=%d base=0x%llx size=%zu elem_size=%zu\n",
          name,
          kind,
          index,
          (unsigned long long)(uintptr_t)base,
          size_bytes,
          elem_size);
  fflush(data_object_map_fp);
}

#endif
