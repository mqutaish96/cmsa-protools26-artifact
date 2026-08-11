#include <sys/time.h>
#include <unistd.h>
#include <omp.h> 
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <execinfo.h>


#define N 128   // Matrix size
#define BLOCK_SIZE 64  // Block size (64 / sizeof(int))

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

    fprintf(data_map_file, "# Data object map for matrix multiplication benchmark\n");
    fprintf(data_map_file, "# Format: DATA_OBJECT name=<name> kind=<kind> index=<row> base=<hex> size=<bytes> elem_size=<bytes>\n");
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
    if (data_map_file == NULL || ptr == NULL) {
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

static void register_matrix_rows(const char *name, int64_t **matrix) {
    if (matrix == NULL) {
        return;
    }

    register_data_region(name, "row_pointer_table", -1,
                         matrix,
                         N * sizeof(int64_t *),
                         sizeof(int64_t *));

    for (int i = 0; i < N; i++) {
        register_data_region(name, "row", i,
                             matrix[i],
                             N * sizeof(int64_t),
                             sizeof(int64_t));
    }
}


void Non_blocked_matrix_mult(int64_t** A, int64_t** B, int64_t** C) {

int temp = 0;
 for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
	//temp  += A[i][j] * B[i][j];
            C[i][j] = 0;
            for (int k = 0; k < N; k++) {
                C[i][j] += A[i][k]* B[k][j];
            }
        }
    }

}






void blocked_matrix_multiply(int64_t** A, int64_t** B, int64_t** C) {
    for (int i = 0; i < N; i += BLOCK_SIZE) {
        for (int j = 0; j < N; j += BLOCK_SIZE) {
            for (int k = 0; k < N; k += BLOCK_SIZE) {
                for (int ii = i; ii < i + BLOCK_SIZE; ii++) {
                    for (int jj = j; jj < j + BLOCK_SIZE; jj++) {
                        int sum = 0;
                        for (int kk = k; kk < k + BLOCK_SIZE; kk++) {
                            sum += A[ii][kk] * B[kk][jj];
                        }
                        C[ii][jj] += sum;
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    open_data_object_map();

    int64_t **A; // Declare pointers for matrix A
    int64_t **B; // Declare pointers for matrix B

    // Allocate memory for matrices A and B
    A = (int64_t **)malloc(N * sizeof(int64_t *));
    B = (int64_t **)malloc(N * sizeof(int64_t *));
    
    for (int i = 0; i < N; i++) {
        A[i] = (int64_t *)malloc(N * sizeof(int64_t));
        B[i] = (int64_t *)malloc(N * sizeof(int64_t));
    }

    // Initialize matrices A and B
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) {
            A[i][j] = i;
            B[i][j] = j;
        }
    }
int64_t **C; // Declare pointer for result matrix C

    // Allocate memory for result matrix C
    C = (int64_t **)malloc(N * sizeof(int64_t *));
    
    for (int i = 0; i < N; i++) {
        C[i] = (int64_t *)malloc(N * sizeof(int64_t));
    }

    register_matrix_rows("A", A);
    register_matrix_rows("B", B);
    register_matrix_rows("C", C);
    
    int64_t **D; // Declare pointer for result matrix C

    // Allocate memory for result matrix C
    D= (int64_t **)malloc(N * sizeof(int64_t *));
    
    for (int i = 0; i < N; i++) {
        D[i] = (int64_t *)malloc(N * sizeof(int64_t));
    }

  
    
    printf ("----------------------------------------------------------------------------\n\n");

    blocked_matrix_multiply(A, B, C);
    Non_blocked_matrix_mult(A, B, C);
    
        for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
        
        	if (j == N-1) 
        	printf(" %ld \n\n", A[i][j]);
        	else
           	printf("  %ld", A[i][j]);
        }
    }
        printf ("----------------------------------------------------------------------------\n\n");
        for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
        
        	if (j == N-1) 
        	printf(" %ld \n\n", B[i][j]);
        	else
           	printf("  %ld", B[i][j]);
        }
    }
    
   printf ("----------------------------------------------------------------------------\n\n");
      for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
        
        	if (j == N-1) 
        	printf(" %ld \n\n", C[i][j]);
        	else
           	printf("  %ld", C[i][j]);
        }
    }
    
    
    
    
      // Free allocated memory
    for (int i = 0; i < N; i++) {
        free(A[i]);
        free(B[i]);
        free(C[i]);
    }
    free(A);
    free(B);
    free(C);

    close_data_object_map();
 

    return 0;
}









