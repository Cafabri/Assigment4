#include <stdint.h>
#include <omp.h>

/*
 * Small helpers exported by the shared library (kernels.dll) next to the kernels of
 * matmul.c and parallel.c, which are copied unchanged from Assignment 3.
 */

/* Disables dynamic adjustment of the team size, so num_threads(p) gives p threads. */
void omp_dynamic_off(void) { omp_set_dynamic(0); }

/* Number of threads that a parallel region with num_threads(threads) really gets. */
int omp_team_size(int threads) {
    int team = 0;
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    return team;
}

/* Checksum of Assignments 1-3: sequential sum of all elements in memory order, so it can
   be compared bit for bit with results/assignment3_checksums.csv. */
double sum_matrix(const double *M, int64_t count) {
    double s = 0.0;
    for (int64_t p = 0; p < count; p++)
        s += M[p];
    return s;
}
