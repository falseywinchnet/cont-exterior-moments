#ifndef CONT_THIN_H
#define CONT_THIN_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

typedef struct ThinPlan ThinPlan;

/* All positions, rest coordinates and velocities are flat contiguous n x 3
   rows of doubles. The caller owns all arrays. Indices are zero-based.
   A mesh supplies its own face, undirected edge and free rim incidence.
   The pulse-only interface accepts isolated points and independent lines. */
typedef struct ThinMesh {
    size_t nodes;
    size_t faces;
    size_t edges;
    size_t rim;
    const uint32_t* face_ids; /* faces x 3 */
    const uint32_t* edge_ids; /* edges x 2 */
    const uint32_t* rim_ids;  /* rim x 2 */
    const double* rest;
    const double* mass; /* nodes positive masses */
    double shear, bulk, bend;
} ThinMesh;

typedef struct ThinCapacity {
    size_t voxels;    /* scalar address map */
    size_t sites;     /* simultaneously stored tensor samples */
    size_t emissions; /* material quadrature reads per grade */
    size_t forces;    /* nonzero force coordinates across all grades */
} ThinCapacity;

enum ThinChannel { THIN_POINTS = 1, THIN_RIM = 2, THIN_FACES = 4, THIN_EDGES = 8, THIN_ALL = 15 };
typedef struct ThinConfig {
    double pitch, gap, step, restitution;
    double phase[3];
    unsigned channels;
    unsigned span;  /* 0 for the normal covariance, 1 for its range */
    unsigned chart; /* 0 fixed axes, 1 principal normal and travel scale */
} ThinConfig;
typedef struct ThinStats {
    size_t voxels, peak_sites, writes, peak_emissions, rows, responses;
    size_t byte_capacity;
    double initial, final, loss, lower_loss, amplitude, fraction, pressure_time;
    double momentum, angular, center, normal_pitch;
} ThinStats;
enum ThinStatus { THIN_OK = 0, THIN_ARGUMENT = 1, THIN_SIZE = 2, THIN_RANGE = 3, THIN_MEMORY = 4 };

/* Creation copies the mesh and preallocates the entire private workspace.
   Returns NULL for invalid data, storage bounds or allocation failure.
   Destroy once. Use separate plans for concurrent execution. */
ThinPlan* thin_create(const ThinMesh* mesh, const ThinCapacity* capacity);
void thin_destroy(ThinPlan* plan);

/* Independent arrays, including stats, borrowed only for this call. Each
   call is one flight or a full material step. On nonzero status outputs
   remain unchanged. The same plan can then accept another input. */
int thin_flight(ThinPlan* plan, const ThinConfig* config, size_t n, const double* x, const double* v,
                double* y, double* w, ThinStats* stats);
int thin_material(ThinPlan* plan, const ThinConfig* config, size_t n, const double* x, const double* v,
                  double* y, double* w, ThinStats* stats);

#ifdef __cplusplus
}
#endif
#endif
