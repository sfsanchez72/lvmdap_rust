/* SciPy 1.17.0 scipy/spatial/_qhull.pyx, the Delaunay path, transcribed to C over Qhull 8.0.2 (qhull_r 2020.2.r):
 *   _Qhull.__init__ (mode b"d", qh_zero, qh_new_qhull_scipy without feaspoint == qh_new_qhull for Delaunay input),
 *   Delaunay._update: triangulate(), get_paraboloid_shift_scale(), get_simplex_facet_array().
 * Owner decision of 25 Dec 2026 (docs/OPEN_DECISIONS.md, Qhull). Output arrays are allocated with malloc and freed by
 * lvmdap_qhull_free. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "libqhull_r/qhull_ra.h"

typedef struct {
    int nsimplex, ndim_facet, ncoplanar, exitcode;
    int *simplices, *neighbors, *coplanar, *good;
    double *equations;
    double paraboloid_scale, paraboloid_shift;
    char *message;
} lvmdap_qhull_out;

void lvmdap_qhull_free(lvmdap_qhull_out *o) {
    free(o->simplices); free(o->neighbors); free(o->coplanar); free(o->good); free(o->equations); free(o->message);
    memset(o, 0, sizeof(*o));
}

/* options: the full command, e.g. "qhull d Qbb Qc Qz Q12 Qt" (SciPy joins a set; Qhull's flags are order-free). */
int lvmdap_qhull_delaunay(int ndim, int numpoints, double *points, const char *options, lvmdap_qhull_out *o) {
    memset(o, 0, sizeof(*o));
    char *buf = NULL; size_t len = 0;
    FILE *err = open_memstream(&buf, &len);
    qhT *qh = (qhT *)malloc(sizeof(qhT));
    if (!qh) return -1;
    qh_zero(qh, err);
    char *cmd = strdup(options);
    int exitcode = qh_new_qhull(qh, ndim, numpoints, points, 0, cmd, NULL, err);
    int facet_ndim = ndim + 1;
    if (exitcode == 0) {
        exitcode = setjmp(qh->errexit);
        if (!exitcode) {
            qh->NOerrexit = False;
            qh_triangulate(qh);
            if (qh->SCALElast) {
                o->paraboloid_scale = qh->last_newhigh / (qh->last_high - qh->last_low);
                o->paraboloid_shift = -qh->last_low * o->paraboloid_scale;
            } else {
                o->paraboloid_scale = 1.0;
                o->paraboloid_shift = 0.0;
            }
            int *id_map = (int *)malloc(sizeof(int) * (qh->facet_id ? qh->facet_id : 1));
            for (unsigned int i = 0; i < qh->facet_id; i++) id_map[i] = -1;
            facetT *facet = qh->facet_list;
            int j = 0;
            while (facet && facet->next) {
                if (facet->upperdelaunay == qh->UPPERdelaunay) {
                    if (!facet->simplicial && (qh_setsize(qh, facet->vertices) != facet_ndim ||
                                               qh_setsize(qh, facet->neighbors) != facet_ndim)) {
                        fprintf(err, "non-simplical facet encountered: %d vertices", qh_setsize(qh, facet->vertices));
                        exitcode = -2;
                        break;
                    }
                    id_map[facet->id] = j;
                    j++;
                }
                facet = facet->next;
            }
            if (exitcode == 0) {
                o->nsimplex = j; o->ndim_facet = facet_ndim;
                o->simplices = (int *)calloc((size_t)j * facet_ndim + 1, sizeof(int));
                o->neighbors = (int *)calloc((size_t)j * facet_ndim + 1, sizeof(int));
                o->equations = (double *)calloc((size_t)j * (facet_ndim + 1) + 1, sizeof(double));
                o->good = (int *)calloc((size_t)j + 1, sizeof(int));
                int cap = 10, nc = 0;
                o->coplanar = (int *)calloc((size_t)cap * 3, sizeof(int));
                facet = qh->facet_list; j = 0;
                while (facet && facet->next) {
                    if (facet->upperdelaunay != qh->UPPERdelaunay) { facet = facet->next; continue; }
                    unsigned int lower_bound = 0;
                    if (facet->toporient == qh_ORIENTclock && facet_ndim == 3) {
                        for (int i = 0; i < 2; i++) {
                            unsigned int swapped = 1 ^ i;
                            vertexT *vertex = (vertexT *)facet->vertices->e[i].p;
                            o->simplices[j * facet_ndim + swapped] = qh_pointid(qh, vertex->point);
                            facetT *neighbor = (facetT *)facet->neighbors->e[i].p;
                            o->neighbors[j * facet_ndim + swapped] = id_map[neighbor->id];
                        }
                        lower_bound = 2;
                    }
                    for (int i = (int)lower_bound; i < facet_ndim; i++) {
                        vertexT *vertex = (vertexT *)facet->vertices->e[i].p;
                        o->simplices[j * facet_ndim + i] = qh_pointid(qh, vertex->point);
                        facetT *neighbor = (facetT *)facet->neighbors->e[i].p;
                        o->neighbors[j * facet_ndim + i] = id_map[neighbor->id];
                    }
                    for (int i = 0; i < facet_ndim; i++) o->equations[j * (facet_ndim + 1) + i] = facet->normal[i];
                    o->equations[j * (facet_ndim + 1) + facet_ndim] = facet->offset;
                    if (facet->coplanarset) {
                        for (int i = 0; i < qh_setsize(qh, facet->coplanarset); i++) {
                            pointT *point = (pointT *)facet->coplanarset->e[i].p;
                            realT dist;
                            vertexT *vertex = qh_nearvertex(qh, facet, point, &dist);
                            if (nc >= cap) {
                                int ncap = 2 * nc + 1;
                                o->coplanar = (int *)realloc(o->coplanar, sizeof(int) * (size_t)ncap * 3);
                                cap = ncap;
                            }
                            o->coplanar[nc * 3] = qh_pointid(qh, point);
                            o->coplanar[nc * 3 + 1] = id_map[facet->id];
                            o->coplanar[nc * 3 + 2] = qh_pointid(qh, vertex->point);
                            nc++;
                        }
                    }
                    o->good[j] = facet->good;
                    j++;
                    facet = facet->next;
                }
                o->ncoplanar = nc;
            }
            free(id_map);
        }
        qh->NOerrexit = True;
    }
    int curlong, totlong;
    qh_freeqhull(qh, !qh_ALL);
    qh_memfreeshort(qh, &curlong, &totlong);
    free(qh);
    free(cmd);
    fclose(err);
    o->message = buf;
    o->exitcode = exitcode;
    return exitcode;
}
