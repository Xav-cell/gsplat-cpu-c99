#include "gsplat.h"

#include <math.h>
#include <stdlib.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static uint64_t gs_rng_state = 0x9E3779B97F4A7C15ULL;

static double gs_rand01(void) {
    uint64_t x = gs_rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    gs_rng_state = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

static void quat_from_axis_angle(double ax, double ay, double az, double angle, double q[4]) {
    double n = sqrt(ax * ax + ay * ay + az * az);
    double s = sin(0.5 * angle);
    if (n < 1e-12) {
        q[0] = 1.0; q[1] = q[2] = q[3] = 0.0;
        return;
    }
    q[0] = cos(0.5 * angle);
    q[1] = (ax / n) * s;
    q[2] = (ay / n) * s;
    q[3] = (az / n) * s;
}

static int cmp_splat_depth(const void *a, const void *b) {
    const GsSplat2D *sa = (const GsSplat2D *)a;
    const GsSplat2D *sb = (const GsSplat2D *)b;
    if (sa->depth < sb->depth) return -1;
    if (sa->depth > sb->depth) return 1;
    return 0;
}

/* Generates a 2,400-Gaussian 3D scene: glowing (2,3) Torus Knot + Spiral Galaxy Disk */
int gs_generate_3d_scene(GsGaussian3D **out_gaussians, int *out_count) {
    int n_knot = 1100;
    int n_spiral = 1100;
    int n_core = 200;
    int total = n_knot + n_spiral + n_core;
    GsGaussian3D *arr = (GsGaussian3D *)malloc((size_t)total * sizeof(GsGaussian3D));
    int idx = 0, i;
    if (!arr) return -1;

    gs_rng_state = 0x51A7F305C99ULL;

    /* 1. (2,3) Trefoil Torus Knot of anisotropic iridescent Gaussians */
    for (i = 0; i < n_knot; i++) {
        double t = 2.0 * M_PI * (double)i / (double)n_knot;
        double r_tube = 0.22 * (0.4 + 0.6 * gs_rand01());
        double phi = 2.0 * M_PI * gs_rand01();
        double R = 1.55 + 0.58 * cos(3.0 * t);
        double x = R * cos(2.0 * t) + r_tube * cos(phi) * cos(2.0 * t);
        double z = R * sin(2.0 * t) + r_tube * cos(phi) * sin(2.0 * t);
        double y = 0.65 * sin(3.0 * t) + r_tube * sin(phi);

        /* Tangent approximation for anisotropic elongation */
        double dt = 0.01;
        double R2 = 1.55 + 0.58 * cos(3.0 * (t + dt));
        double tx = R2 * cos(2.0 * (t + dt)) - R * cos(2.0 * t);
        double tz = R2 * sin(2.0 * (t + dt)) - R * sin(2.0 * t);
        double ty = 0.65 * sin(3.0 * (t + dt)) - 0.65 * sin(3.0 * t);
        double yaw = atan2(tz, tx);

        GsGaussian3D *g = &arr[idx++];
        g->pos[0] = x;
        g->pos[1] = y;
        g->pos[2] = z;
        g->scale[0] = 0.11;
        g->scale[1] = 0.055;
        g->scale[2] = 0.055;
        quat_from_axis_angle(0.2, 1.0, ty, yaw, g->quat);
        g->opacity = 0.62;
        g->rgb[0] = 0.55 + 0.45 * sin(t + 0.0);
        g->rgb[1] = 0.45 + 0.45 * sin(t + 2.1);
        g->rgb[2] = 0.65 + 0.35 * cos(t + 0.7);
    }

    /* 2. Logarithmic 3-arm Spiral Galaxy Disk */
    for (i = 0; i < n_spiral; i++) {
        int arm = i % 3;
        double u = gs_rand01();
        double rad = 0.35 + 2.75 * pow(u, 0.78);
        double angle = (double)arm * (2.0 * M_PI / 3.0) + 1.55 * rad + (gs_rand01() - 0.5) * 0.42;
        double thickness = 0.12 * exp(-0.45 * rad);

        GsGaussian3D *g = &arr[idx++];
        g->pos[0] = rad * cos(angle);
        g->pos[1] = (gs_rand01() - 0.5) * 2.0 * thickness - 0.55;
        g->pos[2] = rad * sin(angle);
        g->scale[0] = 0.09 + 0.06 * gs_rand01();
        g->scale[1] = 0.035;
        g->scale[2] = 0.06 + 0.04 * gs_rand01();
        quat_from_axis_angle(0.0, 1.0, 0.0, -angle, g->quat);
        g->opacity = 0.38 + 0.32 * (1.0 - u);

        /* Warm golden core transitioning to electric cyan/violet outer arms */
        g->rgb[0] = 0.98 * (1.0 - u) + 0.18 * u;
        g->rgb[1] = 0.72 * (1.0 - u) + 0.68 * u;
        g->rgb[2] = 0.25 * (1.0 - u) + 0.98 * u;
    }

    /* 3. Bright volumetric galactic nucleus */
    for (i = 0; i < n_core; i++) {
        double r = 0.42 * pow(gs_rand01(), 1.4);
        double theta = 2.0 * M_PI * gs_rand01();
        double phi = acos(2.0 * gs_rand01() - 1.0);
        GsGaussian3D *g = &arr[idx++];
        g->pos[0] = r * sin(phi) * cos(theta);
        g->pos[1] = r * cos(phi) * 0.65 - 0.15;
        g->pos[2] = r * sin(phi) * sin(theta);
        g->scale[0] = 0.085;
        g->scale[1] = 0.085;
        g->scale[2] = 0.085;
        g->quat[0] = 1.0; g->quat[1] = g->quat[2] = g->quat[3] = 0.0;
        g->opacity = 0.52;
        g->rgb[0] = 1.00;
        g->rgb[1] = 0.92;
        g->rgb[2] = 0.72;
    }

    *out_gaussians = arr;
    *out_count = total;
    return 0;
}

int gs_render_3d(const GsGaussian3D *gaussians, int count, const GsCamera *cam,
                 const double bg[3], double *img_rgb, int *visible_out) {
    GsSplat2D *splats;
    double *trans;
    int vis = 0, i, x, y;
    int npix = cam->width * cam->height;

    if (count < 0 || !cam || !img_rgb) return -1;
    splats = (GsSplat2D *)malloc((size_t)(count > 0 ? count : 1) * sizeof(GsSplat2D));
    trans  = (double *)malloc((size_t)npix * sizeof(double));
    if (!splats || !trans) {
        free(splats);
        free(trans);
        return -1;
    }

    for (i = 0; i < npix; i++) {
        img_rgb[i * 3 + 0] = 0.0;
        img_rgb[i * 3 + 1] = 0.0;
        img_rgb[i * 3 + 2] = 0.0;
        trans[i] = 1.0;
    }

    for (i = 0; i < count; i++) {
        if (gs_project_3d_to_2d(&gaussians[i], cam, &splats[vis])) {
            vis++;
        }
    }

    if (vis > 1) {
        qsort(splats, (size_t)vis, sizeof(GsSplat2D), cmp_splat_depth);
    }

    for (i = 0; i < vis; i++) {
        const GsSplat2D *s = &splats[i];
        for (y = s->min_y; y <= s->max_y; y++) {
            double dy = ((double)y + 0.5) - s->uy;
            int row_off = y * cam->width;
            for (x = s->min_x; x <= s->max_x; x++) {
                int pidx = row_off + x;
                double T = trans[pidx];
                double dx, q, w;
                if (T < 1e-4) continue;

                dx = ((double)x + 0.5) - s->ux;
                q = 0.5 * (s->inv_a * dx * dx + 2.0 * s->inv_b * dx * dy + s->inv_c * dy * dy);
                if (q > 9.0) continue;

                w = s->alpha * exp(-q);
                if (w < (1.0 / 255.0)) continue;
                if (w > 0.99) w = 0.99;

                img_rgb[pidx * 3 + 0] += s->rgb[0] * w * T;
                img_rgb[pidx * 3 + 1] += s->rgb[1] * w * T;
                img_rgb[pidx * 3 + 2] += s->rgb[2] * w * T;
                trans[pidx] = T * (1.0 - w);
            }
        }
    }

    for (i = 0; i < npix; i++) {
        double T = trans[i];
        img_rgb[i * 3 + 0] += T * bg[0];
        img_rgb[i * 3 + 1] += T * bg[1];
        img_rgb[i * 3 + 2] += T * bg[2];
    }

    if (visible_out) *visible_out = vis;
    free(splats);
    free(trans);
    return 0;
}
