#include "gsplat.h"

#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void vec3_sub(const double a[3], const double b[3], double out[3]) {
    out[0] = a[0] - b[0];
    out[1] = a[1] - b[1];
    out[2] = a[2] - b[2];
}

static void vec3_cross(const double a[3], const double b[3], double out[3]) {
    out[0] = a[1] * b[2] - a[2] * b[1];
    out[1] = a[2] * b[0] - a[0] * b[2];
    out[2] = a[0] * b[1] - a[1] * b[0];
}

static double vec3_dot(const double a[3], const double b[3]) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

static void vec3_normalize(double v[3]) {
    double n = sqrt(vec3_dot(v, v));
    if (n > 1e-12) {
        v[0] /= n;
        v[1] /= n;
        v[2] /= n;
    }
}

void gs_camera_init(GsCamera *cam, const double eye[3], const double target[3],
                    const double up[3], double fov_y_deg, int width, int height) {
    double fwd[3], right[3], cam_up[3];
    double f_rad = fov_y_deg * M_PI / 180.0;

    memcpy(cam->eye, eye, 3 * sizeof(double));
    memcpy(cam->target, target, 3 * sizeof(double));
    memcpy(cam->up, up, 3 * sizeof(double));
    cam->width = width;
    cam->height = height;

    cam->fy = 0.5 * (double)height / tan(0.5 * f_rad);
    cam->fx = cam->fy;
    cam->cx = 0.5 * (double)width;
    cam->cy = 0.5 * (double)height;

    /* Forward = +Z in camera space (pointing from eye toward target) */
    vec3_sub(target, eye, fwd);
    vec3_normalize(fwd);
    vec3_cross(fwd, up, right);
    vec3_normalize(right);
    /* Screen Y goes downward: cam_down = cross(fwd, right) */
    vec3_cross(fwd, right, cam_up);
    vec3_normalize(cam_up);

    /* Row 0 = right (+X), Row 1 = down (+Y), Row 2 = fwd (+Z) */
    cam->W[0] = right[0];  cam->W[1] = right[1];  cam->W[2] = right[2];
    cam->W[3] = cam_up[0]; cam->W[4] = cam_up[1]; cam->W[5] = cam_up[2];
    cam->W[6] = fwd[0];    cam->W[7] = fwd[1];    cam->W[8] = fwd[2];

    cam->t[0] = -vec3_dot(right, eye);
    cam->t[1] = -vec3_dot(cam_up, eye);
    cam->t[2] = -vec3_dot(fwd, eye);
}

void gs_quat_to_mat3(const double q[4], GsMat3 *R) {
    double n = sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double w, x, y, z;
    if (n < 1e-12) {
        w = 1.0; x = y = z = 0.0;
    } else {
        w = q[0] / n; x = q[1] / n; y = q[2] / n; z = q[3] / n;
    }
    R->m[0] = 1.0 - 2.0 * (y * y + z * z);
    R->m[1] = 2.0 * (x * y - w * z);
    R->m[2] = 2.0 * (x * z + w * y);

    R->m[3] = 2.0 * (x * y + w * z);
    R->m[4] = 1.0 - 2.0 * (x * x + z * z);
    R->m[5] = 2.0 * (y * z - w * x);

    R->m[6] = 2.0 * (x * z - w * y);
    R->m[7] = 2.0 * (y * z + w * x);
    R->m[8] = 1.0 - 2.0 * (x * x + y * y);
}

/* Compute symmetric 3D covariance Sigma = R * S * S^T * R^T, stored as [xx, xy, xz, yy, yz, zz] */
void gs_cov3d_from_scale_quat(const double scale[3], const double q[4], double cov3d[6]) {
    GsMat3 R;
    double M[9];
    gs_quat_to_mat3(q, &R);

    /* M = R * diag(s) */
    M[0] = R.m[0] * scale[0]; M[1] = R.m[1] * scale[1]; M[2] = R.m[2] * scale[2];
    M[3] = R.m[3] * scale[0]; M[4] = R.m[4] * scale[1]; M[5] = R.m[5] * scale[2];
    M[6] = R.m[6] * scale[0]; M[7] = R.m[7] * scale[1]; M[8] = R.m[8] * scale[2];

    /* Sigma = M * M^T */
    cov3d[0] = M[0] * M[0] + M[1] * M[1] + M[2] * M[2];
    cov3d[1] = M[0] * M[3] + M[1] * M[4] + M[2] * M[5];
    cov3d[2] = M[0] * M[6] + M[1] * M[7] + M[2] * M[8];
    cov3d[3] = M[3] * M[3] + M[4] * M[4] + M[5] * M[5];
    cov3d[4] = M[3] * M[6] + M[4] * M[7] + M[5] * M[8];
    cov3d[5] = M[6] * M[6] + M[7] * M[7] + M[8] * M[8];
}

int gs_project_3d_to_2d(const GsGaussian3D *g, const GsCamera *cam, GsSplat2D *out) {
    double p_cam[3];
    double cov3d[6];
    double V[9];
    double T[6]; /* 2x3 = J * W */
    double TV[6];
    double s00, s01, s11, det, inv_det;
    double mid, disc, lambda1, lambda2, radius;
    double tx, ty, tz, lim_x, lim_y;

    p_cam[0] = cam->W[0] * g->pos[0] + cam->W[1] * g->pos[1] + cam->W[2] * g->pos[2] + cam->t[0];
    p_cam[1] = cam->W[3] * g->pos[0] + cam->W[4] * g->pos[1] + cam->W[5] * g->pos[2] + cam->t[1];
    p_cam[2] = cam->W[6] * g->pos[0] + cam->W[7] * g->pos[1] + cam->W[8] * g->pos[2] + cam->t[2];

    if (p_cam[2] <= 0.15) return 0; /* Behind near plane */

    tz = p_cam[2];
    lim_x = 1.3 * (double)cam->width / (2.0 * cam->fx);
    lim_y = 1.3 * (double)cam->height / (2.0 * cam->fy);
    tx = p_cam[0] / tz;
    ty = p_cam[1] / tz;
    if (tx < -lim_x) tx = -lim_x;
    if (tx >  lim_x) tx =  lim_x;
    if (ty < -lim_y) ty = -lim_y;
    if (ty >  lim_y) ty =  lim_y;
    tx *= tz;
    ty *= tz;

    /* Jacobian of perspective projection (top 2 rows):
       J = [[fx/tz, 0, -fx*tx/(tz^2)],
            [0, fy/tz, -fy*ty/(tz^2)]] */
    {
        double j00 = cam->fx / tz;
        double j02 = -cam->fx * tx / (tz * tz);
        double j11 = cam->fy / tz;
        double j12 = -cam->fy * ty / (tz * tz);

        /* T = J * W (2x3) */
        T[0] = j00 * cam->W[0] + j02 * cam->W[6];
        T[1] = j00 * cam->W[1] + j02 * cam->W[7];
        T[2] = j00 * cam->W[2] + j02 * cam->W[8];

        T[3] = j11 * cam->W[3] + j12 * cam->W[6];
        T[4] = j11 * cam->W[4] + j12 * cam->W[7];
        T[5] = j11 * cam->W[5] + j12 * cam->W[8];
    }

    gs_cov3d_from_scale_quat(g->scale, g->quat, cov3d);
    V[0] = cov3d[0]; V[1] = cov3d[1]; V[2] = cov3d[2];
    V[3] = cov3d[1]; V[4] = cov3d[3]; V[5] = cov3d[4];
    V[6] = cov3d[2]; V[7] = cov3d[4]; V[8] = cov3d[5];

    /* TV = T * V (2x3) */
    TV[0] = T[0] * V[0] + T[1] * V[3] + T[2] * V[6];
    TV[1] = T[0] * V[1] + T[1] * V[4] + T[2] * V[7];
    TV[2] = T[0] * V[2] + T[1] * V[5] + T[2] * V[8];

    TV[3] = T[3] * V[0] + T[4] * V[3] + T[5] * V[6];
    TV[4] = T[3] * V[1] + T[4] * V[4] + T[5] * V[7];
    TV[5] = T[3] * V[2] + T[4] * V[5] + T[5] * V[8];

    /* Sigma' = TV * T^T + 0.3 * I (EWA anti-aliasing low-pass filter) */
    s00 = TV[0] * T[0] + TV[1] * T[1] + TV[2] * T[2] + 0.3;
    s01 = TV[0] * T[3] + TV[1] * T[4] + TV[2] * T[5];
    s11 = TV[3] * T[3] + TV[4] * T[4] + TV[5] * T[5] + 0.3;

    det = s00 * s11 - s01 * s01;
    if (det <= 1e-12) return 0;

    inv_det = 1.0 / det;
    out->inv_a =  s11 * inv_det;
    out->inv_b = -s01 * inv_det;
    out->inv_c =  s00 * inv_det;

    mid = 0.5 * (s00 + s11);
    disc = mid * mid - det;
    if (disc < 0.0) disc = 0.0;
    lambda1 = mid + sqrt(disc);
    lambda2 = mid - sqrt(disc);
    radius = ceil(3.0 * sqrt(lambda1 > lambda2 ? lambda1 : lambda2));
    if (radius < 1.0) radius = 1.0;

    out->ux = cam->fx * (p_cam[0] / tz) + cam->cx;
    out->uy = cam->fy * (p_cam[1] / tz) + cam->cy;
    out->depth = tz;
    out->alpha = g->opacity;
    out->rgb[0] = g->rgb[0];
    out->rgb[1] = g->rgb[1];
    out->rgb[2] = g->rgb[2];
    out->radius = radius;

    out->min_x = (int)floor(out->ux - radius);
    out->max_x = (int)ceil(out->ux + radius);
    out->min_y = (int)floor(out->uy - radius);
    out->max_y = (int)ceil(out->uy + radius);

    if (out->max_x < 0 || out->min_x >= cam->width ||
        out->max_y < 0 || out->min_y >= cam->height) {
        return 0;
    }
    if (out->min_x < 0) out->min_x = 0;
    if (out->max_x >= cam->width) out->max_x = cam->width - 1;
    if (out->min_y < 0) out->min_y = 0;
    if (out->max_y >= cam->height) out->max_y = cam->height - 1;

    return 1;
}
