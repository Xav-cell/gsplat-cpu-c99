#define _POSIX_C_SOURCE 200809L
#include "gsplat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static double wall_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t opt_rng = 0xD1B54A32D192ED03ULL;

static double rand01(void) {
    uint64_t x = opt_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    opt_rng = x;
    return (double)((x * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0);
}

double gs_sigmoid(double x) {
    if (x >= 0.0) {
        double z = exp(-x);
        return 1.0 / (1.0 + z);
    } else {
        double z = exp(x);
        return z / (1.0 + z);
    }
}

static double clamp_d(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void gs_param_to_direct(const GsParam2D *p, GsDirect2D *d) {
    double lsx = clamp_d(p->log_sx, -0.5, 4.2);
    double lsy = clamp_d(p->log_sy, -0.5, 4.2);
    double lam1 = exp(-2.0 * lsx);
    double lam2 = exp(-2.0 * lsy);
    double u = cos(p->theta);
    double v = sin(p->theta);

    d->ux = p->ux;
    d->uy = p->uy;
    d->inv_a = lam1 * u * u + lam2 * v * v;
    d->inv_b = (lam1 - lam2) * u * v;
    d->inv_c = lam1 * v * v + lam2 * u * u;
    d->alpha = gs_sigmoid(p->logit_alpha);
    d->rgb[0] = gs_sigmoid(p->logit_rgb[0]);
    d->rgb[1] = gs_sigmoid(p->logit_rgb[1]);
    d->rgb[2] = gs_sigmoid(p->logit_rgb[2]);
}

static void splat_bbox(const GsDirect2D *s, int width, int height, double nsigma,
                       int *min_x, int *max_x, int *min_y, int *max_y) {
    double det = s->inv_a * s->inv_c - s->inv_b * s->inv_b;
    double rx, ry;
    if (det <= 1e-12) {
        *min_x = 0; *max_x = -1;
        *min_y = 0; *max_y = -1;
        return;
    }
    /* Marginal variances: Sigma_xx = inv_c / det, Sigma_yy = inv_a / det */
    rx = nsigma * sqrt(s->inv_c / det);
    ry = nsigma * sqrt(s->inv_a / det);
    *min_x = (int)floor(s->ux - rx);
    *max_x = (int)ceil(s->ux + rx);
    *min_y = (int)floor(s->uy - ry);
    *max_y = (int)ceil(s->uy + ry);
    if (*min_x < 0) *min_x = 0;
    if (*max_x >= width) *max_x = width - 1;
    if (*min_y < 0) *min_y = 0;
    if (*max_y >= height) *max_y = height - 1;
}

void gs2d_forward_direct(const GsDirect2D *splats, int count, int width, int height,
                         const double bg[3], double *out_rgb) {
    int npix = width * height;
    double *trans = (double *)malloc((size_t)npix * sizeof(double));
    double nsigma = (npix <= 1024) ? 10.0 : 4.0;
    int i, x, y;
    if (!trans) return;

    for (i = 0; i < npix; i++) {
        out_rgb[i * 3 + 0] = 0.0;
        out_rgb[i * 3 + 1] = 0.0;
        out_rgb[i * 3 + 2] = 0.0;
        trans[i] = 1.0;
    }

    for (i = 0; i < count; i++) {
        const GsDirect2D *s = &splats[i];
        int x0, x1, y0, y1;
        splat_bbox(s, width, height, nsigma, &x0, &x1, &y0, &y1);
        for (y = y0; y <= y1; y++) {
            double dy = ((double)y + 0.5) - s->uy;
            int row = y * width;
            for (x = x0; x <= x1; x++) {
                int p = row + x;
                double dx = ((double)x + 0.5) - s->ux;
                double q = 0.5 * (s->inv_a * dx * dx + 2.0 * s->inv_b * dx * dy + s->inv_c * dy * dy);
                double g = exp(-q);
                double w = s->alpha * g;
                double T = trans[p];
                if (w > 0.99) w = 0.99;
                if (w < 0.0) w = 0.0;
                out_rgb[p * 3 + 0] += s->rgb[0] * w * T;
                out_rgb[p * 3 + 1] += s->rgb[1] * w * T;
                out_rgb[p * 3 + 2] += s->rgb[2] * w * T;
                trans[p] = T * (1.0 - w);
            }
        }
    }

    for (i = 0; i < npix; i++) {
        double T = trans[i];
        out_rgb[i * 3 + 0] += T * bg[0];
        out_rgb[i * 3 + 1] += T * bg[1];
        out_rgb[i * 3 + 2] += T * bg[2];
    }

    free(trans);
}

/* Exact forward + analytical backward pass wrt (ux, uy, inv_a, inv_b, inv_c, alpha, rgb) */
double gs2d_forward_backward_direct(const GsDirect2D *splats, int count,
                                    int width, int height, const double bg[3],
                                    const double *target_rgb, double l1_weight,
                                    double *out_rgb, GsDirect2DGrad *grads,
                                    double *out_l2, double *out_l1) {
    int npix = width * height;
    double *trans = (double *)malloc((size_t)npix * sizeof(double));
    double *c_after = (double *)malloc((size_t)npix * 3U * sizeof(double));
    double *dC = (double *)malloc((size_t)npix * 3U * sizeof(double));
    double nsigma = (npix <= 1024) ? 10.0 : 4.0;
    double inv_n3 = 1.0 / (double)(npix * 3);
    double sum_l2 = 0.0, sum_l1 = 0.0;
    int i, x, y;

    if (!trans || !c_after || !dC) {
        free(trans); free(c_after); free(dC);
        return 0.0;
    }

    for (i = 0; i < npix; i++) {
        out_rgb[i * 3 + 0] = 0.0;
        out_rgb[i * 3 + 1] = 0.0;
        out_rgb[i * 3 + 2] = 0.0;
        trans[i] = 1.0;
    }
    memset(grads, 0, (size_t)count * sizeof(GsDirect2DGrad));

    /* Forward pass */
    for (i = 0; i < count; i++) {
        const GsDirect2D *s = &splats[i];
        int x0, x1, y0, y1;
        splat_bbox(s, width, height, nsigma, &x0, &x1, &y0, &y1);
        for (y = y0; y <= y1; y++) {
            double dy = ((double)y + 0.5) - s->uy;
            int row = y * width;
            for (x = x0; x <= x1; x++) {
                int p = row + x;
                double dx = ((double)x + 0.5) - s->ux;
                double q = 0.5 * (s->inv_a * dx * dx + 2.0 * s->inv_b * dx * dy + s->inv_c * dy * dy);
                double g = exp(-q);
                double w = s->alpha * g;
                double T = trans[p];
                if (w > 0.99) w = 0.99;
                if (w < 0.0) w = 0.0;
                out_rgb[p * 3 + 0] += s->rgb[0] * w * T;
                out_rgb[p * 3 + 1] += s->rgb[1] * w * T;
                out_rgb[p * 3 + 2] += s->rgb[2] * w * T;
                trans[p] = T * (1.0 - w);
            }
        }
    }

    /* Finalize image, compute loss & dL/dC, initialize back-to-front C_after */
    for (i = 0; i < npix; i++) {
        double T = trans[i];
        int k;
        for (k = 0; k < 3; k++) {
            double pred = out_rgb[i * 3 + k] + T * bg[k];
            double diff = pred - target_rgb[i * 3 + k];
            double sgn = (diff > 0.0) ? 1.0 : ((diff < 0.0) ? -1.0 : 0.0);
            out_rgb[i * 3 + k] = pred;
            c_after[i * 3 + k] = T * bg[k];
            sum_l2 += diff * diff;
            sum_l1 += fabs(diff);
            dC[i * 3 + k] = ((1.0 - l1_weight) * 2.0 * diff + l1_weight * sgn) * inv_n3;
        }
    }

    /* Exact analytical backward pass (back-to-front transmittance recursion) */
    for (i = count - 1; i >= 0; i--) {
        const GsDirect2D *s = &splats[i];
        GsDirect2DGrad *gr = &grads[i];
        int x0, x1, y0, y1;
        splat_bbox(s, width, height, nsigma, &x0, &x1, &y0, &y1);
        for (y = y0; y <= y1; y++) {
            double dy = ((double)y + 0.5) - s->uy;
            int row = y * width;
            for (x = x0; x <= x1; x++) {
                int p = row + x;
                double dx = ((double)x + 0.5) - s->ux;
                double q = 0.5 * (s->inv_a * dx * dx + 2.0 * s->inv_b * dx * dy + s->inv_c * dy * dy);
                double g = exp(-q);
                double raw_w = s->alpha * g;
                double w = raw_w;
                int unclamped = 1;
                double one_minus_w, T_i, dL_dw;
                double dc0, dc1, dc2;

                if (w > 0.99) { w = 0.99; unclamped = 0; }
                if (w < 0.0)  { w = 0.0;  unclamped = 0; }

                one_minus_w = 1.0 - w;
                T_i = trans[p] / one_minus_w;

                dc0 = dC[p * 3 + 0];
                dc1 = dC[p * 3 + 1];
                dc2 = dC[p * 3 + 2];

                /* dL / dc_i */
                gr->d_rgb[0] += dc0 * w * T_i;
                gr->d_rgb[1] += dc1 * w * T_i;
                gr->d_rgb[2] += dc2 * w * T_i;

                /* dL / dw_i = sum_k dC_k * (c_{i,k} * T_i - C_after_k / (1 - w_i)) */
                dL_dw = dc0 * (s->rgb[0] * T_i - c_after[p * 3 + 0] / one_minus_w)
                      + dc1 * (s->rgb[1] * T_i - c_after[p * 3 + 1] / one_minus_w)
                      + dc2 * (s->rgb[2] * T_i - c_after[p * 3 + 2] / one_minus_w);

                if (unclamped) {
                    double dL_dq = -dL_dw * s->alpha * g;
                    gr->d_alpha += dL_dw * g;
                    gr->d_inv_a += dL_dq * (0.5 * dx * dx);
                    gr->d_inv_b += dL_dq * (dx * dy);
                    gr->d_inv_c += dL_dq * (0.5 * dy * dy);
                    gr->d_ux    += dL_dq * (-(s->inv_a * dx + s->inv_b * dy));
                    gr->d_uy    += dL_dq * (-(s->inv_b * dx + s->inv_c * dy));
                }

                /* Update suffix color & transmittance for earlier splats */
                c_after[p * 3 + 0] += s->rgb[0] * w * T_i;
                c_after[p * 3 + 1] += s->rgb[1] * w * T_i;
                c_after[p * 3 + 2] += s->rgb[2] * w * T_i;
                trans[p] = T_i;
            }
        }
    }

    free(trans);
    free(c_after);
    free(dC);

    if (out_l2) *out_l2 = sum_l2 * inv_n3;
    if (out_l1) *out_l1 = sum_l1 * inv_n3;
    return (1.0 - l1_weight) * (sum_l2 * inv_n3) + l1_weight * (sum_l1 * inv_n3);
}

static double eval_l2_direct(const GsDirect2D *splats, int count, int W, int H,
                             const double bg[3], const double *target, double *buf) {
    int i, n3 = W * H * 3;
    double s = 0.0;
    gs2d_forward_direct(splats, count, W, H, bg, buf);
    for (i = 0; i < n3; i++) {
        double d = buf[i] - target[i];
        s += d * d;
    }
    return s / (double)n3;
}

static double rel_err(double a, double b) {
    double denom = fabs(a) + fabs(b);
    if (denom < 1e-10) return fabs(a - b);
    return fabs(a - b) / denom;
}

/* Central finite-difference verification of dL/dmu, dL/dSigma^-1, dL/dc, dL/dalpha */
int gs2d_gradcheck_direct(double *max_rel_err_out, double per_group_err[4]) {
    enum { W = 16, H = 16, N = 5 };
    double bg[3] = {0.12, 0.18, 0.24};
    double target[W * H * 3];
    double img[W * H * 3];
    GsDirect2D splats[N];
    GsDirect2DGrad grads[N];
    double eps = 1e-6;
    double max_err = 0.0;
    double g_err[4] = {0.0, 0.0, 0.0, 0.0}; /* [0]=mu, [1]=Sigma^-1, [2]=rgb, [3]=alpha */
    int i;

    opt_rng = 0x123456789ABCDEF0ULL;
    for (i = 0; i < W * H * 3; i++) target[i] = rand01();

    for (i = 0; i < N; i++) {
        double theta = rand01() * M_PI;
        double sx = 1.5 + 2.5 * rand01();
        double sy = 1.5 + 2.5 * rand01();
        double l1 = 1.0 / (sx * sx), l2 = 1.0 / (sy * sy);
        double u = cos(theta), v = sin(theta);
        splats[i].ux = 3.0 + 10.0 * rand01();
        splats[i].uy = 3.0 + 10.0 * rand01();
        splats[i].inv_a = l1 * u * u + l2 * v * v;
        splats[i].inv_b = (l1 - l2) * u * v;
        splats[i].inv_c = l1 * v * v + l2 * u * u;
        splats[i].alpha = 0.25 + 0.55 * rand01();
        splats[i].rgb[0] = 0.1 + 0.8 * rand01();
        splats[i].rgb[1] = 0.1 + 0.8 * rand01();
        splats[i].rgb[2] = 0.1 + 0.8 * rand01();
    }

    gs2d_forward_backward_direct(splats, N, W, H, bg, target, 0.0, img, grads, NULL, NULL);

    for (i = 0; i < N; i++) {
        double *ptrs[9] = {
            &splats[i].ux, &splats[i].uy,
            &splats[i].inv_a, &splats[i].inv_b, &splats[i].inv_c,
            &splats[i].rgb[0], &splats[i].rgb[1], &splats[i].rgb[2],
            &splats[i].alpha
        };
        double ana[9] = {
            grads[i].d_ux, grads[i].d_uy,
            grads[i].d_inv_a, grads[i].d_inv_b, grads[i].d_inv_c,
            grads[i].d_rgb[0], grads[i].d_rgb[1], grads[i].d_rgb[2],
            grads[i].d_alpha
        };
        int grp[9] = {0, 0, 1, 1, 1, 2, 2, 2, 3};
        int k;
        for (k = 0; k < 9; k++) {
            double orig = *ptrs[k];
            double fp, fm, num, e;
            *ptrs[k] = orig + eps;
            fp = eval_l2_direct(splats, N, W, H, bg, target, img);
            *ptrs[k] = orig - eps;
            fm = eval_l2_direct(splats, N, W, H, bg, target, img);
            *ptrs[k] = orig;
            num = (fp - fm) / (2.0 * eps);
            e = rel_err(ana[k], num);
            if (e > g_err[grp[k]]) g_err[grp[k]] = e;
            if (e > max_err) max_err = e;
        }
    }

    if (max_rel_err_out) *max_rel_err_out = max_err;
    if (per_group_err) memcpy(per_group_err, g_err, 4 * sizeof(double));
    return (max_err < 1e-5) ? 0 : -1;
}

static void chain_rule_param(const GsParam2D *p, const GsDirect2DGrad *dg, double out_g[9]) {
    double lsx = clamp_d(p->log_sx, -0.5, 4.2);
    double lsy = clamp_d(p->log_sy, -0.5, 4.2);
    double lam1 = exp(-2.0 * lsx);
    double lam2 = exp(-2.0 * lsy);
    double u = cos(p->theta);
    double v = sin(p->theta);
    double alpha = gs_sigmoid(p->logit_alpha);
    double r0 = gs_sigmoid(p->logit_rgb[0]);
    double r1 = gs_sigmoid(p->logit_rgb[1]);
    double r2 = gs_sigmoid(p->logit_rgb[2]);

    double da_dlsx = -2.0 * lam1 * u * u;
    double db_dlsx = -2.0 * lam1 * u * v;
    double dc_dlsx = -2.0 * lam1 * v * v;

    double da_dlsy = -2.0 * lam2 * v * v;
    double db_dlsy =  2.0 * lam2 * u * v;
    double dc_dlsy = -2.0 * lam2 * u * u;

    double da_dth  = -2.0 * (lam1 - lam2) * u * v;
    double db_dth  =  (lam1 - lam2) * (u * u - v * v);
    double dc_dth  =  2.0 * (lam1 - lam2) * u * v;

    out_g[0] = dg->d_ux;
    out_g[1] = dg->d_uy;
    out_g[2] = dg->d_inv_a * da_dlsx + dg->d_inv_b * db_dlsx + dg->d_inv_c * dc_dlsx;
    out_g[3] = dg->d_inv_a * da_dlsy + dg->d_inv_b * db_dlsy + dg->d_inv_c * dc_dlsy;
    out_g[4] = dg->d_inv_a * da_dth  + dg->d_inv_b * db_dth  + dg->d_inv_c * dc_dth;
    out_g[5] = dg->d_alpha * alpha * (1.0 - alpha);
    out_g[6] = dg->d_rgb[0] * r0 * (1.0 - r0);
    out_g[7] = dg->d_rgb[1] * r1 * (1.0 - r1);
    out_g[8] = dg->d_rgb[2] * r2 * (1.0 - r2);
}

int gs2d_gradcheck_param(double *max_rel_err_out) {
    enum { W = 16, H = 16, N = 4 };
    double bg[3] = {0.08, 0.10, 0.14};
    double target[W * H * 3], img[W * H * 3];
    GsParam2D params[N];
    GsDirect2D splats[N];
    GsDirect2DGrad dgrads[N];
    double eps = 1e-6, max_err = 0.0;
    int i, k;

    opt_rng = 0xCAFEBABE12345678ULL;
    for (i = 0; i < W * H * 3; i++) target[i] = rand01();
    for (i = 0; i < N; i++) {
        params[i].ux = 3.0 + 10.0 * rand01();
        params[i].uy = 3.0 + 10.0 * rand01();
        params[i].log_sx = 0.5 + 1.0 * rand01();
        params[i].log_sy = 0.5 + 1.0 * rand01();
        params[i].theta = rand01() * M_PI;
        params[i].logit_alpha = -0.5 + 1.0 * rand01();
        params[i].logit_rgb[0] = -1.0 + 2.0 * rand01();
        params[i].logit_rgb[1] = -1.0 + 2.0 * rand01();
        params[i].logit_rgb[2] = -1.0 + 2.0 * rand01();
        gs_param_to_direct(&params[i], &splats[i]);
    }

    gs2d_forward_backward_direct(splats, N, W, H, bg, target, 0.0, img, dgrads, NULL, NULL);

    for (i = 0; i < N; i++) {
        double ana[9];
        double *ptrs[9] = {
            &params[i].ux, &params[i].uy, &params[i].log_sx, &params[i].log_sy,
            &params[i].theta, &params[i].logit_alpha,
            &params[i].logit_rgb[0], &params[i].logit_rgb[1], &params[i].logit_rgb[2]
        };
        chain_rule_param(&params[i], &dgrads[i], ana);
        for (k = 0; k < 9; k++) {
            double orig = *ptrs[k], fp, fm, num, e;
            *ptrs[k] = orig + eps;
            gs_param_to_direct(&params[i], &splats[i]);
            fp = eval_l2_direct(splats, N, W, H, bg, target, img);

            *ptrs[k] = orig - eps;
            gs_param_to_direct(&params[i], &splats[i]);
            fm = eval_l2_direct(splats, N, W, H, bg, target, img);

            *ptrs[k] = orig;
            gs_param_to_direct(&params[i], &splats[i]);
            num = (fp - fm) / (2.0 * eps);
            e = rel_err(ana[k], num);
            if (e > max_err) max_err = e;
        }
    }

    if (max_rel_err_out) *max_rel_err_out = max_err;
    return (max_err < 1e-5) ? 0 : -1;
}

/* Crisp multi-shape / multi-color 2D target image for optimization benchmark */
void gs_generate_target_image(double *img_rgb, int width, int height) {
    int y, x;
    for (y = 0; y < height; y++) {
        double ny = ((double)y + 0.5) / (double)height;
        for (x = 0; x < width; x++) {
            double nx = ((double)x + 0.5) / (double)width;
            /* Deep twilight gradient sky background */
            double r = 0.06 + 0.14 * (1.0 - ny) + 0.08 * nx;
            double g = 0.09 + 0.10 * (1.0 - ny);
            double b = 0.22 + 0.28 * (1.0 - ny);

            /* 1. Warm glowing sun disc (upper-left) */
            {
                double dx = nx - 0.28, dy = ny - 0.28;
                double d = sqrt(dx * dx + dy * dy);
                if (d < 0.15) {
                    double t = 1.0 - d / 0.15;
                    r = 0.98; g = 0.78 + 0.18 * t; b = 0.22 + 0.35 * t;
                } else if (d < 0.26) {
                    double h = exp(-((d - 0.15) * (d - 0.15)) / 0.004);
                    r += 0.45 * h; g += 0.22 * h; b += 0.05 * h;
                }
            }

            /* 2. Emerald-cyan rotated rounded diamond (center-right) */
            {
                double dx = nx - 0.68, dy = ny - 0.34;
                double rx =  0.7071 * dx + 0.7071 * dy;
                double ry = -0.7071 * dx + 0.7071 * dy;
                if (fabs(rx) < 0.12 && fabs(ry) < 0.12) {
                    r = 0.08 + 0.25 * (rx + 0.12) / 0.24;
                    g = 0.86 - 0.18 * (ry + 0.12) / 0.24;
                    b = 0.72 + 0.22 * (ry + 0.12) / 0.24;
                }
            }

            /* 3. Magenta concentric ring (lower-left) */
            {
                double dx = nx - 0.32, dy = ny - 0.72;
                double d = sqrt(dx * dx + dy * dy);
                if (fabs(d - 0.14) < 0.032) {
                    r = 0.94; g = 0.20; b = 0.64;
                } else if (d < 0.065) {
                    r = 0.98; g = 0.92; b = 0.96;
                }
            }

            /* 4. Vivid coral-orange mountain triangle (lower-right) */
            {
                double base_y = 0.88;
                double apex_x = 0.72, apex_y = 0.56;
                if (ny >= apex_y && ny <= base_y) {
                    double half_w = 0.20 * (ny - apex_y) / (base_y - apex_y);
                    if (fabs(nx - apex_x) <= half_w) {
                        double shade = (nx - (apex_x - half_w)) / (2.0 * half_w + 1e-9);
                        r = 0.96 - 0.18 * shade;
                        g = 0.38 + 0.24 * (1.0 - shade);
                        b = 0.16 + 0.12 * shade;
                    }
                }
            }

            /* 5. Crisp gold horizontal accent bar near bottom */
            if (ny > 0.90 && ny < 0.94 && nx > 0.14 && nx < 0.86) {
                r = 0.96; g = 0.82; b = 0.18;
            }

            img_rgb[(y * width + x) * 3 + 0] = clamp_d(r, 0.0, 1.0);
            img_rgb[(y * width + x) * 3 + 1] = clamp_d(g, 0.0, 1.0);
            img_rgb[(y * width + x) * 3 + 2] = clamp_d(b, 0.0, 1.0);
        }
    }
}

int gs2d_optimize(const double *target_rgb, int width, int height,
                  int init_count, int total_steps, const GsOptConfig *cfg,
                  const char *out_dir, GsOptMetrics *history_out) {
    int cap = cfg->max_gaussians > init_count ? cfg->max_gaussians : init_count;
    GsParam2D *params = (GsParam2D *)calloc((size_t)cap, sizeof(GsParam2D));
    GsAdamSlot *adam  = (GsAdamSlot *)calloc((size_t)cap, sizeof(GsAdamSlot));
    GsDirect2D *splats = (GsDirect2D *)malloc((size_t)cap * sizeof(GsDirect2D));
    GsDirect2DGrad *dgrads = (GsDirect2DGrad *)malloc((size_t)cap * sizeof(GsDirect2DGrad));
    double *pos_grad_acc = (double *)calloc((size_t)cap, sizeof(double));
    double *img = (double *)malloc((size_t)(width * height * 3) * sizeof(double));
    double bg[3] = {0.06, 0.09, 0.20};
    int count = init_count;
    int step, i;
    double t_start = wall_ms();
    char path_buf[512];

    if (!params || !adam || !splats || !dgrads || !pos_grad_acc || !img) {
        free(params); free(adam); free(splats); free(dgrads); free(pos_grad_acc); free(img);
        return -1;
    }

    opt_rng = 0x2026F305C99ULL;
    for (i = 0; i < count; i++) {
        params[i].ux = rand01() * (double)width;
        params[i].uy = rand01() * (double)height;
        params[i].log_sx = log(3.5 + 5.5 * rand01());
        params[i].log_sy = log(3.5 + 5.5 * rand01());
        params[i].theta = rand01() * M_PI;
        params[i].logit_alpha = -0.2 + 0.6 * rand01();
        params[i].logit_rgb[0] = -1.2 + 2.4 * rand01();
        params[i].logit_rgb[1] = -1.2 + 2.4 * rand01();
        params[i].logit_rgb[2] = -1.2 + 2.4 * rand01();
    }

    if (out_dir) {
        snprintf(path_buf, sizeof(path_buf), "%s/target.ppm", out_dir);
        gs_write_ppm(path_buf, target_rgb, width, height);
    }

    for (step = 0; step <= total_steps; step++) {
        double l2 = 0.0, l1 = 0.0, psnr;
        double bc1 = 1.0 - pow(cfg->beta1, (double)(step + 1));
        double bc2 = 1.0 - pow(cfg->beta2, (double)(step + 1));
        double lrs[9] = {
            cfg->lr_pos, cfg->lr_pos,
            cfg->lr_scale, cfg->lr_scale,
            cfg->lr_rot, cfg->lr_alpha,
            cfg->lr_rgb, cfg->lr_rgb, cfg->lr_rgb
        };

        for (i = 0; i < count; i++) {
            gs_param_to_direct(&params[i], &splats[i]);
        }

        gs2d_forward_backward_direct(splats, count, width, height, bg, target_rgb,
                                     0.2, img, dgrads, &l2, &l1);
        psnr = -10.0 * log10(l2 > 1e-12 ? l2 : 1e-12);

        if (history_out) {
            history_out[step].step = step;
            history_out[step].loss_l2 = l2;
            history_out[step].loss_l1 = l1;
            history_out[step].psnr_db = psnr;
            history_out[step].num_gaussians = count;
            history_out[step].elapsed_ms = wall_ms() - t_start;
        }

        if (out_dir) {
            if (step == 0 || step == 50 || step == 200 || step == total_steps) {
                if (step == total_steps) {
                    snprintf(path_buf, sizeof(path_buf), "%s/step_final.ppm", out_dir);
                } else {
                    snprintf(path_buf, sizeof(path_buf), "%s/step_%03d.ppm", out_dir, step);
                }
                gs_write_ppm(path_buf, img, width, height);
            }
        }

        if (step == total_steps) break;

        /* Cosine LR decay for fine convergence in final third */
        {
            double decay = 0.25 + 0.75 * 0.5 * (1.0 + cos(M_PI * (double)step / (double)total_steps));
            int k;
            for (k = 0; k < 9; k++) lrs[k] *= decay;
        }

        /* Adam parameter update */
        for (i = 0; i < count; i++) {
            double g[9];
            double *p_arr[9] = {
                &params[i].ux, &params[i].uy, &params[i].log_sx, &params[i].log_sy,
                &params[i].theta, &params[i].logit_alpha,
                &params[i].logit_rgb[0], &params[i].logit_rgb[1], &params[i].logit_rgb[2]
            };
            int k;
            chain_rule_param(&params[i], &dgrads[i], g);
            pos_grad_acc[i] += sqrt(g[0] * g[0] + g[1] * g[1]);

            for (k = 0; k < 9; k++) {
                double m_hat, v_hat;
                adam[i].m[k] = cfg->beta1 * adam[i].m[k] + (1.0 - cfg->beta1) * g[k];
                adam[i].v[k] = cfg->beta2 * adam[i].v[k] + (1.0 - cfg->beta2) * g[k] * g[k];
                m_hat = adam[i].m[k] / bc1;
                v_hat = adam[i].v[k] / bc2;
                *p_arr[k] -= lrs[k] * m_hat / (sqrt(v_hat) + cfg->eps);
            }

            params[i].ux = clamp_d(params[i].ux, -2.0, (double)width + 2.0);
            params[i].uy = clamp_d(params[i].uy, -2.0, (double)height + 2.0);
            params[i].log_sx = clamp_d(params[i].log_sx, -0.4, 3.8);
            params[i].log_sy = clamp_d(params[i].log_sy, -0.4, 3.8);
            params[i].logit_alpha = clamp_d(params[i].logit_alpha, -5.0, 5.0);
        }

        /* Adaptive Gaussian Splitting / Cloning Densification */
        if (cfg->densify_every > 0 && step > 0 && step <= cfg->densify_until &&
            (step % cfg->densify_every) == 0 && count < cap) {
            int cur_n = count;
            for (i = 0; i < cur_n && count < cap; i++) {
                double avg_g = pos_grad_acc[i] / (double)cfg->densify_every;
                if (avg_g > cfg->grad_thresh) {
                    double sx = exp(params[i].log_sx);
                    double sy = exp(params[i].log_sy);
                    double max_s = sx > sy ? sx : sy;
                    GsParam2D child = params[i];

                    if (max_s > cfg->split_scale_thresh) {
                        /* Split large under-resolved Gaussian into two smaller Gaussians */
                        double dx = 0.5 * sx * cos(params[i].theta);
                        double dy = 0.5 * sx * sin(params[i].theta);
                        params[i].log_sx -= log(1.5);
                        params[i].log_sy -= log(1.5);
                        child.log_sx = params[i].log_sx;
                        child.log_sy = params[i].log_sy;
                        params[i].ux += dx;
                        params[i].uy += dy;
                        child.ux -= dx;
                        child.uy -= dy;
                    } else {
                        /* Clone small high-gradient Gaussian with slight jitter */
                        child.ux += (rand01() - 0.5) * 1.5;
                        child.uy += (rand01() - 0.5) * 1.5;
                    }
                    params[count] = child;
                    memset(&adam[count], 0, sizeof(GsAdamSlot));
                    pos_grad_acc[count] = 0.0;
                    count++;
                }
            }
            memset(pos_grad_acc, 0, (size_t)count * sizeof(double));
        }
    }

    free(params);
    free(adam);
    free(splats);
    free(dgrads);
    free(pos_grad_acc);
    free(img);
    return 0;
}
