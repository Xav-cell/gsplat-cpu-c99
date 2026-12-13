#ifndef GSPLAT_H
#define GSPLAT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    double x, y, z;
} GsVec3;

typedef struct {
    double m[9]; /* row-major 3x3 */
} GsMat3;

typedef struct {
    double eye[3];
    double target[3];
    double up[3];
    double fx, fy;
    double cx, cy;
    int width, height;
    /* Derived view matrix: p_cam = W * p_world + t */
    double W[9];
    double t[3];
} GsCamera;

/* 3D Gaussian primitive for EWA perspective splatting */
typedef struct {
    double pos[3];
    double scale[3];
    double quat[4]; /* (w, x, y, z) */
    double opacity; /* (0, 1) */
    double rgb[3];  /* [0, 1] */
} GsGaussian3D;

/* Projected screen-space 2D splat */
typedef struct {
    double ux, uy;
    double inv_a, inv_b, inv_c; /* Sigma_2D^{-1} = [[a, b], [b, c]] */
    double depth;
    double alpha;
    double rgb[3];
    double radius;
    int min_x, max_x, min_y, max_y;
} GsSplat2D;

/* Direct 2D splat parameterization for exact analytical gradient checks */
typedef struct {
    double ux, uy;
    double inv_a, inv_b, inv_c;
    double alpha;
    double rgb[3];
} GsDirect2D;

typedef struct {
    double d_ux, d_uy;
    double d_inv_a, d_inv_b, d_inv_c;
    double d_alpha;
    double d_rgb[3];
} GsDirect2DGrad;

/* Unconstrained 2D Gaussian parameterization for Adam optimization */
typedef struct {
    double ux, uy;
    double log_sx, log_sy;
    double theta;
    double logit_alpha;
    double logit_rgb[3];
} GsParam2D;

typedef struct {
    double m[9];
    double v[9];
} GsAdamSlot;

typedef struct {
    double lr_pos;
    double lr_scale;
    double lr_rot;
    double lr_alpha;
    double lr_rgb;
    double beta1;
    double beta2;
    double eps;
    int densify_every;
    int densify_until;
    int max_gaussians;
    double grad_thresh;
    double split_scale_thresh;
} GsOptConfig;

typedef struct {
    int step;
    double loss_l2;
    double loss_l1;
    double psnr_db;
    int num_gaussians;
    double elapsed_ms;
} GsOptMetrics;

/* Math & EWA projection (src/gs_math.c) */
void gs_camera_init(GsCamera *cam, const double eye[3], const double target[3],
                    const double up[3], double fov_y_deg, int width, int height);
void gs_quat_to_mat3(const double q[4], GsMat3 *R);
void gs_cov3d_from_scale_quat(const double scale[3], const double q[4], double cov3d[6]);
int  gs_project_3d_to_2d(const GsGaussian3D *g, const GsCamera *cam, GsSplat2D *out);

/* 3D EWA Renderer & Procedural 3D Cloud (src/gs_render3d.c) */
int  gs_generate_3d_scene(GsGaussian3D **out_gaussians, int *out_count);
int  gs_render_3d(const GsGaussian3D *gaussians, int count, const GsCamera *cam,
                  const double bg[3], double *img_rgb, int *visible_out);

/* Differentiable 2D Forward/Backward, Adam & Densification (src/gs_diff2d.c) */
double gs_sigmoid(double x);
void   gs_param_to_direct(const GsParam2D *p, GsDirect2D *d);
void   gs_generate_target_image(double *img_rgb, int width, int height);

void   gs2d_forward_direct(const GsDirect2D *splats, int count, int width, int height,
                           const double bg[3], double *out_rgb);
double gs2d_forward_backward_direct(const GsDirect2D *splats, int count,
                                    int width, int height, const double bg[3],
                                    const double *target_rgb, double l1_weight,
                                    double *out_rgb, GsDirect2DGrad *grads,
                                    double *out_l2, double *out_l1);

int    gs2d_gradcheck_direct(double *max_rel_err_out, double per_group_err[4]);
int    gs2d_gradcheck_param(double *max_rel_err_out);

int    gs2d_optimize(const double *target_rgb, int width, int height,
                     int init_count, int total_steps, const GsOptConfig *cfg,
                     const char *out_dir, GsOptMetrics *history_out);

/* Image I/O (src/gs_io.c) */
int    gs_write_ppm(const char *path, const double *img_rgb, int width, int height);

#ifdef __cplusplus
}
#endif

#endif /* GSPLAT_H */
