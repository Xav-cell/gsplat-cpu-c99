#include "gsplat.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int suites_passed = 0;
static int suites_failed = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__); \
        return -1; \
    } \
} while (0)

static int test_ewa_projection(void) {
    GsCamera cam;
    GsGaussian3D g;
    GsSplat2D sp;
    double eye[3] = {0.0, 1.0, 5.0};
    double target[3] = {0.0, 0.0, 0.0};
    double up[3] = {0.0, 1.0, 0.0};
    double cov[6], det_inv;

    gs_camera_init(&cam, eye, target, up, 50.0, 320, 240);
    g.pos[0] = 0.2; g.pos[1] = -0.1; g.pos[2] = 0.3;
    g.scale[0] = 0.25; g.scale[1] = 0.12; g.scale[2] = 0.08;
    g.quat[0] = 0.85; g.quat[1] = 0.2; g.quat[2] = 0.35; g.quat[3] = 0.34;
    g.opacity = 0.75;
    g.rgb[0] = 0.9; g.rgb[1] = 0.4; g.rgb[2] = 0.2;

    gs_cov3d_from_scale_quat(g.scale, g.quat, cov);
    CHECK(cov[0] > 0.0 && cov[3] > 0.0 && cov[5] > 0.0, "3D cov diagonal positive");
    CHECK(gs_project_3d_to_2d(&g, &cam, &sp) == 1, "Visible Gaussian projects");
    det_inv = sp.inv_a * sp.inv_c - sp.inv_b * sp.inv_b;
    CHECK(sp.inv_a > 0.0 && sp.inv_c > 0.0 && det_inv > 0.0, "2D inv cov SPD");
    CHECK(sp.depth > 0.0 && sp.radius >= 1.0, "Valid depth and radius");

    /* Behind camera should be culled */
    g.pos[2] = 8.0;
    CHECK(gs_project_3d_to_2d(&g, &cam, &sp) == 0, "Behind-camera culling");
    return 0;
}

static int test_gradcheck_direct(void) {
    double max_err = 1.0, grp[4] = {1.0, 1.0, 1.0, 1.0};
    int rc = gs2d_gradcheck_direct(&max_err, grp);
    CHECK(rc == 0, "Direct analytical gradients match finite differences < 1e-5");
    CHECK(max_err < 1e-5, "Direct max rel error < 1e-5");
    CHECK(grp[0] < 1e-5 && grp[1] < 1e-5 && grp[2] < 1e-5 && grp[3] < 1e-5,
          "All 4 parameter groups < 1e-5");
    return 0;
}

static int test_gradcheck_param(void) {
    double max_err = 1.0;
    int rc = gs2d_gradcheck_param(&max_err);
    CHECK(rc == 0, "Chain-rule param gradients match finite differences < 1e-5");
    CHECK(max_err < 1e-5, "Param max rel error < 1e-5");
    return 0;
}

static int test_mini_optimization(void) {
    int W = 32, H = 32, steps = 60;
    double *target = (double *)malloc((size_t)(W * H * 3) * sizeof(double));
    GsOptMetrics *hist = (GsOptMetrics *)calloc((size_t)(steps + 1), sizeof(GsOptMetrics));
    GsOptConfig cfg;
    int rc;

    CHECK(target != NULL && hist != NULL, "Alloc mini optimization");
    gs_generate_target_image(target, W, H);
    cfg.lr_pos = 0.6;
    cfg.lr_scale = 0.08;
    cfg.lr_rot = 0.06;
    cfg.lr_alpha = 0.10;
    cfg.lr_rgb = 0.12;
    cfg.beta1 = 0.9;
    cfg.beta2 = 0.999;
    cfg.eps = 1e-8;
    cfg.densify_every = 20;
    cfg.densify_until = 40;
    cfg.max_gaussians = 96;
    cfg.grad_thresh = 1.0e-4;
    cfg.split_scale_thresh = 3.0;

    rc = gs2d_optimize(target, W, H, 48, steps, &cfg, NULL, hist);
    CHECK(rc == 0, "Mini optimization completes");
    CHECK(hist[steps].loss_l2 < hist[0].loss_l2 * 0.5, "L2 loss drops by >50%");
    CHECK(hist[steps].psnr_db > hist[0].psnr_db + 3.0, "PSNR improves by >3 dB");
    CHECK(hist[steps].num_gaussians >= hist[0].num_gaussians, "Densification preserves/grows count");

    free(target);
    free(hist);
    return 0;
}

static int test_render3d_bounds(void) {
    GsGaussian3D *scene = NULL;
    int count = 0, vis = 0, i;
    int W = 64, H = 48;
    double *img = (double *)malloc((size_t)(W * H * 3) * sizeof(double));
    GsCamera cam;
    double eye[3] = {5.0, 1.5, 2.0};
    double target[3] = {0.0, 0.0, 0.0};
    double up[3] = {0.0, 1.0, 0.0};
    double bg[3] = {0.02, 0.03, 0.07};

    CHECK(img != NULL, "Alloc 3D test image");
    CHECK(gs_generate_3d_scene(&scene, &count) == 0, "Generate 3D scene");
    CHECK(count >= 2000, "Scene has >= 2000 3D Gaussians");
    gs_camera_init(&cam, eye, target, up, 48.0, W, H);
    CHECK(gs_render_3d(scene, count, &cam, bg, img, &vis) == 0, "Render 3D succeeds");
    CHECK(vis > 1500, "Majority of 3D Gaussians visible");

    for (i = 0; i < W * H * 3; i++) {
        CHECK(isfinite(img[i]) && img[i] >= 0.0 && img[i] <= 1.0001, "Pixel in [0,1]");
    }

    free(scene);
    free(img);
    return 0;
}

int main(void) {
    struct { const char *name; int (*fn)(void); } suites[] = {
        {"ewa_projection",    test_ewa_projection},
        {"gradcheck_direct",  test_gradcheck_direct},
        {"gradcheck_param",   test_gradcheck_param},
        {"mini_optimization", test_mini_optimization},
        {"render3d_bounds",   test_render3d_bounds}
    };
    size_t i;
    for (i = 0; i < sizeof(suites) / sizeof(suites[0]); i++) {
        if (suites[i].fn() == 0) {
            suites_passed++;
        } else {
            fprintf(stderr, "Suite failed: %s\n", suites[i].name);
            suites_failed++;
        }
    }
    printf("GSPLAT_TEST_SUITES_PASSED=%d GSPLAT_TEST_SUITES_FAILED=%d\n",
           suites_passed, suites_failed);
    return suites_failed == 0 ? 0 : 1;
}
