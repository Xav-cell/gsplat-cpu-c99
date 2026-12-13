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

static double wall_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "gradcheck") == 0) {
        double max_direct = 0.0, max_param = 0.0;
        double grp[4] = {0.0, 0.0, 0.0, 0.0};
        int r1 = gs2d_gradcheck_direct(&max_direct, grp);
        int r2 = gs2d_gradcheck_param(&max_param);
        printf("GRADCHECK_DIRECT|%s|max=%.3e|mu=%.3e|inv_cov=%.3e|rgb=%.3e|alpha=%.3e\n",
               r1 == 0 ? "PASS" : "FAIL", max_direct, grp[0], grp[1], grp[2], grp[3]);
        printf("GRADCHECK_PARAM|%s|max=%.3e\n",
               r2 == 0 ? "PASS" : "FAIL", max_param);
        return (r1 == 0 && r2 == 0) ? 0 : 1;
    }

    if (argc >= 3 && strcmp(argv[1], "fit") == 0) {
        const char *out_dir = argv[2];
        int W = 128, H = 128;
        int init_n = 180;
        int total_steps = 450;
        double *target = (double *)malloc((size_t)(W * H * 3) * sizeof(double));
        GsOptMetrics *hist = (GsOptMetrics *)calloc((size_t)(total_steps + 1), sizeof(GsOptMetrics));
        GsOptConfig cfg;
        char csv_path[512];
        FILE *fp;
        int s;

        if (!target || !hist) {
            free(target); free(hist);
            return 1;
        }

        cfg.lr_pos = 0.85;
        cfg.lr_scale = 0.07;
        cfg.lr_rot = 0.06;
        cfg.lr_alpha = 0.09;
        cfg.lr_rgb = 0.11;
        cfg.beta1 = 0.9;
        cfg.beta2 = 0.999;
        cfg.eps = 1e-8;
        cfg.densify_every = 75;
        cfg.densify_until = 300;
        cfg.max_gaussians = 480;
        cfg.grad_thresh = 6.0e-6;
        cfg.split_scale_thresh = 4.2;

        gs_generate_target_image(target, W, H);
        if (gs2d_optimize(target, W, H, init_n, total_steps, &cfg, out_dir, hist) != 0) {
            fprintf(stderr, "Optimization failed\n");
            free(target); free(hist);
            return 1;
        }

        snprintf(csv_path, sizeof(csv_path), "%s/loss_history.csv", out_dir);
        fp = fopen(csv_path, "w");
        if (fp) {
            fprintf(fp, "step,loss_l2,loss_l1,psnr_db,num_gaussians,elapsed_ms\n");
            for (s = 0; s <= total_steps; s++) {
                fprintf(fp, "%d,%.8f,%.8f,%.4f,%d,%.2f\n",
                        hist[s].step, hist[s].loss_l2, hist[s].loss_l1,
                        hist[s].psnr_db, hist[s].num_gaussians, hist[s].elapsed_ms);
            }
            fclose(fp);
        }

        printf("FIT_SUMMARY|W=%d|H=%d|steps=%d|init_n=%d|final_n=%d|psnr0=%.2f|psnr50=%.2f|psnr200=%.2f|psnr_final=%.2f|l2_final=%.6f|l1_final=%.6f|ms=%.1f\n",
               W, H, total_steps, hist[0].num_gaussians, hist[total_steps].num_gaussians,
               hist[0].psnr_db, hist[50].psnr_db, hist[200].psnr_db, hist[total_steps].psnr_db,
               hist[total_steps].loss_l2, hist[total_steps].loss_l1, hist[total_steps].elapsed_ms);

        free(target);
        free(hist);
        return 0;
    }

    if (argc >= 3 && strcmp(argv[1], "render3d") == 0) {
        const char *out_dir = argv[2];
        int W = 320, H = 240;
        GsGaussian3D *scene = NULL;
        int n_gauss = 0;
        double *img = (double *)malloc((size_t)(W * H * 3) * sizeof(double));
        double target[3] = {0.0, -0.15, 0.0};
        double up[3] = {0.0, 1.0, 0.0};
        double bg[3] = {0.02, 0.03, 0.07};
        double angles_deg[3] = {20.0, 135.0, 255.0};
        double elev[3] = {1.55, 2.35, 1.15};
        double radius = 5.4;
        int v, vis = 0;
        double t0, t1, ms_per_frame, fps, splats_per_sec;
        int bench_frames = 12;

        if (!img || gs_generate_3d_scene(&scene, &n_gauss) != 0) {
            free(img); free(scene);
            return 1;
        }

        /* Render 3 turntable viewpoints */
        for (v = 0; v < 3; v++) {
            GsCamera cam;
            double ang = angles_deg[v] * M_PI / 180.0;
            double eye[3] = {radius * cos(ang), elev[v], radius * sin(ang)};
            char path[512];
            gs_camera_init(&cam, eye, target, up, 48.0, W, H);
            gs_render_3d(scene, n_gauss, &cam, bg, img, &vis);
            snprintf(path, sizeof(path), "%s/view_%d.ppm", out_dir, v);
            gs_write_ppm(path, img, W, H);
        }

        /* Multi-frame turntable benchmark */
        t0 = wall_sec();
        for (v = 0; v < bench_frames; v++) {
            GsCamera cam;
            double ang = (2.0 * M_PI * (double)v) / (double)bench_frames;
            double eye[3] = {radius * cos(ang), 1.65, radius * sin(ang)};
            gs_camera_init(&cam, eye, target, up, 48.0, W, H);
            gs_render_3d(scene, n_gauss, &cam, bg, img, &vis);
        }
        t1 = wall_sec();

        ms_per_frame = 1000.0 * (t1 - t0) / (double)bench_frames;
        fps = (double)bench_frames / (t1 - t0);
        splats_per_sec = ((double)n_gauss * (double)bench_frames) / (t1 - t0);

        printf("RENDER3D|W=%d|H=%d|gaussians=%d|visible=%d|frames=%d|ms_per_frame=%.2f|fps=%.2f|splats_per_sec=%.0f\n",
               W, H, n_gauss, vis, bench_frames, ms_per_frame, fps, splats_per_sec);

        free(scene);
        free(img);
        return 0;
    }

    fprintf(stderr, "Usage:\n  gsplat gradcheck\n  gsplat fit <out_dir>\n  gsplat render3d <out_dir>\n");
    return 1;
}
