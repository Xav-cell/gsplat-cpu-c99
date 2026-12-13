#include "gsplat.h"

#include <stdio.h>
#include <stdlib.h>

static uint8_t to_u8(double v) {
    if (v <= 0.0) return 0U;
    if (v >= 1.0) return 255U;
    return (uint8_t)(v * 255.0 + 0.5);
}

int gs_write_ppm(const char *path, const double *img_rgb, int width, int height) {
    FILE *fp = fopen(path, "wb");
    uint8_t *row;
    int y, x;
    if (!fp) return -1;

    fprintf(fp, "P6\n%d %d\n255\n", width, height);
    row = (uint8_t *)malloc((size_t)width * 3U);
    if (!row) {
        fclose(fp);
        return -1;
    }

    for (y = 0; y < height; y++) {
        for (x = 0; x < width; x++) {
            size_t idx = (size_t)(y * width + x) * 3U;
            row[x * 3 + 0] = to_u8(img_rgb[idx + 0]);
            row[x * 3 + 1] = to_u8(img_rgb[idx + 1]);
            row[x * 3 + 2] = to_u8(img_rgb[idx + 2]);
        }
        if (fwrite(row, 1, (size_t)width * 3U, fp) != (size_t)width * 3U) {
            free(row);
            fclose(fp);
            return -1;
        }
    }

    free(row);
    fclose(fp);
    return 0;
}
