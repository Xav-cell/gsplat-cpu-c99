CC      := gcc
CFLAGS  := -O3 -std=c99 -Wall -Wextra -Werror -Iinclude
SANFLAGS:= -O1 -g -std=c99 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
LDFLAGS := -lm

LIB_SRCS := src/gs_math.c \
            src/gs_render3d.c \
            src/gs_diff2d.c \
            src/gs_io.c

.PHONY: all test test-san run clean

all: gsplat

gsplat: $(LIB_SRCS) src/main.c include/gsplat.h
	$(CC) $(CFLAGS) $(LIB_SRCS) src/main.c -o gsplat $(LDFLAGS)

test_gsplat: $(LIB_SRCS) tests/test_gsplat.c include/gsplat.h
	$(CC) $(CFLAGS) $(LIB_SRCS) tests/test_gsplat.c -o test_gsplat $(LDFLAGS)

test_gsplat_san: $(LIB_SRCS) tests/test_gsplat.c include/gsplat.h
	$(CC) $(SANFLAGS) $(LIB_SRCS) tests/test_gsplat.c -o test_gsplat_san $(LDFLAGS)

test: test_gsplat
	./test_gsplat

test-san: test_gsplat_san
	./test_gsplat_san

run: gsplat
	mkdir -p results
	./gsplat gradcheck
	./gsplat fit results
	./gsplat render3d results
	python3 scripts/make_gallery.py

clean:
	rm -f gsplat test_gsplat test_gsplat_san
