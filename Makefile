UNAME_S := $(shell uname -s)

EXTRA_SRCS := $(wildcard src/pipe_res_strain.c)
EXTRA_HDRS := $(wildcard src/pipe_res_strain.h)
CORE_SRCS := src/pipe_rump_core.c $(EXTRA_SRCS)
CORE_HDRS := src/pipe_rump_core.h $(EXTRA_HDRS)

ifeq ($(UNAME_S),Darwin)
  ifeq ($(origin CC),default)
    CC := /opt/homebrew/opt/gcc/bin/gcc-16
  endif
  OPENBLAS_PREFIX ?= /opt/homebrew/opt/openblas
  CFLAGS_ARCH := -std=c99 -O2 -fopenmp -frounding-math -ffp-contract=off -fno-fast-math -fno-associative-math -fno-reciprocal-math -fPIC -Wall -Wextra -I$(OPENBLAS_PREFIX)/include -DHAVE_LAPACKE=1
  CFLAGS_FMA_MUT := -std=c99 -O2 -fopenmp -ffp-contract=fast -fPIC -Wall -Wextra -I$(OPENBLAS_PREFIX)/include -DHAVE_LAPACKE=1 -DMUTANT_FMA_INJECT
  CFLAGS_SHIM := -std=c99 -O2 -fPIC -Wall -Wextra
  LDFLAGS := -shared -L$(OPENBLAS_PREFIX)/lib -Wl,-rpath,$(OPENBLAS_PREFIX)/lib -lopenblas -lm -fopenmp
  LDFLAGS_SHIM := -shared
  OBJDUMP ?= objdump
else
  ifeq ($(origin CC),default)
    CC := gcc
  endif
  LAPACKE_INC := $(if $(wildcard /usr/include/lapacke/lapacke.h),-I/usr/include/lapacke,)
  HAS_LAPACKE_IN_OPENBLAS := $(shell printf 'int LAPACKE_dpotrf(int,char,int,double*,int);\nvoid *p=(void*)&LAPACKE_dpotrf;\nint main(void){return p==0;}\n' | $(CC) -x c - -lopenblas -o /dev/null 2>/dev/null && echo 1 || echo 0)
  ifeq ($(HAS_LAPACKE_IN_OPENBLAS),1)
    LAPACK_CFLAGS := -DHAVE_LAPACKE=1 $(LAPACKE_INC)
    LAPACK_LDFLAGS :=
  else
    HAS_LIBLAPACKE := $(shell printf 'int LAPACKE_dpotrf(int,char,int,double*,int);\nvoid *p=(void*)&LAPACKE_dpotrf;\nint main(void){return p==0;}\n' | $(CC) -x c - -llapacke -lopenblas -o /dev/null 2>/dev/null && echo 1 || echo 0)
    ifeq ($(HAS_LIBLAPACKE),1)
      LAPACK_CFLAGS := -DHAVE_LAPACKE=1 $(LAPACKE_INC)
      LAPACK_LDFLAGS := -llapacke
    else
      LAPACK_CFLAGS := -DHAVE_LAPACKE=0
      LAPACK_LDFLAGS :=
    endif
  endif
  CFLAGS_ARCH := -std=c99 -O2 -fopenmp -frounding-math -ffp-contract=off -mno-fma -fno-fast-math -fno-associative-math -fno-reciprocal-math -fPIC -Wall -Wextra $(LAPACK_CFLAGS)
  CFLAGS_FMA_MUT := -std=c99 -O2 -fopenmp -mfma -ffp-contract=fast -fPIC -Wall -Wextra $(LAPACK_CFLAGS) -DMUTANT_FMA_INJECT
  CFLAGS_SHIM := -std=c99 -O2 -fPIC -Wall -Wextra
  LDFLAGS := -shared -Wl,--no-undefined $(LAPACK_LDFLAGS) -lopenblas -lm -fopenmp
  LDFLAGS_SHIM := -shared
  OBJDUMP ?= objdump
endif

TARGETS := \
	build/libpipe_rump_core.so \
	build/libpipe_rump_core_mut_ro.so \
	build/libpipe_rump_core_mut_env.so \
	build/libpipe_rump_core_mut_fma.so \
	build/libpipe_rump_core_mut_halfgamma.so \
	build/libpipe_rump_core_mut_omp_round.so \
	build/libpipe_rump_core_mut_abs_dgemm_ftz.so \
	build/libpipe_rump_core_mut_abs_dsyrk_ftz.so \
	build/libpipe_ftz_shim.so

.PHONY: all clean

all: $(TARGETS)

build:
	mkdir -p build

build/libpipe_rump_core.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_ro.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_ROUNDING_ONLY $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_env.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_ENVELOPE_SIGN $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_fma.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_FMA_MUT) $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_halfgamma.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_HALF_GAMMA $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_omp_round.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_OMP_WORKER_SKIP_ROUND $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_abs_dgemm_ftz.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_ABS_DGEMM_FTZ $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_rump_core_mut_abs_dsyrk_ftz.so: $(CORE_SRCS) $(CORE_HDRS) | build
	$(CC) $(CFLAGS_ARCH) -DMUTANT_ABS_DSYRK_FTZ $(CORE_SRCS) -o $@ $(LDFLAGS)

build/libpipe_ftz_shim.so: src/pipe_ftz_shim.c | build
	$(CC) $(CFLAGS_SHIM) src/pipe_ftz_shim.c -o $@ $(LDFLAGS_SHIM)

clean:
	rm -rf build/*.so
