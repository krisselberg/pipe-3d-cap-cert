/*
 * Test-only shared library for toggling hardware FTZ/DAZ (x86_64 MXCSR)
 * or FZ (aarch64 FPCR) in Gate G0 negative-control tests.
 * NEVER linked into libpipe_rump_core.so.
 */
#include <stdint.h>

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

uint64_t pipe_test_set_ftz_daz(int enable) {
#if defined(__x86_64__) || defined(_M_X64)
    unsigned int prev = _mm_getcsr();
    unsigned int nxt = enable ? (prev | 0x8040u) : (prev & ~0x8040u);
    _mm_setcsr(nxt);
    return (uint64_t)prev;
#elif defined(__aarch64__)
    uint64_t prev = 0ULL;
    __asm__ volatile("mrs %0, fpcr" : "=r"(prev));
    uint64_t nxt = enable ? (prev | (1ULL << 24)) : (prev & ~(1ULL << 24));
    __asm__ volatile("msr fpcr, %0\n\tisb" : : "r"(nxt) : "memory");
    return prev;
#else
    (void)enable;
    return 0ULL;
#endif
}

void pipe_test_restore_fp_state(uint64_t prev_state) {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr((unsigned int)prev_state);
#elif defined(__aarch64__)
    __asm__ volatile("msr fpcr, %0\n\tisb" : : "r"(prev_state) : "memory");
#else
    (void)prev_state;
#endif
}
