#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <sys/time.h>
#include <ucontext.h>

// Sample the interrupted instruction, without allocating or resolving symbols in the signal handler.
#define SLOTS 65536
_Static_assert(ATOMIC_LONG_LOCK_FREE == 2, "sampling requires lock-free counters");
static _Atomic unsigned long pcs[SLOTS], hits[SLOTS], missed;
static volatile sig_atomic_t active;

static void sample(int sig, siginfo_t *info, void *context) {
    if (!active) return;
    ucontext_t *u = context;
#if defined(__aarch64__)
    unsigned long pc = u->uc_mcontext.pc;
#elif defined(__x86_64__)
    unsigned long pc = u->uc_mcontext.gregs[REG_RIP];
#else
#error Unsupported sampling architecture
#endif
    if (!pc) return;
    unsigned slot = ((pc >> 2) ^ (pc >> 16)) % SLOTS;
    for (unsigned n = 0; n < 16; ++n, slot = (slot + 1) % SLOTS) {
        unsigned long empty = 0;
        if (atomic_compare_exchange_strong(&pcs[slot], &empty, pc) || empty == pc) {
            atomic_fetch_add(&hits[slot], 1);
            return;
        }
    }
    atomic_fetch_add(&missed, 1);
}

int start_cpu_samples(void) {
    struct sigaction old, action = {0};
    struct itimerval timer;
    if (sigaction(SIGPROF, NULL, &old) || old.sa_handler != SIG_DFL ||
        getitimer(ITIMER_PROF, &timer) || timer.it_value.tv_sec || timer.it_value.tv_usec) return -1;
    sigemptyset(&action.sa_mask);
    action.sa_flags = SA_SIGINFO | SA_RESTART;
    action.sa_sigaction = sample;
    if (sigaction(SIGPROF, &action, NULL)) return -1;
    timer.it_interval = timer.it_value = (struct timeval){0, 10000};
    active = 1;
    if (!setitimer(ITIMER_PROF, &timer, NULL)) return 0;
    active = 0;
    sigaction(SIGPROF, &old, NULL);
    return -1;
}

int finish_cpu_samples(const char *path) {
    active = 0;
    struct itimerval stop = {0};
    setitimer(ITIMER_PROF, &stop, NULL);
    // Leave the inactive handler installed for late, already pending SIGPROF delivery.
    FILE *out = fopen(path, "w");
    if (!out) return -1;
    for (unsigned i = 0; i < SLOTS; ++i) {
        unsigned long count = atomic_load(&hits[i]);
        if (!count) continue;
        Dl_info symbol = {0};
        dladdr((void *)atomic_load(&pcs[i]), &symbol);
        fprintf(out, "%lu\t%s\t%s\n", count, symbol.dli_fname ? symbol.dli_fname : "?",
                symbol.dli_sname ? symbol.dli_sname : "?");
    }
    if (fclose(out)) return -1;
    return (int)atomic_load(&missed);
}
