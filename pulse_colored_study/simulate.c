#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double pi = 3.14159265358979323846;

typedef struct { uint64_t s[4]; } Rng;

static uint64_t splitmix(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}

static Rng seeded(uint64_t seed) {
    Rng rng;
    for (int i = 0; i < 4; ++i) rng.s[i] = splitmix(&seed);
    return rng;
}

static uint64_t rotl(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

/* xoshiro256++ with an open-interval uniform variate. */
static double uniform(Rng *rng) {
    uint64_t *s = rng->s;
    const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
    const uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return ((double)(result >> 12) + 0.5) * 0x1.0p-52;
}

static void normal_pair(Rng *rng, double *z1, double *z2) {
    double a, b, r;
    do {
        a = 2 * uniform(rng) - 1;
        b = 2 * uniform(rng) - 1;
        r = a*a + b*b;
    } while (r >= 1 || r == 0);
    const double factor = sqrt(-2 * log(r) / r);
    *z1 = a * factor;
    *z2 = b * factor;
}

typedef enum { OFF, OU, TELEGRAPH } NoiseType;
typedef struct {
    NoiseType type;
    double dt, tau, sigma, decay, state_sd;
    double average_factor, average_common_sd, average_extra_sd;
} NoiseConfig;
typedef struct { double value, remaining; } NoiseState;

static NoiseConfig noise_config(NoiseType type, double dt, double tau, double D) {
    NoiseConfig c = {.type = D == 0 ? OFF : type, .dt = dt, .tau = tau,
                     .sigma = sqrt(D / tau)};
    if (c.type == OU) {
        const double h = dt / tau;
        const double u = expm1(-h);
        const double v = expm1(-2 * h);
        c.decay = exp(-h);
        c.state_sd = c.sigma * sqrt(-v);
        c.average_factor = -u / h;
        c.average_common_sd = c.sigma * u*u / (h * sqrt(-v));
        const double average_variance = c.sigma*c.sigma * (2*h + 4*u - v) / (h*h);
        c.average_extra_sd = sqrt(average_variance - c.average_common_sd*c.average_common_sd);
    }
    return c;
}

static NoiseState stationary(const NoiseConfig *c, Rng *rng) {
    NoiseState s = {0, 0};
    if (c->type == OU) {
        double z1, z2;
        normal_pair(rng, &z1, &z2);
        s.value = c->sigma * z1;
    } else if (c->type == TELEGRAPH) {
        s.value = uniform(rng) < 0.5 ? -c->sigma : c->sigma;
        s.remaining = -2 * c->tau * log(uniform(rng));
    }
    return s;
}

/* Return the interval average. OU endpoint and integral use their joint law. */
static double advance(const NoiseConfig *c, NoiseState *s, Rng *rng) {
    if (c->type == OU) {
        double z1, z2;
        normal_pair(rng, &z1, &z2);
        const double average = c->average_factor*s->value + c->average_common_sd*z1 + c->average_extra_sd*z2;
        s->value = c->decay*s->value + c->state_sd*z1;
        return average;
    }
    if (c->type == TELEGRAPH) {
        double area = 0, interval = c->dt;
        while (s->remaining <= interval) {
            area += s->value * s->remaining;
            interval -= s->remaining;
            s->value = -s->value;
            s->remaining = -2 * c->tau * log(uniform(rng));
        }
        s->remaining -= interval;
        return (area + s->value * interval) / c->dt;
    }
    return 0;
}

typedef struct {
    int windows[2], eligible[2], success[2], correct_end[2], wrong_events[2], transitions[2], rest[2];
    double latency[2], x_real, x_imag, q_real, q_imag, phase_x, phase_y;
} Trial;

static void simulate(const NoiseConfig *noise, int substeps, double A, int steps, int width,
                     int warm, int cycles, double T, int reps, uint64_t master) {
    const double omega = 2 * pi / T, dt = noise->dt * substeps;
    double *basis = malloc(2 * (size_t)steps * sizeof(*basis));
    if (!basis) exit(EXIT_FAILURE);
    for (int j = 0; j < steps; ++j) {
        basis[j] = cos(omega * (j + 0.5) * dt);
        basis[steps + j] = -sin(omega * (j + 0.5) * dt);
    }
    puts("trial,seed,x_start,x_re,x_im,q_re,q_im,phase_re,phase_im,windows_plus,windows_minus,eligible_plus,eligible_minus,hit_plus,hit_minus,end_plus,end_minus,wrong_plus,wrong_minus,switch_plus,switch_minus,rest_plus,rest_minus,latency_plus_sum,latency_minus_sum");
    for (int trial = 0; trial < reps; ++trial) {
        const uint64_t seed = splitmix(&master);
        Rng rng = seeded(seed);
        NoiseState eta = stationary(noise, &rng);
        const int start = trial % 2 ? 1 : -1;
        double x = start;
        int q = start;
        Trial r = {0};
        for (int cycle = -warm; cycle < cycles; ++cycle) {
            for (int half = 0; half < 2; ++half) {
                const int target = half == 0 ? 1 : -1;
                const int eligible = q == -target;
                int hit = 0;
                if (cycle >= 0) {
                    r.windows[half]++;
                    r.eligible[half] += eligible;
                }
                for (int j = 0; j < steps / 2; ++j) {
                    const int active = j < width;
                    double average = advance(noise, &eta, &rng);
                    if (substeps == 2) average = 0.5 * (average + advance(noise, &eta, &rng));
                    const double force = average + (active ? target * A : 0);
                    const double mid = x + 0.5 * dt * (x - x*x*x + force);
                    const double next = x + dt * (mid - mid*mid*mid + force);
                    const int index = half * (steps / 2) + j;
                    const double q_start = q;
                    double before = 1;
                    /* Record entry into the opposite well core at x=+/-0.5. */
                    if ((q < 0 && next >= 0.5) || (q > 0 && next <= -0.5)) {
                        q = -q;
                        before = (0.5 * q - x) / (next - x);
                        if (cycle >= 0) {
                            const int dir = q < 0;
                            const double local_t = (j + before) * dt;
                            const double phase = omega * (index + before) * dt;
                            r.transitions[dir]++;
                            r.phase_x += q * cos(phase);
                            r.phase_y += q * sin(phase);
                            if (!active) {
                                r.rest[dir]++;
                            } else if (q != target) {
                                r.wrong_events[half]++;
                            } else if (eligible && !hit) {
                                hit = 1;
                                r.success[half]++;
                                r.latency[half] += local_t;
                            }
                        }
                    }
                    if (cycle >= 0) {
                        const double x_avg = (x + next) * 0.5;
                        const double q_avg = before * q_start + (1 - before) * q;
                        r.x_real += x_avg * basis[index];
                        r.x_imag += x_avg * basis[steps + index];
                        r.q_real += q_avg * basis[index];
                        r.q_imag += q_avg * basis[steps + index];
                        if (j == width - 1) r.correct_end[half] += q == target;
                    }
                    x = next;
                }
            }
        }
        if (!isfinite(x)) exit(EXIT_FAILURE);
        const double norm = 1.0 / ((double)cycles * steps);
        printf("%d,%llu,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g", trial,
               (unsigned long long)seed, start, r.x_real*norm, r.x_imag*norm,
               r.q_real*norm, r.q_imag*norm, r.phase_x, r.phase_y);
        printf(",%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.17g,%.17g\n",
               r.windows[0], r.windows[1], r.eligible[0], r.eligible[1],
               r.success[0], r.success[1], r.correct_end[0], r.correct_end[1],
               r.wrong_events[0], r.wrong_events[1], r.transitions[0], r.transitions[1],
               r.rest[0], r.rest[1], r.latency[0], r.latency[1]);
    }
    free(basis);
}

static void audit(const NoiseConfig *c, int reps, uint64_t master) {
    const int stride = (int)lround(0.125 / c->dt);
    const int lag = (int)lround(c->tau / (stride*c->dt));
    const int count = (int)lround(12000 / (stride*c->dt));
    const int capacity = 2*lag + 1;
    double *history = malloc((size_t)capacity * sizeof(*history));
    if (!history) exit(EXIT_FAILURE);
    puts("trial,initial,mean,second,moment_lag1,moment_lag2,lag1,lag2");
    for (int trial = 0; trial < reps; ++trial) {
        Rng rng = seeded(splitmix(&master));
        NoiseState s = stationary(c, &rng);
        const double initial = s.value;
        double mean = 0, second = 0, c1 = 0, c2 = 0;
        for (int i = 0; i < count; ++i) {
            const double value = s.value;
            mean += value;
            second += value * value;
            if (i >= lag) c1 += value * history[(i - lag) % capacity];
            if (i >= 2*lag) c2 += value * history[(i - 2*lag) % capacity];
            history[i % capacity] = value;
            for (int j = 0; j < stride; ++j) advance(c, &s, &rng);
        }
        printf("%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n", trial, initial,
               mean / count, second / count, c1 / (count - lag), c2 / (count - 2*lag),
               lag*stride*c->dt, 2*lag*stride*c->dt);
    }
    free(history);
}

int main(int argc, char **argv) {
    if (argc != 12 && argc != 7) return EXIT_FAILURE;
    const int is_audit = strcmp(argv[1], "audit") == 0;
    if (is_audit != (argc == 7)) return EXIT_FAILURE;
    const char *name = argv[is_audit ? 2 : 1];
    NoiseType type;
    if (!strcmp(name, "ou")) type = OU;
    else if (!strcmp(name, "telegraph")) type = TELEGRAPH;
    else if (!strcmp(name, "off")) type = OFF;
    else return EXIT_FAILURE;
    if (is_audit) {
        const NoiseConfig c = noise_config(type, 0.025, atof(argv[3]), atof(argv[4]));
        audit(&c, atoi(argv[5]), strtoull(argv[6], NULL, 10));
    } else {
        const double T = atof(argv[2]), tau = atof(argv[3]), D = atof(argv[4]);
        const double A = atof(argv[5]), width = atof(argv[6]), dt = atof(argv[7]);
        const int steps = (int)lround(T / dt), pulse = (int)lround(width / dt);
        if (steps % 2 || pulse <= 0 || pulse > steps/2 || fabs(steps*dt - T) > 1e-9 || fabs(pulse*dt - width) > 1e-9) return EXIT_FAILURE;
        const int substeps = atoi(argv[11]);
        if (substeps != 1 && substeps != 2) return EXIT_FAILURE;
        const NoiseConfig c = noise_config(type, dt / substeps, tau, D);
        simulate(&c, substeps, A, steps, pulse, 1000 / (int)T, atoi(argv[8]), T,
                 atoi(argv[9]), strtoull(argv[10], NULL, 10));
    }
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
