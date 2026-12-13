#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>
#include <time.h>
#include <omp.h>

/* compile notes:
 * gcc -O3 -march=native -fopenmp -Wall -Wextra generate_parametersv4_omp.c -o generate_parametersv4_omp -lm
*/



#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * High-Resolution Wall-Clock Timer (omp_get_wtime)
 * ============================================================================ */
static inline double get_wall_time_sec(void) {
    return omp_get_wtime();
}

/* ============================================================================
 * Per-Binary Self-Contained RNG (SplitMix64 + Box-Muller Gaussian State)
 * ============================================================================ */
typedef struct {
    uint64_t state;
    int gasdev_iset;
    double gasdev_gset;
} BinaryRNG;

static inline void rng_init(BinaryRNG *rng, uint64_t master_seed, uint64_t binary_idx) {
    uint64_t seed = master_seed ^ (binary_idx * 0x9e3779b97f4a7c15ULL);
    rng->state = seed;
    rng->gasdev_iset = 0;
    rng->gasdev_gset = 0.0;
}

static inline uint64_t rng_next_u64(BinaryRNG *rng) {
    uint64_t z = (rng->state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double rng_uniform(BinaryRNG *rng) {
    return ((rng_next_u64(rng) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static double rng_gasdev(BinaryRNG *rng) {
    if (rng->gasdev_iset == 0) {
        double v1, v2, rsq;
        do {
            v1 = 2.0 * rng_uniform(rng) - 1.0;
            v2 = 2.0 * rng_uniform(rng) - 1.0;
            rsq = v1 * v1 + v2 * v2;
        } while (rsq >= 1.0 || rsq == 0.0);

        double fac = sqrt(-2.0 * log(rsq) / rsq);
        rng->gasdev_gset = v1 * fac;
        rng->gasdev_iset = 1;
        return v2 * fac;
    } else {
        rng->gasdev_iset = 0;
        return rng->gasdev_gset;
    }
}

/* ============================================================================
 * White Dwarf Mass PDFs (Nelemans Population Synthesis)
 * ============================================================================ */
static double fHe(double m) {
    if (m < 0.13) {
        return 0.0;
    } else if (m < 0.23) {
        return 5.32839 * (0.232 / m) * (1.0 - pow(0.077 / (m - 0.053), 1.5));
    } else if (m <= 0.5) {
        return 5.32839 * 0.166 / m;
    } else {
        return 0.0;
    }
}

static double fhCO(double m) {
    if (m < 0.3) {
        return 0.0;
    } else if (m < 0.75) {
        double term = (m + 0.085) / 0.167;
        return 406.047 * (0.1 / pow(term, 2.3)) * (0.3 + 0.13 * term);
    } else if (m <= 1.1) {
        double term = (m - 0.4) / 0.07;
        return 406.047 * (0.1 / pow(term, 2.3)) * (0.3 + 0.13 * term);
    } else {
        return 0.0;
    }
}

static double fCO(double m) {
    if (m < 0.5) {
        return 0.0;
    } else if (m < 0.8) {
        double term = (m - 0.5) / 0.16 + 2.3;
        return 398.437 * (0.1 / pow(term, 2.3)) * (1.14 - 0.07 * term);
    } else if (m <= 1.1) {
        double term = (m - 0.8) / 0.0875 + 4.2;
        return 398.437 * (0.1 / pow(term, 2.3)) * (1.14 - 0.07 * term);
    } else {
        return 0.0;
    }
}

/* ============================================================================
 * Numerical Quadrature & Root-Finding (Numerical Recipes: trapzd, qsimp, rtbis)
 * ============================================================================ */
typedef double (*UnivariateFunc)(double);

static double trapzd(UnivariateFunc func, double a, double b, double s, int n) {
    if (n == 1) {
        return 0.5 * (b - a) * (func(a) + func(b));
    } else {
        int it = 1 << (n - 2);
        double tnm = (double)it;
        double del = (b - a) / tnm;
        double x = a + 0.5 * del;
        double sum = 0.0;
        for (int j = 1; j <= it; ++j) {
            sum += func(x);
            x += del;
        }
        return 0.5 * (s + (b - a) * sum / tnm);
    }
}

static double qsimp(UnivariateFunc func, double a, double b) {
    const double EPS = 1.0e-4;
    const int JMAX = 20;
    double ost = -1.0e30;
    double os = -1.0e30;
    double st = 0.0;

    for (int j = 1; j <= JMAX; ++j) {
        st = trapzd(func, a, b, st, j);
        double s = (4.0 * st - ost) / 3.0;
        if (fabs(s - os) < EPS * fabs(os)) return s;
        if (s == 0.0 && os == 0.0 && j > 6) return s;
        os = s;
        ost = st;
    }
    fprintf(stderr, "Warning: too many steps in qsimp\n");
    return os;
}

static double rtbis(UnivariateFunc func, double x1, double x2, double xacc, double y) {
    const int JMAX = 40;
    double fmid = func(x2) - y;
    double f = func(x1) - y;

    if (f * fmid >= 0.0) {
        return x2;
    }

    double rtb, dx;
    if (f < 0.0) {
        rtb = x1;
        dx = x2 - x1;
    } else {
        rtb = x2;
        dx = x1 - x2;
    }

    for (int j = 1; j <= JMAX; ++j) {
        dx *= 0.5;
        double xmid = rtb + dx;
        fmid = func(xmid) - y;
        if (fmid <= 0.0) rtb = xmid;
        if (fabs(dx) < xacc || fmid == 0.0) return rtb;
    }
    fprintf(stderr, "Warning: too many bisections in rtbis\n");
    return rtb;
}

/* ============================================================================
 * Cumulative Distribution Functions (CDFs)
 * ============================================================================ */
static double intfR1(double x) { return (x < 0.0) ? 0.0 : (1.0 - exp(-x)); }
static double intfR2(double x) { return (x < 0.0) ? 0.0 : (1.0 - (1.0 + x) * exp(-x)); }
static double intfz(double x)  { return 0.5 * (1.0 + tanh(x)); }
static double intthetal(double x) { return 0.5 * (1.0 - cos(x)); }

static double intfHe(double x) {
    if (x < 0.13) return 0.0;
    if (x <= 0.5) return qsimp(fHe, 0.13, x);
    return 1.0;
}

static double intfhCO(double x) {
    if (x < 0.3) return 0.0;
    if (x <= 1.1) return qsimp(fhCO, 0.3, x);
    return 1.0;
}

static double intfCO(double x) {
    if (x < 0.5) return 0.0;
    if (x <= 1.1) return qsimp(fCO, 0.5, x);
    return 1.0;
}

static double intfONe(double x) {
    if (x < 1.1) return 0.0;
    if (x <= 1.37) return (x - 1.1) / 0.27;
    return 1.0;
}

/* ============================================================================
 * Physics & Coordinate Transformations
 * ============================================================================ */
static double getmass(double y, int flag) {
    switch (flag) {
        case 1:  return rtbis(intfHe,  0.13, 0.5,  1.0e-6, y);
        case 2:  return rtbis(intfhCO, 0.3,  1.1,  1.0e-6, y);
        case 3:  return rtbis(intfCO,  0.5,  1.1,  1.0e-6, y);
        case 4:  return rtbis(intfONe, 1.1,  1.37, 1.0e-6, y);
        default:
            fprintf(stderr, "Error: flag must be 1, 2, 3, or 4\n");
            return 0.0;
    }
}

static double getperiod(int flag, double mass, BinaryRNG *rng) {
    double lnp = (flag == 1)
        ? (((mass - 0.2625) / 0.0625) + rng_gasdev(rng))
        : (0.4 + rng_gasdev(rng));
    return 3600.0 * pow(10.0, lnp);
}

static void generate_mass_period(BinaryRNG *rng, double massperiod[3], double lfc) {
    const double cutoff_limit = pow(2000.0 / lfc, 8.0 / 3.0);

    while (true) {
        int m1flag, m2flag;
        double y = rng_uniform(rng);

        if      (y < 0.54)   { m1flag = 1; m2flag = 1; }
        else if (y < 0.7625) { m1flag = 3; m2flag = 3; }
        else if (y < 0.8745) { m1flag = 3; m2flag = 1; }
        else if (y < 0.9225) { m1flag = 1; m2flag = 3; }
        else if (y < 0.9505) { m1flag = 2; m2flag = 1; }
        else if (y < 0.9655) { m1flag = 2; m2flag = 3; }
        else if (y < 0.978)  { m1flag = 2; m2flag = 2; }
        else if (y < 0.99)   { m1flag = 1; m2flag = 2; }
        else if (y < 0.995)  { m1flag = 4; m2flag = 1; }
        else                 { m1flag = 4; m2flag = 3; }

        double mass1 = getmass(rng_uniform(rng), m1flag);
        double mass2 = getmass(rng_uniform(rng), m2flag);
        double q = getperiod(m2flag, mass2, rng);

        double ko = 3.68e-6 * mass1 * mass2 / pow(mass1 + mass2, 1.0 / 3.0);

        double m1i = 0.0;
        if      (m1flag == 1) m1i = 0.49 + 3.62 * mass1;
        else if (m1flag == 2) m1i = 9.652 * mass1 - 0.5875;
        else if (m1flag == 3) m1i = 11.7 * mass1 - 4.9;
        else if (m1flag == 4) m1i = rng_uniform(rng) * 3.0 + 8.0;
        double t1e = 3.0e9 / (m1i * m1i);

        double m2i = 0.0;
        if      (m2flag == 1) m2i = 0.49 + 3.62 * mass1;
        else if (m2flag == 2) m2i = 9.652 * mass1 - 0.5875;
        else if (m2flag == 3) m2i = 11.7 * mass1 - 4.9;
        else if (m2flag == 4) m2i = rng_uniform(rng) * 3.0 + 8.0;
        double t2e = 3.0e9 / (m2i * m2i);

        double te = (t1e > t2e) ? t1e : t2e;
        double t = (1.0e10 - te) * 31158149.8 * rng_uniform(rng);

        double mergetest = pow(q, 8.0 / 3.0) - (8.0 / 3.0) * ko * t;

        double massratio, lowmass;
        if (mass1 <= mass2) {
            massratio = mass1 / mass2;
            lowmass = mass1;
        } else {
            massratio = mass2 / mass1;
            lowmass = mass2;
        }

        double mr_1_3 = pow(massratio, 1.0 / 3.0);
        double mr_2_3 = pow(massratio, 2.0 / 3.0);
        double num = 0.6 * mr_2_3 + log(1.0 + mr_1_3);
        double den = 0.49 * mr_2_3;
        double mergecrit = pow(746.864 * pow(num / den, 3.0) / ((mass1 + mass2) * lowmass), 4.0 / 3.0);

        if (mergetest > mergecrit && mergetest < cutoff_limit) {
            massperiod[0] = mass1;
            massperiod[1] = mass2;
            massperiod[2] = pow(mergetest, 3.0 / 8.0);
            return;
        }
    }
}

static void galhelconv(double r, double z, double phi, double coords[3]) {
    const double rot[3][3] = {
        {-0.0548750,  0.494110, -0.867666},
        {-0.993821,  -0.110992, -3.49939e-4},
        {-0.0964769,  0.862284,  0.49715}
    };
    const double rgc[3] = {-454.0, -8448.0, -819.0};

    double rg[3] = { r * cos(phi), r * sin(phi), z };
    double re[3];
    for (int j = 0; j < 3; ++j) {
        re[j] = rot[j][0] * rg[0] + rot[j][1] * rg[1] + rot[j][2] * rg[2] + rgc[j];
    }

    coords[0] = sqrt(re[0] * re[0] + re[1] * re[1] + re[2] * re[2]);
    coords[1] = acos(re[2] / coords[0]);
    double az = atan2(re[1], re[0]);
    coords[2] = (az >= 0.0) ? az : (2.0 * M_PI + az);
}

static void get_space_coordinates(BinaryRNG *rng, double HR, double hz, int c, double coords[3]) {
    double y = rng_uniform(rng);
    double R = 0.0;
    if (c == 1) {
        R = HR * rtbis(intfR1, 0.0, 1.0e8, 0.1, y);
    } else if (c == 0) {
        R = HR * rtbis(intfR2, 0.0, 1.0e8, 0.1, y);
    } else {
        fprintf(stderr, "Error: c is not 0 or 1!\n");
    }

    y = rng_uniform(rng);
    double z = hz * rtbis(intfz, -1.0e4, 1.0e4, 1.0e-2, y);
    double phi = 2.0 * M_PI * rng_uniform(rng);
    galhelconv(R, z, phi, coords);
}

static void get_orientation_angles(BinaryRNG *rng, double *thetal, double *phil) {
    double y = rng_uniform(rng);
    *thetal = rtbis(intthetal, 0.0, M_PI, 1.0e-6, y);
    *phil = 2.0 * M_PI * rng_uniform(rng);
}

/* ============================================================================
 * Pure Per-Binary Kernel
 * ============================================================================ */
typedef struct {
    double params[9];
} BinaryParams;

static void simulate_single_binary(
    uint64_t binary_idx,
    uint64_t master_seed,
    double lfc,
    double HR,
    double hz,
    int c,
    BinaryParams *out
) {
    BinaryRNG rng;
    rng_init(&rng, master_seed, binary_idx);

    double massperiod[3];
    double coords[3];
    double thetal, phil;

    generate_mass_period(&rng, massperiod, lfc);
    get_space_coordinates(&rng, HR, hz, c, coords);
    get_orientation_angles(&rng, &thetal, &phil);
    double phio = 2.0 * M_PI * rng_uniform(&rng);

    out->params[0] = massperiod[0];
    out->params[1] = massperiod[1];
    out->params[2] = massperiod[2];
    out->params[3] = coords[0];
    out->params[4] = coords[1];
    out->params[5] = coords[2];
    out->params[6] = thetal;
    out->params[7] = phil;
    out->params[8] = phio;
}

/* ============================================================================
 * Configuration & CLI Argument Parsing
 * ============================================================================ */
typedef struct {
    char output_file[256];
    char date[64];
    char runner[64];
    char comment[128];
    int64_t seed;
    double lfc;
    uint64_t nb;
    double hr;
    double hz;
    int c;
    int num_threads;
    int chunk_size;
    char schedule_type[16]; /* "dynamic", "static", "guided", "runtime" */
    bool no_io;
    bool overwrite;
} SimConfig;

static void print_usage(const char *prog) {
    printf("Usage: %s [OPTIONS]\n\n", prog);
    printf("LISA Galactic Compact Binary Population Synthesis (OpenMP Parallel)\n\n");
    printf("Options:\n");
    printf("  -n, --nb <uint64>         Number of binaries to simulate (default: 100000)\n");
    printf("  -s, --seed <int64>        Master RNG seed, non-zero (default: 12345)\n");
    printf("  -t, --threads <int>       Number of OpenMP threads (default: OMP_NUM_THREADS / max)\n");
    printf("      --sched <type>        Schedule: dynamic | static | guided | runtime (default: dynamic)\n");
    printf("      --chunk <int>         Schedule chunk size (default: 64)\n");
    printf("  -o, --out <filename>      Output data filename (default: parameters_omp.dat)\n");
    printf("  -f, --lfc <double>        Low frequency cutoff in mHz (default: 0.1)\n");
    printf("  -r, --hr <double>         Galactic radial scale Ro in pc (default: 2500.0)\n");
    printf("  -z, --hz <double>         Galactic disk scale height zo in pc (default: 200.0)\n");
    printf("  -c, --cusp <0|1>          Cuspiness factor c (default: 0)\n");
    printf("      --runner <name>       Runner name for header (default: shartpence)\n");
    printf("      --comment <text>      Comment for header, max 70 chars\n");
    printf("      --no-io               Skip writing output file (pure compute benchmark)\n");
    printf("      --overwrite           Overwrite output file instead of appending\n");
    printf("  -h, --help                Display this help message\n");
}
/* ============================================================================
 * Several helper functions to reference cfg files for simulation sweeps
 * ============================================================================ */

static void trim_whitespace(char *str) {
    char *start = str;
    while (*start == ' ' || *start == '\t' || *start == '\r' || *start == '\n') start++;
    if (start != str) memmove(str, start, strlen(start) + 1);
    size_t len = strlen(str);
    while (len > 0 && (str[len - 1] == ' ' || str[len - 1] == '\t' ||
                       str[len - 1] == '\r' || str[len - 1] == '\n')) {
        str[--len] = '\0';
    }
}

static bool load_config_file(const char *filepath, SimConfig *cfg) {
    FILE *fp = fopen(filepath, "r");
    if (!fp) {
        perror("Failed to open config file");
        return false;
    }

    char line[512];
    int line_num = 0;
    while (fgets(line, sizeof(line), fp)) {
        line_num++;
        char *hash = strchr(line, '#');
        if (hash) *hash = '\0';
        trim_whitespace(line);
        if (line[0] == '\0') continue;

        char *eq = strchr(line, '=');
        if (!eq) {
            fprintf(stderr, "Config parse error at %s:%d (expected key = value)\n", filepath, line_num);
            fclose(fp);
            return false;
        }

        *eq = '\0';
        char *key = line;
        char *val = eq + 1;
        trim_whitespace(key);
        trim_whitespace(val);

        if      (strcmp(key, "out") == 0)       snprintf(cfg->output_file, sizeof(cfg->output_file), "%s", val);
        else if (strcmp(key, "date") == 0)      snprintf(cfg->date, sizeof(cfg->date), "%s", val);
        else if (strcmp(key, "runner") == 0)    snprintf(cfg->runner, sizeof(cfg->runner), "%s", val);
        else if (strcmp(key, "comment") == 0)   snprintf(cfg->comment, sizeof(cfg->comment), "%s", val);
        else if (strcmp(key, "seed") == 0)      cfg->seed = strtoll(val, NULL, 10);
        else if (strcmp(key, "lfc") == 0)       cfg->lfc = strtod(val, NULL);
        else if (strcmp(key, "nb") == 0)        cfg->nb = strtoull(val, NULL, 10);
        else if (strcmp(key, "hr") == 0)        cfg->hr = strtod(val, NULL);
        else if (strcmp(key, "hz") == 0)        cfg->hz = strtod(val, NULL);
        else if (strcmp(key, "cusp") == 0)      cfg->c = (int)strtol(val, NULL, 10);
        else if (strcmp(key, "threads") == 0)   cfg->num_threads = (int)strtol(val, NULL, 10);
        else if (strcmp(key, "sched") == 0)     snprintf(cfg->schedule_type, sizeof(cfg->schedule_type), "%s", val);
        else if (strcmp(key, "chunk") == 0)     cfg->chunk_size = (int)strtol(val, NULL, 10);
        else if (strcmp(key, "no_io") == 0)     cfg->no_io = (strcmp(val, "true") == 0 || strcmp(val, "1") == 0);
        else if (strcmp(key, "overwrite") == 0) cfg->overwrite = (strcmp(val, "true") == 0 || strcmp(val, "1") == 0);
        else {
            fprintf(stderr, "Unknown config key '%s' at %s:%d\n", key, filepath, line_num);
            fclose(fp);
            return false;
        }
    }

    fclose(fp);
    return true;
}

static bool parse_args(int argc, char **argv, SimConfig *cfg) {
    /* Pre-pass: load --config file first if provided */
    for (int i = 1; i < argc - 1; ++i) {
        if (strcmp(argv[i], "--config") == 0) {
            if (!load_config_file(argv[i + 1], cfg)) return false;
        }
    }
    strcpy(cfg->output_file, "parameters_omp.dat");
    strcpy(cfg->runner, "shartpence");
    strcpy(cfg->comment, "OpenMP parallel implementation");
    strcpy(cfg->schedule_type, "dynamic");
    cfg->seed = 12345;
    cfg->lfc = 0.1;
    cfg->nb = 100000;
    cfg->hr = 2500.0;
    cfg->hz = 200.0;
    cfg->c = 0;
    cfg->num_threads = 0; /* 0 = use OpenMP default / OMP_NUM_THREADS */
    cfg->chunk_size = 64;
    cfg->no_io = false;
    cfg->overwrite = false;

    time_t now = time(NULL);
    struct tm *tm_info = localtime(&now);
    if (tm_info) {
        strftime(cfg->date, sizeof(cfg->date), "%Y-%m-%d", tm_info);
    } else {
        strcpy(cfg->date, "2026-12-08");
    }

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            print_usage(argv[0]);
            return false;
        } else if (strcmp(argv[i], "--config") == 0 && i + 1 < argc) {
             ++i; 
        }else if (strcmp(argv[i], "--no-io") == 0) {
            cfg->no_io = true;
        } else if (strcmp(argv[i], "--overwrite") == 0) {
            cfg->overwrite = true;
        } else if ((strcmp(argv[i], "-n") == 0 || strcmp(argv[i], "--nb") == 0) && i + 1 < argc) {
            cfg->nb = strtoull(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) && i + 1 < argc) {
            cfg->seed = strtoll(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-t") == 0 || strcmp(argv[i], "--threads") == 0) && i + 1 < argc) {
            cfg->num_threads = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--sched") == 0 && i + 1 < argc) {
            snprintf(cfg->schedule_type, sizeof(cfg->schedule_type), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
            cfg->chunk_size = (int)strtol(argv[++i], NULL, 10);
        } else if ((strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) && i + 1 < argc) {
            snprintf(cfg->output_file, sizeof(cfg->output_file), "%s", argv[++i]);
        } else if ((strcmp(argv[i], "-f") == 0 || strcmp(argv[i], "--lfc") == 0) && i + 1 < argc) {
            cfg->lfc = strtod(argv[++i], NULL);
        } else if ((strcmp(argv[i], "-r") == 0 || strcmp(argv[i], "--hr") == 0) && i + 1 < argc) {
            cfg->hr = strtod(argv[++i], NULL);
        } else if ((strcmp(argv[i], "-z") == 0 || strcmp(argv[i], "--hz") == 0) && i + 1 < argc) {
            cfg->hz = strtod(argv[++i], NULL);
        } else if ((strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--cusp") == 0) && i + 1 < argc) {
            cfg->c = (int)strtol(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--runner") == 0 && i + 1 < argc) {
            snprintf(cfg->runner, sizeof(cfg->runner), "%s", argv[++i]);
        } else if (strcmp(argv[i], "--comment") == 0 && i + 1 < argc) {
            snprintf(cfg->comment, sizeof(cfg->comment), "%s", argv[++i]);
        } else {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            print_usage(argv[0]);
            return false;
        }
    }

    if (cfg->seed == 0) {
        fprintf(stderr, "Error: seed cannot be zero.\n");
        return false;
    }
    if (cfg->c != 0 && cfg->c != 1) {
        fprintf(stderr, "Error: cuspiness factor c must be 0 or 1.\n");
        return false;
    }
    if (cfg->chunk_size <= 0) {
        fprintf(stderr, "Error: chunk size must be positive.\n");
        return false;
    }
    return true;
}

int main(int argc, char **argv) {
    SimConfig cfg;
    if (!parse_args(argc, argv, &cfg)) {
        return EXIT_FAILURE;
    }

    double t_total_start = get_wall_time_sec();

    /* Configure OpenMP thread count and runtime schedule */
    if (cfg.num_threads > 0) {
        omp_set_num_threads(cfg.num_threads);
    }

    if (strcmp(cfg.schedule_type, "dynamic") == 0) {
        omp_set_schedule(omp_sched_dynamic, cfg.chunk_size);
    } else if (strcmp(cfg.schedule_type, "static") == 0) {
        omp_set_schedule(omp_sched_static, cfg.chunk_size);
    } else if (strcmp(cfg.schedule_type, "guided") == 0) {
        omp_set_schedule(omp_sched_guided, cfg.chunk_size);
    } else if (strcmp(cfg.schedule_type, "runtime") != 0) {
        fprintf(stderr, "Error: --sched must be dynamic, static, guided, or runtime\n");
        return EXIT_FAILURE;
    }

    int active_threads = 1;
    #pragma omp parallel
    {
        #pragma omp single
        active_threads = omp_get_num_threads();
    }

    /* ------------------------------------------------------------------------
     * Phase 1: Sequential Setup & Memory Allocation
     * ------------------------------------------------------------------------ */
    double t_setup_start = get_wall_time_sec();
    uint64_t master_seed = (cfg.seed < 0) ? (uint64_t)(-cfg.seed) : (uint64_t)cfg.seed;

    BinaryParams *results = (BinaryParams *)malloc(cfg.nb * sizeof(BinaryParams));
    if (!results) {
        fprintf(stderr, "Error: Failed to allocate %.2f MB for %llu binaries\n",
                (double)(cfg.nb * sizeof(BinaryParams)) / (1024.0 * 1024.0),
                (unsigned long long)cfg.nb);
        return EXIT_FAILURE;
    }
    double t_setup = get_wall_time_sec() - t_setup_start;

    /* ------------------------------------------------------------------------
     * Phase 2: Parallel Compute Region (OpenMP schedule(runtime))
     * Controlled via --sched / --chunk or OMP_SCHEDULE environment variable
     * ------------------------------------------------------------------------ */
    double t_compute_start = get_wall_time_sec();

    #pragma omp parallel for schedule(runtime) default(none) \
        shared(cfg, master_seed, results)
    for (uint64_t j = 0; j < cfg.nb; ++j) {
        simulate_single_binary(j, master_seed, cfg.lfc, cfg.hr, cfg.hz, cfg.c, &results[j]);
    }

    double t_compute = get_wall_time_sec() - t_compute_start;

    /* ------------------------------------------------------------------------
     * Phase 3: Sequential Disk I/O (Skipped if --no-io is passed)
     * ------------------------------------------------------------------------ */
    double t_io_start = get_wall_time_sec();
    if (!cfg.no_io) {
        FILE *fp = fopen(cfg.output_file, cfg.overwrite ? "w" : "a");
        if (!fp) {
            perror("Failed to open output file");
            free(results);
            return EXIT_FAILURE;
        }

        fprintf(fp, "# <<startHeader>>\n");
        fprintf(fp, "#\n");
        fprintf(fp, "# CODE      : generate_parameters\n");
        fprintf(fp, "# VERS      : 4.0-C-OMP\n");
        fprintf(fp, "# DATE      : %s\n", cfg.date);
        fprintf(fp, "# AUTHOR    : M. J. Benacquista\n");
        fprintf(fp, "# RUNNER    : %s\n", cfg.runner);
        fprintf(fp, "# COMMENT   : %.70s\n", cfg.comment);
        fprintf(fp, "#\n");
        fprintf(fp, "# ranSEED   : %9lld\n", (long long)cfg.seed);
        fprintf(fp, "# fmin(Hz)  : %7.1e\n", 0.001 * cfg.lfc);
        fprintf(fp, "# Nbinaries : %9llu\n", (unsigned long long)cfg.nb);
        fprintf(fp, "# Ro(kpc)   : %7.3f\n", 0.001 * cfg.hr);
        fprintf(fp, "# zo(pc)    : %7.3f\n", cfg.hz);
        fprintf(fp, "#\n");
        fprintf(fp, "# COLS      : M1,M2(Msun),Porb(s),d(pc),thS(r),phiS(r),thL(r),phiL(r),phio(r)\n");
        fprintf(fp, "#\n");
        fprintf(fp, "# <<endHeader>>\n");

        for (uint64_t j = 0; j < cfg.nb; ++j) {
            fprintf(fp, " %14.7e %14.7e %14.7e %14.7e %14.7e %14.7e %14.7e %14.7e %14.7e\n",
                    results[j].params[0], results[j].params[1], results[j].params[2],
                    results[j].params[3], results[j].params[4], results[j].params[5],
                    results[j].params[6], results[j].params[7], results[j].params[8]);
        }
        fclose(fp);
    }
    double t_io = get_wall_time_sec() - t_io_start;

    /* ------------------------------------------------------------------------
     * Phase 4: Cleanup & Timing Summary
     * ------------------------------------------------------------------------ */
    free(results);
    double t_total = get_wall_time_sec() - t_total_start;
    double t_seq_overhead = t_setup + t_io;
    double throughput = (double)cfg.nb / t_compute;

    printf("\n=== LISA Population Synthesis Timing Breakdown (OpenMP) ===\n");
    printf("Threads (p)         : %d\n", active_threads);
    printf("Schedule Policy     : %s (chunk = %d)\n", cfg.schedule_type, cfg.chunk_size);
    printf("Binaries (Nb)       : %llu\n", (unsigned long long)cfg.nb);
    printf("Master Seed         : %lld\n", (long long)cfg.seed);
    printf("Output File         : %s\n", cfg.no_io ? "(skipped via --no-io)" : cfg.output_file);
    printf("-----------------------------------------------------------\n");
    printf("Setup & Alloc Time  : %10.6f s  (sequential)\n", t_setup);
    printf("Compute Kernel Time : %10.6f s  (parallel OpenMP)\n", t_compute);
    printf("Disk I/O Time       : %10.6f s  (sequential)\n", t_io);
    printf("Total Sequential    : %10.6f s  (setup + I/O)\n", t_seq_overhead);
    printf("Total Wall Time     : %10.6f s\n", t_total);
    printf("Compute Throughput  : %10.2f binaries/sec\n", throughput);
    printf("Serial Fraction (f) : %10.4f%%\n",
           (t_total > 0.0) ? (100.0 * t_seq_overhead / t_total) : 0.0);
    printf("===========================================================\n");

    return EXIT_SUCCESS;
}