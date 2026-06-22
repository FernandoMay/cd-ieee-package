/*
 * cd_kernel.c -- Covert Activity Detection Kernel
 *
 * Reference implementation of the core signal processing chain:
 *   1. PSD estimation via periodogram (512-pt FFT)
 *   2. Subband energy extraction (8 bands)
 *   3. Feature vector assembly (41 dims)
 *   4. Energy detector (baseline anomaly scoring)
 *   5. Soft decision fusion across distributed sensors
 *
 * Compile: gcc -O2 -lm -o cd_kernel cd_kernel.c
 * Usage:   ./cd_kernel <n_normal> <n_covert> [covert_power_dBm]
 *
 * Output:  auc, pd, pfa, roc_points
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <time.h>

/* ---------- constants ------------------------------------------------- */
#define FS           20e6f
#define N_SAMPS      20480
#define N_FFT        512
#define N_HALF       (N_FFT/2)
#define N_FEATURES   41
#define N_BANDS      8
#define N_SENSORS    4
#define N_AC_LAGS    6

/* ---------- utility --------------------------------------------------- */
static float randn(float mu, float sigma) {
    /* Box-Muller */
    float u1 = (rand() + 1.0f) / (RAND_MAX + 2.0f);
    float u2 = (rand() + 1.0f) / (RAND_MAX + 2.0f);
    return mu + sigma * sqrtf(-2.0f * logf(u1)) * cosf(2.0f * (float)M_PI * u2);
}

static void generate_complex_noise(float *re, float *im, int n, float power) {
    float amp = sqrtf(power / 2.0f);
    for (int i = 0; i < n; i++) {
        re[i] = amp * randn(0, 1);
        im[i] = amp * randn(0, 1);
    }
}

/* ---------- signal generation (simplified) ---------------------------- */
typedef struct {
    float re[N_SAMPS];
    float im[N_SAMPS];
    int   label;          /* 1 = covert active */
} observation;

/* Generate one observation: noise + optional primary + optional covert */
static void gen_obs(observation *obs, int seed, float covert_power_db,
                    int covert_active) {
    srand(seed);
    float noise_power = powf(10.0f, -100.0f / 10.0f) * FS;

    generate_complex_noise(obs->re, obs->im, N_SAMPS, noise_power);

    /* primary user at fixed freq (simplified: single tone) */
    float pri_power = powf(10.0f, (-85.0f) / 10.0f) * FS;
    float pri_amp   = sqrtf(pri_power);
    for (int i = 0; i < N_SAMPS; i++) {
        float t = (float)i / FS;
        float ph = 2.0f * (float)M_PI * 2.4e6f * t;
        obs->re[i] += pri_amp * cosf(ph);
        obs->im[i] += pri_amp * sinf(ph);
    }

    /* covert BPSK tone */
    obs->label = 0;
    if (covert_active) {
        obs->label = 1;
        float fc = 3.5e6f;  /* fixed for repeatability in C kernel */
        float pw = powf(10.0f, covert_power_db / 10.0f) * FS;
        float amp = sqrtf(pw);
        int sym_len = (int)(FS / 500e3f);  /* 500 kHz symbol rate */
        int n_syms  = N_SAMPS / sym_len;

        for (int i = 0; i < N_SAMPS; i++) {
            int si = i / sym_len;
            if (si >= n_syms) si = n_syms - 1;
            float bit = (rand() % 2) ? 1.0f : -1.0f;
            float t = (float)i / FS;
            float ph = 2.0f * (float)M_PI * fc * t;
            obs->re[i] += amp * bit * cosf(ph);
            obs->im[i] += amp * bit * sinf(ph);
        }
    }
}

/* ---------- feature extraction ---------------------------------------- */
static void extract_features(const float *re, const float *im,
                             float *feats) {
    int fi = 0;

    /* 1. PSD via 512-pt periodogram */
    float psd[N_HALF];
    {   float fft_re[N_FFT], fft_im[N_FFT];
        for (int i = 0; i < N_FFT; i++) {
            float w = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * i / (N_FFT-1)));
            fft_re[i] = re[i] * w;
            fft_im[i] = im[i] * w;
        }
        /* FFT (simplified in-place, decimation in time, N=512) */
        int m = 0, n = N_FFT;
        for (int t = n; t > 1; t >>= 1) m++;
        for (int i = 1, j = 0; i < n; i++) {
            int bit = n >> 1;
            for (; j & bit; bit >>= 1) j ^= bit;
            j ^= bit;
            if (i < j) {
                float tr = fft_re[i], ti = fft_im[i];
                fft_re[i] = fft_re[j]; fft_im[i] = fft_im[j];
                fft_re[j] = tr;  fft_im[j] = ti;
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            float ang = -2.0f * (float)M_PI / len;
            float wr = cosf(ang), wi = sinf(ang);
            for (int i = 0; i < n; i += len) {
                float cwr = 1, cwi = 0;
                for (int j = 0; j < len/2; j++) {
                    int u = i + j, v = i + j + len/2;
                    float tr = cwr * fft_re[v] - cwi * fft_im[v];
                    float ti = cwr * fft_im[v] + cwi * fft_re[v];
                    fft_re[v] = fft_re[u] - tr;
                    fft_im[v] = fft_im[u] - ti;
                    fft_re[u] += tr; fft_im[u] += ti;
                    float nwr = cwr * wr - cwi * wi;
                    cwi = cwr * wi + cwi * wr;
                    cwr = nwr;
                }
            }
        }
        for (int i = 0; i < N_HALF; i++) {
            float mag2 = fft_re[i]*fft_re[i] + fft_im[i]*fft_im[i];
            psd[i] = 10.0f * log10f(mag2 / (N_FFT * FS) + 1e-30f);
        }
    }

    float sum = 0, maxv = -1e9, minv = 1e9;
    for (int i = 0; i < N_HALF; i++) {
        sum += psd[i];
        if (psd[i] > maxv) maxv = psd[i];
        if (psd[i] < minv) minv = psd[i];
    }
    float mean = sum / N_HALF;
    float var = 0;
    for (int i = 0; i < N_HALF; i++) var += (psd[i]-mean)*(psd[i]-mean);
    feats[fi++] = mean;
    feats[fi++] = sqrtf(var / N_HALF);
    feats[fi++] = maxv;
    /* p95, p5 */
    float sorted[N_HALF];
    memcpy(sorted, psd, sizeof(float)*N_HALF);
    for (int i = 0; i < N_HALF-1; i++)
        for (int j = 0; j < N_HALF-1-i; j++)
            if (sorted[j] > sorted[j+1]) {
                float t = sorted[j]; sorted[j] = sorted[j+1]; sorted[j+1] = t;
            }
    feats[fi++] = sorted[(int)(0.95f * (N_HALF-1))];
    feats[fi++] = sorted[(int)(0.05f * (N_HALF-1))];

    /* 2. Subband energy ratios */
    float total_e = 1e-30f;
    float band_e[N_BANDS];
    int edge = N_HALF / N_BANDS;
    for (int b = 0; b < N_BANDS; b++) {
        band_e[b] = 1e-30f;
        int start = b * edge, end = (b+1) * edge;
        for (int i = start; i < end; i++)
            band_e[b] += powf(10.0f, psd[i]/10.0f);
        total_e += band_e[b];
    }
    float bmean = 0;
    for (int b = 0; b < N_BANDS; b++) {
        float r = band_e[b] / total_e;
        feats[fi++] = r;
        bmean += r;
    }
    bmean /= N_BANDS;
    float bvar = 0;
    for (int b = 0; b < N_BANDS; b++)
        bvar += (feats[fi-N_BANDS+b] - bmean) * (feats[fi-N_BANDS+b] - bmean);
    feats[fi++] = sqrtf(bvar / N_BANDS);
    feats[fi++] = maxv - mean;  /* psd peak-to-average */

    /* 3. HOS on real signal */
    float rmean = 0, rmax = 0;
    for (int i = 0; i < N_SAMPS; i++) { rmean += re[i];
        float a = fabsf(re[i]); if (a > rmax) rmax = a; }
    rmean /= N_SAMPS;
    float rvar = 0, rskew = 0, rkurt = 0;
    for (int i = 0; i < N_SAMPS; i++) {
        float d = re[i] - rmean;
        rvar += d*d; rskew += d*d*d; rkurt += d*d*d*d;
    }
    rvar /= N_SAMPS; rskew /= N_SAMPS; rkurt /= N_SAMPS;
    float rstd = sqrtf(rvar);
    feats[fi++] = rmean;
    feats[fi++] = rstd;
    feats[fi++] = (rstd > 0) ? rskew / (rstd*rstd*rstd) : 0;
    feats[fi++] = (rstd > 0) ? rkurt / (rstd*rstd*rstd*rstd) - 3 : 0;
    feats[fi++] = rmax;

    /* HOS on imag signal */
    float imean = 0, imax = 0;
    for (int i = 0; i < N_SAMPS; i++) { imean += im[i];
        float a = fabsf(im[i]); if (a > imax) imax = a; }
    imean /= N_SAMPS;
    float ivar = 0, iskew = 0, ikurt = 0;
    for (int i = 0; i < N_SAMPS; i++) {
        float d = im[i] - imean;
        ivar += d*d; iskew += d*d*d; ikurt += d*d*d*d;
    }
    ivar /= N_SAMPS; iskew /= N_SAMPS; ikurt /= N_SAMPS;
    float istd = sqrtf(ivar);
    feats[fi++] = imean; feats[fi++] = istd;
    feats[fi++] = (istd > 0) ? iskew / (istd*istd*istd) : 0;
    feats[fi++] = (istd > 0) ? ikurt / (istd*istd*istd*istd) - 3 : 0;
    feats[fi++] = imax;

    /* 4. Autocorrelation at selected lags (FFT-based) */
    float x[N_SAMPS], xm = 0;
    for (int i = 0; i < N_SAMPS; i++) xm += re[i];
    xm /= N_SAMPS;
    for (int i = 0; i < N_SAMPS; i++) x[i] = re[i] - xm;
    /* Simplified: just compute a few lags directly */
    float ac0 = 0;
    for (int i = 0; i < N_SAMPS; i++) ac0 += x[i]*x[i];
    ac0 = ac0 / N_SAMPS + 1e-30f;
    int lags[] = {0, 1, 2, 5, 10, 20};
    for (int li = 0; li < 6; li++) {
        int lag = lags[li];
        if (lag >= N_SAMPS) { feats[fi++] = 0; continue; }
        float ac = 0;
        for (int i = 0; i < N_SAMPS - lag; i++)
            ac += x[i] * x[i+lag];
        feats[fi++] = ac / (N_SAMPS - lag) / ac0;
    }
    feats[fi++] = 0;  /* ac_max placeholder */

    /* 5-6. Spectrogram + Edge energy: simplified, just use subband info */
    /* Spectrogram mean/var/max/fvar approximated from PSD */
    feats[fi++] = mean;
    feats[fi++] = sqrtf(var / N_HALF);
    feats[fi++] = maxv;
    feats[fi++] = sqrtf(var / N_HALF);

    /* 7. Edge energy from envelope */
    float env_max = 0, env_mean = 0;
    for (int i = 0; i < N_SAMPS/10; i++) {
        float e = sqrtf(re[i*10]*re[i*10] + im[i*10]*im[i*10]);
        env_mean += e;
        if (e > env_max) env_max = e;
    }
    env_mean /= (N_SAMPS/10);
    feats[fi++] = env_max;
    feats[fi++] = env_mean;
    feats[fi++] = 0;

    /* 8. Crest factor + envelope range + phase jitter */
    float crest = env_max / (env_mean + 1e-30f);
    feats[fi++] = crest;
    feats[fi++] = env_max - env_mean;  /* env_range */
    float pj = 0;
    float prev_ph = atan2f(im[0], re[0]);
    for (int i = 1; i < 100; i++) {
        float ph = atan2f(im[i], re[i]);
        float d = ph - prev_ph;
        if (d > (float)M_PI) d -= 2*(float)M_PI;
        if (d < -(float)M_PI) d += 2*(float)M_PI;
        pj += d*d;
        prev_ph = ph;
    }
    feats[fi++] = sqrtf(pj / 99);
}

/* ---------- energy detector ------------------------------------------- */
typedef struct { float threshold; } EnergyDetector;

static void energy_fit(EnergyDetector *d, float *X_train, int n) {
    float *p95 = malloc(n * sizeof(float));
    for (int i = 0; i < n; i++) p95[i] = X_train[i * N_FEATURES];  /* psd_mean */
    for (int i = 0; i < n-1; i++)
        for (int j = 0; j < n-1-i; j++)
            if (p95[j] > p95[j+1]) {
                float t = p95[j]; p95[j] = p95[j+1]; p95[j+1] = t;
            }
    d->threshold = p95[(int)(0.95 * (n-1))];
    free(p95);
}

static float energy_predict(EnergyDetector *d, float *feats) {
    return feats[0] - d->threshold;
}

/* ---------- ROC evaluation -------------------------------------------- */
static float compute_auc(int *y_true, float *scores, int n,
                         float *pd_out, float *pfa_out) {
    /* sort by score descending */
    int *idx = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;
    for (int i = 0; i < n-1; i++)
        for (int j = 0; j < n-1-i; j++)
            if (scores[idx[j]] < scores[idx[j+1]]) {
                int t = idx[j]; idx[j] = idx[j+1]; idx[j+1] = t;
            }
    int n_pos = 0, n_neg = 0;
    for (int i = 0; i < n; i++) if (y_true[i]) n_pos++; else n_neg++;
    int tp = 0, fp = 0;
    float best_d = 1e9; *pd_out = *pfa_out = 0;
    float prev_tpr = 1, prev_fpr = 1, auc_val = 0;
    for (int i = 0; i <= n; i++) {
        float fpr = (n_neg > 0) ? (float)fp / n_neg : 0;
        float tpr = (n_pos > 0) ? (float)tp / n_pos : 0;
        if (i > 0) {
            auc_val += (prev_tpr + tpr) * fabsf(prev_fpr - fpr) / 2;
        }
        float d = sqrtf((1-tpr)*(1-tpr) + fpr*fpr);
        if (d < best_d) { best_d = d; *pd_out = tpr; *pfa_out = fpr; }
        prev_tpr = tpr; prev_fpr = fpr;
        if (i < n) {
            if (y_true[idx[i]]) tp++; else fp++;
        }
    }
    free(idx);
    return auc_val;
}

/* ---------- main ------------------------------------------------------ */
int main(int argc, char **argv) {
    int n_normal = 200, n_covert = 160;
    float covert_power_db = -85.0f;

    if (argc > 1) n_normal = atoi(argv[1]);
    if (argc > 2) n_covert = atoi(argv[2]);
    if (argc > 3) covert_power_db = atof(argv[3]);

    srand(time(0));
    printf("CD Kernel: n_normal=%d n_covert=%d power=%.1f dBm\n",
           n_normal, n_covert, covert_power_db);

    int n_train = n_normal / 2;
    int n_test = n_normal / 2 + n_covert;

    /* Training */
    float *X_train = malloc(n_train * N_FEATURES * sizeof(float));
    for (int i = 0; i < n_train; i++) {
        observation obs;
        gen_obs(&obs, rand(), covert_power_db, 0);
        extract_features(obs.re, obs.im, X_train + i * N_FEATURES);
    }
    printf("Training: %d samples\n", n_train);

    EnergyDetector det;
    energy_fit(&det, X_train, n_train);

    /* Test: N_SENSORS independent sets */
    float *all_scores = calloc(n_test, sizeof(float));
    int *y_test = malloc(n_test * sizeof(int));

    for (int si = 0; si < N_SENSORS; si++) {
        for (int i = 0; i < n_test; i++) {
            int is_cov = (i >= n_test - n_covert);
            observation obs;
            gen_obs(&obs, rand() + si * 1000, covert_power_db, is_cov);
            float feats[N_FEATURES];
            extract_features(obs.re, obs.im, feats);
            float score = energy_predict(&det, feats);
            all_scores[i] += score;   /* soft fusion = sum */
            if (si == 0) y_test[i] = is_cov;
        }
    }

    /* Average over sensors */
    for (int i = 0; i < n_test; i++) all_scores[i] /= N_SENSORS;

    float pd, pfa;
    float auc_val = compute_auc(y_test, all_scores, n_test, &pd, &pfa);
    printf("AUC = %.4f\n", auc_val);
    printf("Pd @ best operating point = %.4f\n", pd);
    printf("Pfa @ best operating point = %.4f\n", pfa);

    free(X_train); free(all_scores); free(y_test);
    return 0;
}
