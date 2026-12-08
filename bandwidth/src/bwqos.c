/*
 * bwqos.c - CLI/core implementation of the Ascend HBM bandwidth limiter.
 *
 * This file is built into libbwqos.so and entered through bwqos_main().
 * The tiny bwlimit ELF only resolves its own directory, dlopen()s this
 * library and calls bwqos_main().
 */
#define _GNU_SOURCE
#include "qos_dsmi.h"

#include <ctype.h>
#include <errno.h>
#include <getopt.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#define BWLIMIT_VERSION "1.0.1"
#define DEFAULT_VENDOR_MAX 4092u
#define DEFAULT_RETRY_START 120u
#define DEFAULT_RETRY_STOP  146u

typedef struct {
    int json;
    int verbose;
    int dry_run;
    int force;
    int keep_going;
    int all_devices;
    int all_targets;
    int no_gbl;
    int hardlimit;
    int target;
    unsigned int limit;
    unsigned int bw_low;
    unsigned int granularity;
    unsigned int tolerance;
    unsigned int die_type;
    unsigned int fuse_mode;
    unsigned int auto_fuse;
    unsigned int retry_start;
    unsigned int retry_stop;
    unsigned int mpam_subtype;
    int master;
    int mpamid;
    int qos;
    int pmg;
    int mode;
    unsigned long long bitmap;
    int get;
    char devices[512];
    char name[32];
    char state_dir[PATH_MAX];
} opts_t;

typedef struct {
    int have;
    int device;
    int target;
    unsigned int limit;
    unsigned int limit_requested;
    unsigned int bw_low;
    int hardlimit;
    unsigned int die_type;
    char name[32];
    char applied_at[64];
    unsigned char mata_orig[BW_MATA_RAW_SIZE];
    unsigned char gbl_orig[BW_GBL_RAW_SIZE];
} state_t;

/* ------------------------------------------------------------------ */
/* logging                                                             */
/* ------------------------------------------------------------------ */

static void info(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);
    fputc('\n', stdout);
    fflush(stdout);
}

static void bw_warn(const char *fmt, ...)
{
    va_list ap;
    fputs("[WARN ] ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}

static void bw_err(const char *fmt, ...)
{
    va_list ap;
    fputs("[ERROR] ", stderr);
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fputc('\n', stderr);
    fflush(stderr);
}

/* ------------------------------------------------------------------ */
/* small helpers                                                       */
/* ------------------------------------------------------------------ */

static void trim(char *s)
{
    char *p = s;
    while (*p && isspace((unsigned char)*p)) p++;
    if (p != s) memmove(s, p, strlen(p) + 1);
    size_t n = strlen(s);
    while (n && isspace((unsigned char)s[n - 1])) s[--n] = '\0';
}

static void lower(char *s)
{
    for (; *s; s++) *s = (char)tolower((unsigned char)*s);
}

static int mkdir_p(const char *path)
{
    char tmp[PATH_MAX];
    if (!path || !*path) return -1;
    if (snprintf(tmp, sizeof(tmp), "%s", path) >= (int)sizeof(tmp)) return -1;
    for (char *p = tmp + 1; *p; p++) {
        if (*p == '/') {
            *p = '\0';
            if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
            *p = '/';
        }
    }
    if (mkdir(tmp, 0755) != 0 && errno != EEXIST) return -1;
    return 0;
}

static int parse_bw(const char *text, unsigned int *out, char *err, size_t errsz)
{
    char buf[128];
    if (snprintf(buf, sizeof(buf), "%s", text) >= (int)sizeof(buf)) {
        snprintf(err, errsz, "value too long");
        return -1;
    }
    trim(buf);
    lower(buf);
    if (!strcmp(buf, "max") || !strcmp(buf, "unlimited")) {
        *out = DEFAULT_VENDOR_MAX;
        return 0;
    }
    if (!*buf) {
        snprintf(err, errsz, "empty bandwidth value");
        return -1;
    }
    char *end = NULL;
    errno = 0;
    double v = strtod(buf, &end);
    if (errno || end == buf || v <= 0) {
        snprintf(err, errsz, "invalid bandwidth '%s'", text);
        return -1;
    }
    while (*end && isspace((unsigned char)*end)) end++;
    double mult = 1.0;
    if (*end) {
        if (!strcmp(end, "t") || !strcmp(end, "tb") || !strcmp(end, "tb/s") ||
            !strcmp(end, "t/s") || !strcmp(end, "tbps")) {
            mult = 1000.0;
        } else if (!strcmp(end, "g") || !strcmp(end, "gb") || !strcmp(end, "gb/s") ||
                   !strcmp(end, "g/s") || !strcmp(end, "gbps")) {
            mult = 1.0;
        } else if (!strcmp(end, "m") || !strcmp(end, "mb") || !strcmp(end, "mb/s") ||
                   !strcmp(end, "m/s") || !strcmp(end, "mbps")) {
            mult = 0.001;
        } else if (!strcmp(end, "k") || !strcmp(end, "kb") || !strcmp(end, "kb/s") ||
                   !strcmp(end, "k/s") || !strcmp(end, "kbps")) {
            mult = 0.000001;
        } else {
            snprintf(err, errsz, "unknown unit '%s' (use T/G/M or plain GB/s)", end);
            return -1;
        }
    }
    double g = v * mult;
    if (g < 0.0 || g > (double)DEFAULT_VENDOR_MAX) {
        snprintf(err, errsz, "bandwidth %.3f GB/s out of range 0..%u (vendor max; "
                 "'max' means unlimited)", g, DEFAULT_VENDOR_MAX);
        return -1;
    }
    *out = (unsigned int)(g + 0.5);
    return 0;
}

static int parse_devices(const char *text, int *ids, int max_ids, int max_dev,
                         char *err, size_t errsz)
{
    char *copy = strdup(text);
    if (!copy) {
        snprintf(err, errsz, "out of memory");
        return -1;
    }
    int n = 0;
    char *save = NULL;
    for (char *tok = strtok_r(copy, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        trim(tok);
        if (!*tok) continue;
        long lo, hi;
        char *dash = strchr(tok, '-');
        if (dash) {
            *dash = '\0';
            char *e1 = NULL, *e2 = NULL;
            lo = strtol(tok, &e1, 10);
            hi = strtol(dash + 1, &e2, 10);
            if (*e1 || *e2 || lo < 0 || hi < lo) {
                snprintf(err, errsz, "bad device range '%s'", tok);
                free(copy);
                return -1;
            }
        } else {
            char *e = NULL;
            lo = hi = strtol(tok, &e, 10);
            if (*e || lo < 0) {
                snprintf(err, errsz, "bad device id '%s'", tok);
                free(copy);
                return -1;
            }
        }
        if (hi >= max_dev) {
            snprintf(err, errsz, "device %ld out of range (0..%d)", hi, max_dev - 1);
            free(copy);
            return -1;
        }
        for (long d = lo; d <= hi; d++) {
            int exists = 0;
            for (int i = 0; i < n; i++) {
                if (ids[i] == (int)d) { exists = 1; break; }
            }
            if (!exists) {
                if (n >= max_ids) {
                    snprintf(err, errsz, "too many devices");
                    free(copy);
                    return -1;
                }
                ids[n++] = (int)d;
            }
        }
    }
    free(copy);
    if (!n) {
        snprintf(err, errsz, "no devices selected");
        return -1;
    }
    return n;
}

static int parse_retry(const char *text, unsigned int *a, unsigned int *b,
                       char *err, size_t errsz)
{
    unsigned int x = 0, y = 0;
    if (sscanf(text, "%u,%u", &x, &y) != 2) {
        snprintf(err, errsz, "retry must be START,STOP (e.g. 120,146)");
        return -1;
    }
    if (x < 64 || x > 146 || y < 64 || y > 146) {
        snprintf(err, errsz, "retry watermarks must be in 64..146 (got %u,%u)", x, y);
        return -1;
    }
    *a = x;
    *b = y;
    return 0;
}

static void hex_encode(const unsigned char *in, size_t n, char *out)
{
    static const char h[] = "0123456789abcdef";
    for (size_t i = 0; i < n; i++) {
        out[2 * i] = h[in[i] >> 4];
        out[2 * i + 1] = h[in[i] & 0xf];
    }
    out[2 * n] = '\0';
}

static int hex_nibble(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static int hex_decode(const char *in, unsigned char *out, size_t n)
{
    if (!in || strlen(in) != 2 * n) return -1;
    for (size_t i = 0; i < n; i++) {
        int hi = hex_nibble(in[2 * i]);
        int lo = hex_nibble(in[2 * i + 1]);
        if (hi < 0 || lo < 0) return -1;
        out[i] = (unsigned char)((hi << 4) | lo);
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* state                                                               */
/* ------------------------------------------------------------------ */

static void default_state_dir(char *out, size_t n)
{
    const char *sd = getenv("BWLIMIT_STATE_DIR");
    if (sd && *sd) {
        snprintf(out, n, "%s", sd);
        return;
    }
    const char *home = getenv("BWLIMIT_HOME");
    if (home && *home) {
        snprintf(out, n, "%s/state", home);
        return;
    }
    snprintf(out, n, "%s", "/var/run/bwlimit");
}

static void state_path(char *out, size_t n, const char *dir, int dev)
{
    snprintf(out, n, "%s/dev%d.state", dir, dev);
}

static int state_write(const char *dir, int dev, const state_t *st)
{
    char path[PATH_MAX], tmp[PATH_MAX];
    state_path(path, sizeof(path), dir, dev);
    snprintf(tmp, sizeof(tmp), "%s.tmp.%d", path, (int)getpid());

    FILE *f = fopen(tmp, "w");
    if (!f) {
        bw_err("cannot write state %s: %s", tmp, strerror(errno));
        return -1;
    }
    char mata_hex[2 * BW_MATA_RAW_SIZE + 1];
    char gbl_hex[2 * BW_GBL_RAW_SIZE + 1];
    hex_encode(st->mata_orig, BW_MATA_RAW_SIZE, mata_hex);
    hex_encode(st->gbl_orig, BW_GBL_RAW_SIZE, gbl_hex);

    fprintf(f, "BWLIMIT_STATE_V1\n");
    fprintf(f, "device=%d\n", dev);
    fprintf(f, "target=%d\n", st->target);
    fprintf(f, "limit=%u\n", st->limit);
    fprintf(f, "limit_requested=%u\n", st->limit_requested ? st->limit_requested : st->limit);
    fprintf(f, "bw_low=%u\n", st->bw_low);
    fprintf(f, "hardlimit=%d\n", st->hardlimit);
    fprintf(f, "die_type=%u\n", st->die_type);
    fprintf(f, "name=%s\n", st->name);
    fprintf(f, "applied_at=%s\n", st->applied_at);
    fprintf(f, "mata_orig=%s\n", mata_hex);
    fprintf(f, "gbl_orig=%s\n", gbl_hex);
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) {
        bw_err("cannot flush state %s: %s", tmp, strerror(errno));
        fclose(f);
        unlink(tmp);
        return -1;
    }
    fclose(f);
    if (rename(tmp, path) != 0) {
        bw_err("cannot commit state %s: %s", path, strerror(errno));
        unlink(tmp);
        return -1;
    }
    return 0;
}

static int state_read(const char *dir, int dev, state_t *st)
{
    char path[PATH_MAX];
    state_path(path, sizeof(path), dir, dev);
    FILE *f = fopen(path, "r");
    if (!f) return 0;

    memset(st, 0, sizeof(*st));
    char line[512];
    int version = 0;
    char mata_hex[2 * BW_MATA_RAW_SIZE + 1] = {0};
    char gbl_hex[2 * BW_GBL_RAW_SIZE + 1] = {0};

    while (fgets(line, sizeof(line), f)) {
        trim(line);
        if (!strcmp(line, "BWLIMIT_STATE_V1")) { version = 1; continue; }
        char *eq = strchr(line, '=');
        if (!eq) continue;
        *eq = '\0';
        const char *k = line;
        const char *v = eq + 1;
        if (!strcmp(k, "device")) st->device = atoi(v);
        else if (!strcmp(k, "target")) st->target = atoi(v);
        else if (!strcmp(k, "limit")) st->limit = (unsigned int)strtoul(v, NULL, 10);
        else if (!strcmp(k, "limit_requested")) st->limit_requested = (unsigned int)strtoul(v, NULL, 10);
        else if (!strcmp(k, "bw_low")) st->bw_low = (unsigned int)strtoul(v, NULL, 10);
        else if (!strcmp(k, "hardlimit")) st->hardlimit = atoi(v);
        else if (!strcmp(k, "die_type")) st->die_type = (unsigned int)strtoul(v, NULL, 10);
        else if (!strcmp(k, "name")) snprintf(st->name, sizeof(st->name), "%s", v);
        else if (!strcmp(k, "applied_at")) snprintf(st->applied_at, sizeof(st->applied_at), "%s", v);
        else if (!strcmp(k, "mata_orig")) snprintf(mata_hex, sizeof(mata_hex), "%s", v);
        else if (!strcmp(k, "gbl_orig")) snprintf(gbl_hex, sizeof(gbl_hex), "%s", v);
    }
    fclose(f);

    if (!version) return -1;
    if (hex_decode(mata_hex, st->mata_orig, BW_MATA_RAW_SIZE) != 0 ||
        hex_decode(gbl_hex, st->gbl_orig, BW_GBL_RAW_SIZE) != 0) {
        bw_err("state %s is corrupt (bad hex payload)", path);
        return -1;
    }
    st->have = 1;
    if (!st->limit_requested) st->limit_requested = st->limit;
    if (st->device == 0 && dev != 0) st->device = dev;
    return 1;
}

static void state_remove(const char *dir, int dev)
{
    char path[PATH_MAX];
    state_path(path, sizeof(path), dir, dev);
    if (unlink(path) != 0 && errno != ENOENT) {
        bw_warn("cannot remove state %s: %s", path, strerror(errno));
    }
}

/* ------------------------------------------------------------------ */
/* device selection                                                    */
/* ------------------------------------------------------------------ */

static int fill_devices(const opts_t *o, int *ids, int max_ids,
                        char *err, size_t errsz)
{
    int count = 0;
    if (qos_device_count(&count) != 0) {
        snprintf(err, errsz, "%s", qos_last_error());
        return -1;
    }
    if (o->all_devices) {
        if (count > max_ids) count = max_ids;
        for (int i = 0; i < count; i++) ids[i] = i;
        return count;
    }
    if (!o->devices[0]) {
        snprintf(err, errsz, "no devices selected (use --devices 0 or --all)");
        return -1;
    }
    return parse_devices(o->devices, ids, max_ids, count, err, errsz);
}

/* ------------------------------------------------------------------ */
/* apply / restore                                                     */
/* ------------------------------------------------------------------ */

static void print_mata(const char *prefix, const bw_mata_info *m)
{
    info("%s target=%d bw_high=%u GB/s bw_low=%u hardlimit=%d name='%s' die_type=%u",
         prefix, m->mpamid, m->bw_high, m->bw_low, m->hardlimit,
         m->name, m->die_type);
}

static void print_gbl(const char *prefix, const bw_gbl_info *g)
{
    info("%s enable=%u auto_fuse_en=%u fuse_mode=%u subtype=%u retry=%u/%u",
         prefix, g->enable, g->autoqos_fuse_en, g->mpamqos_fuse_mode,
         g->mpam_subtype, g->retry_start, g->retry_stop);
}

static int apply_one(int dev, const opts_t *o)
{
    unsigned char orig_mata[BW_MATA_RAW_SIZE];
    unsigned char orig_gbl[BW_GBL_RAW_SIZE];
    unsigned char new_mata[BW_MATA_RAW_SIZE];
    unsigned char new_gbl[BW_GBL_RAW_SIZE];

    if (qos_get_mata_raw(dev, o->target, orig_mata) != 0) {
        bw_err("dev %d: %s", dev, qos_last_error());
        return -1;
    }
    if (qos_get_gbl_raw(dev, orig_gbl) != 0) {
        bw_err("dev %d: %s (refusing to modify without a restorable snapshot)", dev,
             qos_last_error());
        return -1;
    }

    /*
     * The MATA bandwidth register has a 4 GB/s step and the driver floors
     * the requested value (1638 -> 1636, 1002 -> 1000, 4090 -> 4088).
     * Quantise down ourselves so the state and read-back agree; --granularity 1
     * disables this for a platform with a finer register.
     */
    unsigned int gran = o->granularity ? o->granularity : 1u;
    unsigned int limit = (o->limit / gran) * gran;
    unsigned int bw_low = (o->bw_low / gran) * gran;
    if (limit < gran) {
        bw_err("dev %d: --limit %u is below the minimum representable value %u GB/s",
               dev, o->limit, gran);
        return -1;
    }
    if (bw_low > limit) {
        bw_err("dev %d: --bw-min %u is above the applied limit %u", dev, bw_low, limit);
        return -1;
    }
    if (limit != o->limit || bw_low != o->bw_low) {
        info("[dev %d] note: hardware granularity %u GB/s: requested limit=%u bw_min=%u "
             "-> applied limit=%u bw_min=%u",
             dev, gran, o->limit, o->bw_low, limit, bw_low);
    }

    qos_make_mata_raw(o->target, limit, bw_low, o->hardlimit, 0,
                      o->name, o->die_type, new_mata);
    qos_make_gbl_raw(1, o->auto_fuse, o->fuse_mode, o->mpam_subtype,
                     o->retry_start, o->retry_stop, new_gbl);

    bw_mata_info cur, want;
    qos_parse_mata(orig_mata, &cur);
    qos_parse_mata(new_mata, &want);

    if (o->dry_run) {
        info("[dry-run] dev %d target %d: %u -> %u GB/s (hardlimit %d -> %d)",
             dev, o->target, cur.bw_high, want.bw_high, cur.hardlimit, want.hardlimit);
        info("[dry-run]   original: bw_high=%u bw_low=%u hardlimit=%d name='%s'",
             cur.bw_high, cur.bw_low, cur.hardlimit, cur.name);
        info("[dry-run]   global  : enable=1 auto_fuse=%u fuse=%u subtype=%u retry=%u/%u",
             o->auto_fuse, o->fuse_mode, o->mpam_subtype,
             o->retry_start, o->retry_stop);
        return 0;
    }

    if (mkdir_p(o->state_dir) != 0) {
        bw_err("dev %d: cannot create state dir %s: %s", dev, o->state_dir, strerror(errno));
        return -1;
    }

    state_t st;
    memset(&st, 0, sizeof(st));
    st.target = o->target;
    st.limit = limit;
    st.limit_requested = o->limit;
    st.bw_low = bw_low;
    st.hardlimit = o->hardlimit;
    st.die_type = o->die_type;
    snprintf(st.name, sizeof(st.name), "%s", o->name);
    time_t now = time(NULL);
    strftime(st.applied_at, sizeof(st.applied_at), "%Y-%m-%dT%H:%M:%S%z", localtime(&now));
    memcpy(st.mata_orig, orig_mata, sizeof(orig_mata));
    memcpy(st.gbl_orig, orig_gbl, sizeof(orig_gbl));

    if (state_write(o->state_dir, dev, &st) != 0) {
        return -1;
    }

    if (!o->no_gbl && qos_set_gbl_raw(dev, new_gbl) != 0) {
        bw_err("dev %d: %s", dev, qos_last_error());
        state_remove(o->state_dir, dev);
        return -1;
    }
    if (qos_set_mata_raw(dev, o->target, new_mata) != 0) {
        bw_err("dev %d: %s", dev, qos_last_error());
        if (!o->no_gbl) (void)qos_set_gbl_raw(dev, orig_gbl);
        state_remove(o->state_dir, dev);
        return -1;
    }

    unsigned char check[BW_MATA_RAW_SIZE];
    bw_mata_info got;
    memset(&got, 0, sizeof(got));
    unsigned int delta = 0;
    if (qos_get_mata_raw(dev, o->target, check) != 0 ||
        qos_parse_mata(check, &got) != 0) {
        bw_err("dev %d: read-back failed; rolling back", dev);
        (void)qos_set_mata_raw(dev, o->target, orig_mata);
        if (!o->no_gbl) (void)qos_set_gbl_raw(dev, orig_gbl);
        state_remove(o->state_dir, dev);
        return -1;
    }
    delta = got.bw_high > limit ? got.bw_high - limit : limit - got.bw_high;
    if (delta > o->tolerance || got.hardlimit != (o->hardlimit ? 1 : 0)) {
        bw_err("dev %d: read-back verification failed (wanted %u/%d, got %u/%d, "
               "tolerance %u); rolling back",
             dev, limit, o->hardlimit, got.bw_high, got.hardlimit, o->tolerance);
        (void)qos_set_mata_raw(dev, o->target, orig_mata);
        if (!o->no_gbl) (void)qos_set_gbl_raw(dev, orig_gbl);
        state_remove(o->state_dir, dev);
        return -1;
    }
    if (delta) {
        bw_warn("dev %d: read-back %u GB/s differs from applied %u GB/s by %u "
                "(within tolerance %u)", dev, got.bw_high, limit, delta, o->tolerance);
    }

    if (limit != o->limit) {
        info("[dev %d] applied: target=%d limit=%u GB/s (requested %u) bw_low=%u "
             "hardlimit=%d name='%s'",
             dev, o->target, limit, o->limit, bw_low, o->hardlimit, got.name);
    } else {
        info("[dev %d] applied: target=%d limit=%u GB/s bw_low=%u hardlimit=%d name='%s'",
             dev, o->target, limit, bw_low, o->hardlimit, got.name);
    }
    info("         original: bw_high=%u bw_low=%u hardlimit=%d name='%s'",
         cur.bw_high, cur.bw_low, cur.hardlimit, cur.name);
    info("         state: %s/dev%d.state", o->state_dir, dev);
    return 0;
}

static int restore_one(int dev, const opts_t *o, int *had_state)
{
    state_t st;
    int r = state_read(o->state_dir, dev, &st);
    if (r < 0) {
        if (!o->force) return -1;
        bw_warn("dev %d: corrupt state ignored because --force was given", dev);
        state_remove(o->state_dir, dev);
        r = 0;
    }

    unsigned char mata[BW_MATA_RAW_SIZE];
    unsigned char gbl[BW_GBL_RAW_SIZE];
    int target = o->target;

    if (r > 0) {
        memcpy(mata, st.mata_orig, sizeof(mata));
        memcpy(gbl, st.gbl_orig, sizeof(gbl));
        target = st.target;
        if (had_state) *had_state = 1;
    } else if (o->force) {
        qos_make_mata_raw(o->target, DEFAULT_VENDOR_MAX, 0, 0, 0, "others", 0, mata);
        qos_make_gbl_raw(1, 1, 0, 0, 120, 0, gbl);
        if (had_state) *had_state = 0;
    } else {
        bw_err("dev %d: no saved state (use --force to restore safe defaults)", dev);
        return -1;
    }

    bw_mata_info m;
    qos_parse_mata(mata, &m);

    if (o->dry_run) {
        info("[dry-run] dev %d: would restore target=%d bw_high=%u hardlimit=%d%s",
             dev, target, m.bw_high, m.hardlimit, r > 0 ? "" : " (safe defaults)");
        return 0;
    }

    if (qos_set_mata_raw(dev, target, mata) != 0) {
        bw_err("dev %d: %s", dev, qos_last_error());
        return -1;
    }
    if (qos_set_gbl_raw(dev, gbl) != 0) {
        bw_err("dev %d: MATA restored (cap removed) but GBL restore failed: %s",
             dev, qos_last_error());
        return -1;
    }

    unsigned char check[BW_MATA_RAW_SIZE];
    bw_mata_info got;
    memset(&got, 0, sizeof(got));
    if (qos_get_mata_raw(dev, target, check) != 0 ||
        qos_parse_mata(check, &got) != 0 ||
        got.bw_high != m.bw_high || got.hardlimit != m.hardlimit) {
        bw_err("dev %d: restore read-back mismatch (wanted %u/%d, got %u/%d); state kept",
             dev, m.bw_high, m.hardlimit, got.bw_high, got.hardlimit);
        return -1;
    }

    if (r > 0) state_remove(o->state_dir, dev);
    info("[dev %d] restored: target=%d bw_high=%u bw_low=%u hardlimit=%d name='%s'%s",
         dev, target, got.bw_high, got.bw_low, got.hardlimit, got.name,
         r > 0 ? "" : " (safe defaults)");
    return 0;
}

/* ------------------------------------------------------------------ */
/* commands                                                            */
/* ------------------------------------------------------------------ */

static int cmd_list(const opts_t *o)
{
    int count = 0;
    if (qos_device_count(&count) != 0) {
        bw_err("%s", qos_last_error());
        return 1;
    }
    if (o->json) {
        printf("{\"device_count\":%d,\"devices\":[", count);
    } else {
        info("DSMI devices: %d", count);
    }
    for (int i = 0; i < count; i++) {
        char type[64] = "?", name[64] = "?", ver[64] = "?";
        if (qos_chip_info(i, type, sizeof(type), name, sizeof(name), ver, sizeof(ver)) != 0) {
            snprintf(type, sizeof(type), "?");
        }
        if (o->json) {
            if (i) printf(",");
            printf("{\"id\":%d,\"chip_type\":\"%s\",\"chip_name\":\"%s\",\"chip_ver\":\"%s\"}",
                   i, type, name, ver);
        } else {
            info("  dev %d: %s/%s/%s", i, type, name, ver);
        }
    }
    if (o->json) printf("]}\n");
    return 0;
}

static int cmd_show(const opts_t *o)
{
    int ids[64];
    char err[256];
    int n = fill_devices(o, ids, 64, err, sizeof(err));
    if (n < 0) {
        if (!o->devices[0] && !o->all_devices) {
            int count = 0;
            if (qos_device_count(&count) == 0) {
                n = count > 64 ? 64 : count;
                for (int i = 0; i < n; i++) ids[i] = i;
            }
        }
        if (n < 0) {
            bw_err("%s", err);
            return 2;
        }
    }

    int first_json = 1;
    if (o->json) printf("{\"devices\":[");
    for (int k = 0; k < n; k++) {
        int dev = ids[k];
        unsigned char gbl_raw[BW_GBL_RAW_SIZE];
        bw_gbl_info g;
        if (qos_get_gbl_raw(dev, gbl_raw) != 0) {
            bw_err("dev %d: %s", dev, qos_last_error());
            return 1;
        }
        qos_parse_gbl(gbl_raw, &g);

        if (o->json) {
            if (!first_json) printf(",");
            first_json = 0;
            printf("{\"device\":%d,\"gbl\":{\"enable\":%u,\"auto_fuse_en\":%u,"
                   "\"fuse_mode\":%u,\"subtype\":%u,\"retry_start\":%u,\"retry_stop\":%u},"
                   "\"mata\":[",
                   dev, g.enable, g.autoqos_fuse_en, g.mpamqos_fuse_mode,
                   g.mpam_subtype, g.retry_start, g.retry_stop);
        } else {
            info("dev %d:", dev);
            print_gbl("  gbl", &g);
        }

        int tlo = o->all_targets ? 0 : o->target;
        int thi = o->all_targets ? 15 : o->target;
        int first_m = 1;
        for (int t = tlo; t <= thi; t++) {
            unsigned char raw[BW_MATA_RAW_SIZE];
            bw_mata_info m;
            if (qos_get_mata_raw(dev, t, raw) != 0) {
                if (o->verbose) bw_warn("dev %d target %d: %s", dev, t, qos_last_error());
                continue;
            }
            qos_parse_mata(raw, &m);
            if (o->json) {
                if (!first_m) printf(",");
                first_m = 0;
                printf("{\"target\":%d,\"bw_high\":%u,\"bw_low\":%u,\"hardlimit\":%d,"
                       "\"name\":\"%s\",\"die_type\":%u}",
                       m.mpamid, m.bw_high, m.bw_low, m.hardlimit, m.name, m.die_type);
            } else {
                print_mata("  mata", &m);
            }
        }
        if (o->json) printf("]}");
    }
    if (o->json) printf("]}\n");
    return 0;
}

static int cmd_status(const opts_t *o)
{
    int ids[64];
    char err[256];
    int n = fill_devices(o, ids, 64, err, sizeof(err));
    if (n < 0) {
        if (!o->devices[0] && !o->all_devices) {
            int count = 0;
            if (qos_device_count(&count) == 0) {
                n = count > 64 ? 64 : count;
                for (int i = 0; i < n; i++) ids[i] = i;
            }
        }
        if (n < 0) {
            bw_err("%s", err);
            return 2;
        }
    }

    int first = 1;
    if (o->json) printf("{\"devices\":[");
    for (int k = 0; k < n; k++) {
        int dev = ids[k];
        state_t st;
        int sr = state_read(o->state_dir, dev, &st);
        if (sr < 0) {
            bw_warn("dev %d: corrupt state file; treating as not limited", dev);
            sr = 0;
        }
        unsigned char raw[BW_MATA_RAW_SIZE];
        bw_mata_info m;
        int target = (sr > 0) ? st.target : 0;
        int gr = qos_get_mata_raw(dev, target, raw);
        if (gr == 0) qos_parse_mata(raw, &m);

        if (o->json) {
            if (!first) printf(",");
            first = 0;
            printf("{\"device\":%d,\"state\":%s", dev, sr > 0 ? "true" : "false");
            if (sr > 0) {
                printf(",\"target\":%d,\"limit\":%u,\"limit_requested\":%u,"
                       "\"hardlimit\":%d,\"applied_at\":\"%s\"",
                       st.target, st.limit, st.limit_requested, st.hardlimit, st.applied_at);
            }
            if (gr == 0) {
                printf(",\"current\":{\"target\":%d,\"bw_high\":%u,\"hardlimit\":%d,\"name\":\"%s\"}",
                       m.mpamid, m.bw_high, m.hardlimit, m.name);
            }
            printf("}");
        } else {
            if (sr > 0) {
                if (st.limit_requested && st.limit_requested != st.limit) {
                    info("dev %d: APPLIED target=%d limit=%u GB/s (requested %u) "
                         "hardlimit=%d at %s",
                         dev, st.target, st.limit, st.limit_requested,
                         st.hardlimit, st.applied_at);
                } else {
                    info("dev %d: APPLIED target=%d limit=%u GB/s hardlimit=%d at %s",
                         dev, st.target, st.limit, st.hardlimit, st.applied_at);
                }
            } else {
                info("dev %d: no saved state (not limited by bwlimit)", dev);
            }
            if (gr == 0) {
                print_mata("  current", &m);
            } else {
                bw_warn("dev %d: cannot read MATA target %d: %s", dev, target, qos_last_error());
            }
        }
    }
    if (o->json) printf("]}\n");
    return 0;
}

static int cmd_apply(const opts_t *o)
{
    if (!o->limit) {
        bw_err("apply requires --limit (e.g. --limit 1024 or --limit 2T)");
        return 2;
    }
    if (o->bw_low > o->limit) {
        bw_err("--bw-min (%u) must be <= --limit (%u)", o->bw_low, o->limit);
        return 2;
    }
    if (o->target < 0 || o->target > BW_MAX_TARGET) {
        bw_err("--target must be 0..%d", BW_MAX_TARGET);
        return 2;
    }
    if (o->hardlimit != 0 && o->hardlimit != 1) {
        bw_err("--hardlimit must be 0 or 1");
        return 2;
    }
    if (o->fuse_mode > 2) {
        bw_err("--fuse-mode must be 0, 1 or 2");
        return 2;
    }
    if (o->auto_fuse > 1) {
        bw_err("--auto-fuse must be 0 or 1");
        return 2;
    }
    if (!o->name[0] || strlen(o->name) > 15 || strpbrk(o->name, "\r\n=")) {
        bw_err("--name must be 1..15 characters without CR/LF/'='");
        return 2;
    }
    if (o->granularity == 0) {
        bw_err("--granularity must be >= 1");
        return 2;
    }

    int ids[64];
    char err[256];
    int n = fill_devices(o, ids, 64, err, sizeof(err));
    if (n < 0) {
        bw_err("%s", err);
        return 2;
    }
    if (!o->dry_run) {
        info("WARNING: writing hardware QoS/MATA registers is card-wide and affects "
             "all processes on the selected device(s).");
        info("         Restore with: bwlimit restore --devices <list>");
    }

    int applied[64];
    int na = 0;
    int rc = 0;
    for (int k = 0; k < n; k++) {
        int dev = ids[k];
        if (!o->force) {
            state_t st;
            int sr = state_read(o->state_dir, dev, &st);
            if (sr < 0) {
                bw_err("dev %d: state is corrupt/unrecognized; use --force to reset", dev);
                rc = 1;
                break;
            }
            if (sr > 0) {
                bw_err("dev %d: already limited (state exists; use --force or "
                     "`bwlimit restore --devices %d`)", dev, dev);
                rc = 1;
                break;
            }
        } else if (!o->dry_run) {
            state_t st;
            int sr = state_read(o->state_dir, dev, &st);
            if (sr < 0) {
                bw_warn("dev %d: corrupt state ignored because --force was given", dev);
                state_remove(o->state_dir, dev);
                sr = 0;
            }
            if (sr > 0) {
                bw_warn("dev %d: --force: restoring the previous state first", dev);
                int had = 0;
                if (restore_one(dev, o, &had) != 0) {
                    bw_err("dev %d: cannot restore previous state; aborting", dev);
                    rc = 1;
                    break;
                }
            }
        }

        if (apply_one(dev, o) != 0) {
            rc = 1;
            if (!o->keep_going) break;
        } else if (!o->dry_run) {
            applied[na++] = dev;
        }
    }

    if (rc != 0 && !o->dry_run && !o->keep_going) {
        for (int i = 0; i < na; i++) {
            bw_warn("rolling back dev %d", applied[i]);
            int had = 0;
            (void)restore_one(applied[i], o, &had);
        }
    }
    if (o->json) {
        printf("{\"applied\":%s,\"devices\":[", rc == 0 ? "true" : "false");
        for (int i = 0; i < na; i++) printf("%s%d", i ? "," : "", applied[i]);
        printf("]}\n");
    }
    return rc;
}

static int cmd_restore(const opts_t *o)
{
    int ids[64];
    char err[256];
    int n = fill_devices(o, ids, 64, err, sizeof(err));
    if (n < 0) {
        bw_err("%s", err);
        return 2;
    }

    int rc = 0, restored = 0, skipped = 0;
    for (int k = 0; k < n; k++) {
        int dev = ids[k];
        state_t st;
        int sr = state_read(o->state_dir, dev, &st);
        if (sr < 0) {
            if (!o->force) {
                bw_warn("dev %d: corrupt/unrecognized state; use --force to reset", dev);
                rc = 1;
                continue;
            }
            bw_warn("dev %d: corrupt state ignored because --force was given", dev);
            state_remove(o->state_dir, dev);
            sr = 0;
        }
        if (sr == 0 && !o->force) {
            bw_warn("dev %d: no saved state; skipped (use --force for safe defaults)", dev);
            skipped++;
            continue;
        }
        int had = 0;
        if (restore_one(dev, o, &had) != 0) {
            rc = 1;
        } else {
            restored++;
        }
    }
    if (o->json) {
        printf("{\"ok\":%s,\"restored\":%d,\"skipped\":%d}\n",
               rc == 0 ? "true" : "false", restored, skipped);
    }
    return rc;
}

static int cmd_master(const opts_t *o)
{
    int ids[64];
    char err[256];
    int n;
    int count = 0;
    if (qos_device_count(&count) != 0) {
        bw_err("%s", qos_last_error());
        return 1;
    }
    n = parse_devices(o->devices[0] ? o->devices : "0", ids, 64, count, err, sizeof(err));
    if (n != 1) {
        bw_err("master requires exactly one device (--devices N)");
        return 2;
    }
    int dev = ids[0];
    if (o->master < 0 || o->master >= BW_MAX_MASTERS) {
        bw_err("--master must be 0..%d", BW_MAX_MASTERS - 1);
        return 2;
    }

    unsigned char raw[BW_MASTER_RAW_SIZE];
    if (qos_get_master_raw(dev, o->master, raw) != 0) {
        bw_err("dev %d: %s", dev, qos_last_error());
        return 1;
    }
    bw_master_info mi;
    qos_parse_master(raw, &mi);

    if (o->get) {
        info("dev %d master %d: mpamid=%d qos=%d pmg=%d bitmap=%llx/%llx/%llx/%llx mode=%u",
             dev, mi.master, mi.mpamid, mi.qos, mi.pmg,
             mi.bitmap[0], mi.bitmap[1], mi.bitmap[2], mi.bitmap[3], mi.mode);
        return 0;
    }

    if (o->mpamid >= 0) mi.mpamid = o->mpamid;
    if (o->qos >= 0) mi.qos = o->qos;
    if (o->pmg >= 0) mi.pmg = o->pmg;
    if (o->mode >= 0) mi.mode = (unsigned int)o->mode;
    if (o->bitmap != 0) mi.bitmap[0] = o->bitmap;

    qos_make_master_info_raw(&mi, raw);
    if (o->dry_run) {
        info("[dry-run] dev %d master %d: mpamid=%d qos=%d pmg=%d bitmap=%llx mode=%u",
             dev, mi.master, mi.mpamid, mi.qos, mi.pmg, mi.bitmap[0], mi.mode);
        return 0;
    }
    if (qos_set_master_raw(dev, o->master, raw) != 0) {
        bw_err("dev %d: %s", dev, qos_last_error());
        bw_err("hint: master-QoS writes usually require running on the host "
             "(npu-smi/qos_tool), not inside a container");
        return 1;
    }
    info("dev %d master %d updated (set succeeded)", dev, o->master);
    return 0;
}

/* ------------------------------------------------------------------ */
/* usage / main                                                        */
/* ------------------------------------------------------------------ */

static void usage(FILE *f)
{
    fprintf(f,
"bwlimit %s - Ascend HBM bandwidth limiter (DSMI QoS/MATA)\n"
"\n"
"Usage:\n"
"  bwlimit list [--json]\n"
"  bwlimit show    [--devices 0,1 | --all] [--target N | --all-targets] [--json]\n"
"  bwlimit status  [--devices 0,1 | --all] [--json]\n"
"  bwlimit apply   (--devices 0,1 | --all) --limit 2T [options]\n"
"  bwlimit restore (--devices 0,1 | --all) [--force] [--dry-run]\n"
"  bwlimit master --devices N --master M [--get] [--mpamid P] [--qos Q]\n"
"                  [--pmg G] [--bitmap HEX] [--mode M] [--dry-run]\n"
"\n"
"Apply options:\n"
"  -d, --devices LIST     device ids: 0,1,2 or 0-3\n"
"      --all              all DSMI devices\n"
"  -l, --limit VALUE      read-bandwidth cap: 4092, 2048G, 2T (plain = GB/s)\n"
"  -t, --target N         MATA target/mpamid 0..63 (default 0 = OTHERS)\n"
"      --bw-min VALUE     bw_low watermark (default 0)\n"
"      --hardlimit 0|1    hardware hard limit (default 1; 0 disables enforcement)\n"
"      --name NAME        target name (default others; driver prefixes 'N:')\n"
"      --die-type N       die selector (default 0)\n"
"      --granularity N    bandwidth register step in GB/s (default 4; 1=no rounding)\n"
"      --tolerance N      accepted read-back delta in GB/s (default 4)\n"
"      --fuse-mode N      global mpamqos_fuse_mode 0/1/2 (default 2 = replace)\n"
"      --auto-fuse 0|1    global autoqos_fuse_en (default 0 = enable)\n"
"      --retry A,B        global retry watermarks, 64..146 (default 120,146)\n"
"      --no-gbl           do not touch global QoS (debug only; usually no effect)\n"
"  -f, --force            replace an existing state / restore before re-apply\n"
"  -n, --dry-run          print the plan without writing hardware\n"
"      --keep-going       continue with remaining devices after a failure\n"
"      --state-dir DIR    state directory (default $BWLIMIT_HOME/state)\n"
"  -v, --verbose          verbose output\n"
"      --json             machine-readable output\n"
"  -h, --help             this help\n"
"  -V, --version          version\n"
"\n"
"Semantics:\n"
"  * bw_high is the MATA read-path watermark in GB/s.  Read-only kernels are\n"
"    capped close to the configured value; write-heavy kernels can see up to\n"
"    ~2x because the write path has a separate watermark.  Measure your own\n"
"    workload with tools/bw_probe.py and adjust --limit if needed.\n"
"  * apply saves the original MATA+global config under <state-dir>/devN.state;\n"
"    restore writes those exact 48-byte structs back.  If the tool is killed,\n"
"    run `bwlimit restore --devices N` to recover.\n"
"  * The vendor marks 4092 GB/s as 'unlimited' (bwMax).  Settings are not\n"
"    persistent across device reboot.\n",
            BWLIMIT_VERSION);
}

static struct option long_opts[] = {
    {"help",        no_argument,       0, 'h'},
    {"version",     no_argument,       0, 'V'},
    {"verbose",     no_argument,       0, 'v'},
    {"json",        no_argument,       0, 1000},
    {"devices",     required_argument, 0, 'd'},
    {"all",         no_argument,       0, 1001},
    {"limit",       required_argument, 0, 'l'},
    {"target",      required_argument, 0, 't'},
    {"bw-min",      required_argument, 0, 1002},
    {"hardlimit",   required_argument, 0, 1003},
    {"name",        required_argument, 0, 1004},
    {"die-type",    required_argument, 0, 1005},
    {"fuse-mode",   required_argument, 0, 1006},
    {"auto-fuse",   required_argument, 0, 1007},
    {"retry",       required_argument, 0, 1008},
    {"no-gbl",      no_argument,       0, 1009},
    {"force",       no_argument,       0, 'f'},
    {"dry-run",     no_argument,       0, 'n'},
    {"state-dir",   required_argument, 0, 1010},
    {"all-targets", no_argument,       0, 1011},
    {"keep-going",  no_argument,       0, 1012},
    {"master",      required_argument, 0, 1013},
    {"mpamid",      required_argument, 0, 1014},
    {"qos",         required_argument, 0, 1015},
    {"pmg",         required_argument, 0, 1016},
    {"bitmap",      required_argument, 0, 1017},
    {"mode",        required_argument, 0, 1018},
    {"get",         no_argument,       0, 1019},
    {"granularity", required_argument, 0, 1020},
    {"tolerance",   required_argument, 0, 1021},
    {0, 0, 0, 0}
};

int bwqos_main(int argc, char **argv)
{
    opts_t o;
    memset(&o, 0, sizeof(o));
    o.target = 0;
    o.hardlimit = 1;
    o.granularity = 4;
    o.tolerance = 4;
    o.fuse_mode = 2;
    o.auto_fuse = 0;
    o.retry_start = DEFAULT_RETRY_START;
    o.retry_stop = DEFAULT_RETRY_STOP;
    o.mpam_subtype = 0;
    o.master = -1;
    o.mpamid = -1;
    o.qos = -1;
    o.pmg = -1;
    o.mode = -1;
    snprintf(o.name, sizeof(o.name), "%s", "others");
    default_state_dir(o.state_dir, sizeof(o.state_dir));

    if (argc < 2) {
        usage(stderr);
        return 2;
    }
    if (!strcmp(argv[1], "-h") || !strcmp(argv[1], "--help") || !strcmp(argv[1], "help")) {
        usage(stdout);
        return 0;
    }
    if (!strcmp(argv[1], "-V") || !strcmp(argv[1], "--version") || !strcmp(argv[1], "version")) {
        printf("bwlimit %s\n", BWLIMIT_VERSION);
        return 0;
    }

    const char *cmd = argv[1];
    int argc2 = argc - 1;
    char **argv2 = argv + 1;

    int opt;
    int long_index = 0;
    char err[256];
    opterr = 0;
    optind = 1;
    while ((opt = getopt_long(argc2, argv2, "hd:l:t:fnvV", long_opts, &long_index)) != -1) {
        switch (opt) {
        case 'h': usage(stdout); return 0;
        case 'V': printf("bwlimit %s\n", BWLIMIT_VERSION); return 0;
        case 'v': o.verbose = 1; break;
        case 'f': o.force = 1; break;
        case 'n': o.dry_run = 1; break;
        case 'd': snprintf(o.devices, sizeof(o.devices), "%s", optarg); break;
        case 'l':
            if (parse_bw(optarg, &o.limit, err, sizeof(err)) != 0) {
                bw_err("%s", err);
                return 2;
            }
            break;
        case 't': o.target = atoi(optarg); break;
        case 1000: o.json = 1; break;
        case 1001: o.all_devices = 1; break;
        case 1002:
            if (parse_bw(optarg, &o.bw_low, err, sizeof(err)) != 0) {
                bw_err("%s", err);
                return 2;
            }
            break;
        case 1003: o.hardlimit = atoi(optarg); break;
        case 1004: snprintf(o.name, sizeof(o.name), "%s", optarg); break;
        case 1005: o.die_type = (unsigned int)strtoul(optarg, NULL, 10); break;
        case 1006: o.fuse_mode = (unsigned int)strtoul(optarg, NULL, 10); break;
        case 1007: o.auto_fuse = (unsigned int)strtoul(optarg, NULL, 10); break;
        case 1008:
            if (parse_retry(optarg, &o.retry_start, &o.retry_stop, err, sizeof(err)) != 0) {
                bw_err("%s", err);
                return 2;
            }
            break;
        case 1009: o.no_gbl = 1; break;
        case 1010: snprintf(o.state_dir, sizeof(o.state_dir), "%s", optarg); break;
        case 1011: o.all_targets = 1; break;
        case 1012: o.keep_going = 1; break;
        case 1013: o.master = atoi(optarg); break;
        case 1014: o.mpamid = atoi(optarg); break;
        case 1015: o.qos = atoi(optarg); break;
        case 1016: o.pmg = atoi(optarg); break;
        case 1017: o.bitmap = strtoull(optarg, NULL, 0); break;
        case 1018: o.mode = atoi(optarg); break;
        case 1019: o.get = 1; break;
        case 1020: o.granularity = (unsigned int)strtoul(optarg, NULL, 10); break;
        case 1021: o.tolerance = (unsigned int)strtoul(optarg, NULL, 10); break;
        case '?':
        default:
            bw_err("unknown option '%s' (see --help)", argv2[optind - 1]);
            return 2;
        }
    }
    if (optind < argc2) {
        bw_err("unexpected argument '%s'", argv2[optind]);
        return 2;
    }

    if (qos_init(err, sizeof(err)) != 0) {
        bw_err("%s", err);
        return 1;
    }

    if (!strcmp(cmd, "list"))    return cmd_list(&o);
    if (!strcmp(cmd, "show"))    return cmd_show(&o);
    if (!strcmp(cmd, "status"))  return cmd_status(&o);
    if (!strcmp(cmd, "apply"))   return cmd_apply(&o);
    if (!strcmp(cmd, "restore")) return cmd_restore(&o);
    if (!strcmp(cmd, "master"))  return cmd_master(&o);

    bw_err("unknown command '%s'", cmd);
    usage(stderr);
    return 2;
}
