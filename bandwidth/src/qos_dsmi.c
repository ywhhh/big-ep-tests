/*
 * qos_dsmi.c - runtime binding to the Ascend DSMI QoS/MATA interface.
 *
 * Verified on: Ascend 950DT (9582), driver 25.1.rc2, CANN 9.2.
 *
 * Command layout used here (reverse engineered from the vendor headers and
 * confirmed by get/set round-trips on npu0):
 *   dsmi_set_device_info(dev, DSMI_MAIN_CMD_QOS(=13), sub_cmd, buf, size)
 *     sub_cmd = (target << 8) | DSMI_QOS_SUB_MATA_CONFIG(0)
 *     buf     = struct qos_mata_config   (48 bytes, exact size required)
 *     sub_cmd = DSMI_QOS_SUB_GLOBAL_CONFIG(3), 48-byte qos_gbl_config
 *   dsmi_get_device_info(...) uses the same sub_cmd and an exact 48-byte
 *   in/out size; a larger buffer is rejected by the driver.
 */
#define _GNU_SOURCE
#include "qos_dsmi.h"

#include <dlfcn.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "dsmi_common_interface.h"

typedef int (*fn_get_count)(int *);
typedef int (*fn_get_chip)(int, struct dsmi_chip_info_stru *);
typedef int (*fn_get_info)(unsigned int, DSMI_MAIN_CMD, unsigned int, void *, unsigned int *);
typedef int (*fn_set_info)(unsigned int, DSMI_MAIN_CMD, unsigned int, const void *, unsigned int);

static void *g_lib;
static fn_get_count p_get_count;
static fn_get_chip  p_get_chip;
static fn_get_info  p_get_info;
static fn_set_info  p_set_info;
static char g_err[1024];

const char *qos_last_error(void)
{
    return g_err[0] ? g_err : "unknown error";
}

static void set_err(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof(g_err), fmt, ap);
    va_end(ap);
}

static int file_readable(const char *p)
{
    return p && *p && access(p, R_OK) == 0;
}

static void preload_global(const char *path)
{
    if (file_readable(path)) {
        /* Ignore failures: the main dlopen reports the real error. */
        (void)dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    }
}

static void preload_driver_deps(const char *driver_dir, const char *common_dir)
{
    char p[PATH_MAX];

    /* libc_sec.so is needed by both libascend_hal and libdrvdsmi_host. */
    if (common_dir && *common_dir) {
        snprintf(p, sizeof(p), "%s/libc_sec.so", common_dir);
        preload_global(p);
    }
    /* libascend_hal.so is needed by libdrvdsmi_host. */
    if (driver_dir && *driver_dir) {
        snprintf(p, sizeof(p), "%s/libascend_hal.so", driver_dir);
        preload_global(p);
    }
}

static void *try_dlopen(const char *path, char *why, size_t why_len)
{
    dlerror();
    void *h = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        const char *e = dlerror();
        snprintf(why, why_len, "%s: %s", path, e ? e : "dlopen failed");
    }
    return h;
}

int qos_init(char *err, size_t errsz)
{
    if (g_lib) {
        return 0;
    }

    const char *env_home = getenv("ASCEND_HOME_PATH");
    const char *env_toolkit = getenv("ASCEND_TOOLKIT_HOME");
    const char *env_lib = getenv("DSMI_LIB");

    char driver_dirs[6][PATH_MAX];
    int nd = 0;

    if (env_home && *env_home) {
        snprintf(driver_dirs[nd++], PATH_MAX, "%s/driver/lib64/driver", env_home);
    }
    if (env_toolkit && *env_toolkit) {
        snprintf(driver_dirs[nd++], PATH_MAX, "%s/driver/lib64/driver", env_toolkit);
    }
    snprintf(driver_dirs[nd++], PATH_MAX, "%s", "/usr/local/Ascend/driver/lib64/driver");
    snprintf(driver_dirs[nd++], PATH_MAX, "%s", "/usr/local/Ascend/latest/driver/lib64/driver");

    char common_dirs[4][PATH_MAX];
    int nc = 0;
    if (env_home && *env_home) {
        snprintf(common_dirs[nc++], PATH_MAX, "%s/driver/lib64/common", env_home);
    }
    snprintf(common_dirs[nc++], PATH_MAX, "%s", "/usr/local/Ascend/driver/lib64/common");
    snprintf(common_dirs[nc++], PATH_MAX, "%s", "/usr/local/Ascend/latest/driver/lib64/common");

    for (int i = 0; i < nd; i++) {
        for (int j = 0; j < nc; j++) {
            preload_driver_deps(driver_dirs[i], common_dirs[j]);
        }
    }

    char why[PATH_MAX * 2];
    why[0] = '\0';

    if (env_lib && *env_lib) {
        g_lib = try_dlopen(env_lib, why, sizeof(why));
    }
    if (!g_lib) {
        g_lib = try_dlopen("libdrvdsmi_host.so", why, sizeof(why));
    }
    for (int i = 0; !g_lib && i < nd; i++) {
        char p[PATH_MAX];
        snprintf(p, sizeof(p), "%s/libdrvdsmi_host.so", driver_dirs[i]);
        g_lib = try_dlopen(p, why, sizeof(why));
    }

    if (!g_lib) {
        set_err("cannot load libdrvdsmi_host.so (%s). "
                "Try: export LD_LIBRARY_PATH=/usr/local/Ascend/driver/lib64/driver:"
                "/usr/local/Ascend/driver/lib64/common:$LD_LIBRARY_PATH, "
                "or set DSMI_LIB=/path/to/libdrvdsmi_host.so", why);
        if (err && errsz) snprintf(err, errsz, "%s", g_err);
        return -1;
    }

#define RESOLVE(var, name)                                                    \
    do {                                                                      \
        *(void **)(&var) = dlsym(g_lib, name);                                \
        if (!var) {                                                           \
            set_err("dlsym(%s) failed: %s", name, dlerror());                 \
            if (err && errsz) snprintf(err, errsz, "%s", g_err);              \
            return -1;                                                        \
        }                                                                     \
    } while (0)

    RESOLVE(p_get_count, "dsmi_get_device_count");
    RESOLVE(p_get_chip, "dsmi_get_chip_info");
    RESOLVE(p_get_info, "dsmi_get_device_info");
    RESOLVE(p_set_info, "dsmi_set_device_info");
#undef RESOLVE

    return 0;
}

int qos_device_count(int *count)
{
    if (!p_get_count) {
        set_err("qos_init() not called");
        return -1;
    }
    int r = p_get_count(count);
    if (r != 0) {
        set_err("dsmi_get_device_count failed: ret=%d", r);
        return -1;
    }
    return 0;
}

int qos_chip_info(int dev, char *type, size_t type_len,
                  char *name, size_t name_len,
                  char *ver, size_t ver_len)
{
    if (!p_get_chip) {
        set_err("qos_init() not called");
        return -1;
    }
    struct dsmi_chip_info_stru ci;
    memset(&ci, 0, sizeof(ci));
    int r = p_get_chip(dev, &ci);
    if (r != 0) {
        set_err("dsmi_get_chip_info(dev=%d) failed: ret=%d", dev, r);
        return -1;
    }
    if (type && type_len) snprintf(type, type_len, "%s", (char *)ci.chip_type);
    if (name && name_len) snprintf(name, name_len, "%s", (char *)ci.chip_name);
    if (ver && ver_len)   snprintf(ver, ver_len, "%s", (char *)ci.chip_ver);
    return 0;
}

/* ------------------------------------------------------------------ */
/* MATA target                                                         */
/* ------------------------------------------------------------------ */

int qos_get_mata_raw(int dev, int target, unsigned char raw[BW_MATA_RAW_SIZE])
{
    if (target < 0 || target > BW_MAX_TARGET) {
        set_err("target %d out of range 0..%d", target, BW_MAX_TARGET);
        return -1;
    }
    struct qos_mata_config c;
    memset(&c, 0, sizeof(c));
    unsigned int sz = (unsigned int)sizeof(c);
    unsigned int sub = DSMI_QOS_SUB_CMD_MAKE((unsigned int)target, DSMI_QOS_SUB_MATA_CONFIG);
    int r = p_get_info((unsigned int)dev, DSMI_MAIN_CMD_QOS, sub, &c, &sz);
    if (r != 0) {
        set_err("get MATA dev=%d target=%d failed: ret=%d", dev, target, r);
        return -1;
    }
    if (sz != sizeof(c)) {
        set_err("get MATA dev=%d target=%d returned size %u (expected %zu)",
                dev, target, sz, sizeof(c));
        return -1;
    }
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_set_mata_raw(int dev, int target, const unsigned char raw[BW_MATA_RAW_SIZE])
{
    if (target < 0 || target > BW_MAX_TARGET) {
        set_err("target %d out of range 0..%d", target, BW_MAX_TARGET);
        return -1;
    }
    struct qos_mata_config c;
    memcpy(&c, raw, sizeof(c));
    c.name[sizeof(c.name) - 1] = '\0';

    /*
     * The driver stores the name as "<mpamid>:<name>".  When restoring a raw
     * snapshot that already contains the prefix, strip it first; otherwise
     * repeated apply/restore cycles accumulate "0:0:0:...".
     */
    for (;;) {
        char *colon = strchr(c.name, ':');
        if (!colon || colon == c.name) break;
        int digits_only = 1;
        for (char *p = c.name; p < colon; p++) {
            if (!isdigit((unsigned char)*p)) { digits_only = 0; break; }
        }
        if (!digits_only) break;
        memmove(c.name, colon + 1, strlen(colon + 1) + 1);
    }

    unsigned int sub = DSMI_QOS_SUB_CMD_MAKE((unsigned int)target, DSMI_QOS_SUB_MATA_CONFIG);
    int r = p_set_info((unsigned int)dev, DSMI_MAIN_CMD_QOS, sub, &c, (unsigned int)sizeof(c));
    if (r != 0) {
        set_err("set MATA dev=%d target=%d failed: ret=%d", dev, target, r);
        return -1;
    }
    return 0;
}

int qos_make_mata_raw(int target, unsigned int bw_high, unsigned int bw_low,
                      int hardlimit, int priority, const char *name,
                      unsigned int die_type, unsigned char raw[BW_MATA_RAW_SIZE])
{
    struct qos_mata_config c;
    memset(&c, 0, sizeof(c));
    c.mpamid = target;
    c.bw_high = bw_high;
    c.bw_low = bw_low;
    c.hardlimit = hardlimit ? 1 : 0;
    c.priority = priority;
    c.bw_adapt_en = 0;
    c.bw_adapt_level = 0;
    c.die_type = die_type;
    snprintf(c.name, sizeof(c.name), "%s", (name && *name) ? name : "others");
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_parse_mata(const unsigned char raw[BW_MATA_RAW_SIZE], bw_mata_info *out)
{
    struct qos_mata_config c;
    memcpy(&c, raw, sizeof(c));
    memset(out, 0, sizeof(*out));
    out->mpamid = c.mpamid;
    out->bw_high = c.bw_high;
    out->bw_low = c.bw_low;
    out->hardlimit = c.hardlimit;
    out->priority = c.priority;
    out->bw_adapt_en = c.bw_adapt_en;
    out->bw_adapt_level = c.bw_adapt_level;
    memcpy(out->name, c.name, sizeof(c.name));
    out->name[sizeof(c.name)] = '\0';
    out->die_type = c.die_type;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Global QoS                                                          */
/* ------------------------------------------------------------------ */

int qos_get_gbl_raw(int dev, unsigned char raw[BW_GBL_RAW_SIZE])
{
    struct qos_gbl_config c;
    memset(&c, 0, sizeof(c));
    unsigned int sz = (unsigned int)sizeof(c);
    int r = p_get_info((unsigned int)dev, DSMI_MAIN_CMD_QOS,
                       DSMI_QOS_SUB_GLOBAL_CONFIG, &c, &sz);
    if (r != 0) {
        set_err("get GBL dev=%d failed: ret=%d", dev, r);
        return -1;
    }
    if (sz != sizeof(c)) {
        set_err("get GBL dev=%d returned size %u (expected %zu)", dev, sz, sizeof(c));
        return -1;
    }
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_set_gbl_raw(int dev, const unsigned char raw[BW_GBL_RAW_SIZE])
{
    struct qos_gbl_config c;
    memcpy(&c, raw, sizeof(c));
    int r = p_set_info((unsigned int)dev, DSMI_MAIN_CMD_QOS,
                       DSMI_QOS_SUB_GLOBAL_CONFIG, &c, (unsigned int)sizeof(c));
    if (r != 0) {
        set_err("set GBL dev=%d failed: ret=%d", dev, r);
        return -1;
    }
    return 0;
}

int qos_make_gbl_raw(unsigned int enable, unsigned int auto_fuse_en,
                     unsigned int fuse_mode, unsigned int subtype,
                     unsigned int retry_start, unsigned int retry_stop,
                     unsigned char raw[BW_GBL_RAW_SIZE])
{
    struct qos_gbl_config c;
    memset(&c, 0, sizeof(c));
    c.enable = enable;
    c.autoqos_fuse_en = auto_fuse_en;
    c.mpamqos_fuse_mode = fuse_mode;
    c.mpam_subtype = subtype;
    c.lqos_retry_start_thres = retry_start;
    c.lqos_retry_stop_thres = retry_stop;
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_parse_gbl(const unsigned char raw[BW_GBL_RAW_SIZE], bw_gbl_info *out)
{
    struct qos_gbl_config c;
    memcpy(&c, raw, sizeof(c));
    memset(out, 0, sizeof(*out));
    out->enable = c.enable;
    out->autoqos_fuse_en = c.autoqos_fuse_en;
    out->mpamqos_fuse_mode = c.mpamqos_fuse_mode;
    out->mpam_subtype = c.mpam_subtype;
    out->retry_start = c.lqos_retry_start_thres;
    out->retry_stop = c.lqos_retry_stop_thres;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Master mapping                                                      */
/* ------------------------------------------------------------------ */

int qos_get_master_raw(int dev, int master, unsigned char raw[BW_MASTER_RAW_SIZE])
{
    if (master < 0 || master >= BW_MAX_MASTERS) {
        set_err("master %d out of range 0..%d", master, BW_MAX_MASTERS - 1);
        return -1;
    }
    struct qos_master_config c;
    memset(&c, 0, sizeof(c));
    unsigned int sz = (unsigned int)sizeof(c);
    unsigned int sub = DSMI_QOS_SUB_CMD_MAKE((unsigned int)master, DSMI_QOS_SUB_MASTER_CONFIG);
    int r = p_get_info((unsigned int)dev, DSMI_MAIN_CMD_QOS, sub, &c, &sz);
    if (r != 0) {
        set_err("get MASTER dev=%d master=%d failed: ret=%d", dev, master, r);
        return -1;
    }
    if (sz != sizeof(c)) {
        set_err("get MASTER dev=%d master=%d returned size %u (expected %zu)",
                dev, master, sz, sizeof(c));
        return -1;
    }
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_set_master_raw(int dev, int master, const unsigned char raw[BW_MASTER_RAW_SIZE])
{
    if (master < 0 || master >= BW_MAX_MASTERS) {
        set_err("master %d out of range 0..%d", master, BW_MAX_MASTERS - 1);
        return -1;
    }
    struct qos_master_config c;
    memcpy(&c, raw, sizeof(c));
    unsigned int sub = DSMI_QOS_SUB_CMD_MAKE((unsigned int)master, DSMI_QOS_SUB_MASTER_CONFIG);
    int r = p_set_info((unsigned int)dev, DSMI_MAIN_CMD_QOS, sub, &c, (unsigned int)sizeof(c));
    if (r != 0) {
        set_err("set MASTER dev=%d master=%d failed: ret=%d "
                "(master writes are typically blocked inside containers)",
                dev, master, r);
        return -1;
    }
    return 0;
}

int qos_make_master_raw(int master, int mpamid, int qos, int pmg,
                        unsigned long long bitmap0, unsigned int mode,
                        unsigned char raw[BW_MASTER_RAW_SIZE])
{
    struct qos_master_config c;
    memset(&c, 0, sizeof(c));
    c.master = master;
    c.mpamid = mpamid;
    c.qos = qos;
    c.pmg = pmg;
    c.bitmap[0] = bitmap0;
    c.mode = mode;
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_make_master_info_raw(const bw_master_info *info,
                             unsigned char raw[BW_MASTER_RAW_SIZE])
{
    struct qos_master_config c;
    memset(&c, 0, sizeof(c));
    c.master = info->master;
    c.mpamid = info->mpamid;
    c.qos = info->qos;
    c.pmg = info->pmg;
    memcpy(c.bitmap, info->bitmap, sizeof(c.bitmap));
    c.mode = info->mode;
    memcpy(raw, &c, sizeof(c));
    return 0;
}

int qos_parse_master(const unsigned char raw[BW_MASTER_RAW_SIZE], bw_master_info *out)
{
    struct qos_master_config c;
    memcpy(&c, raw, sizeof(c));
    memset(out, 0, sizeof(*out));
    out->master = c.master;
    out->mpamid = c.mpamid;
    out->qos = c.qos;
    out->pmg = c.pmg;
    memcpy(out->bitmap, c.bitmap, sizeof(out->bitmap));
    out->mode = c.mode;
    return 0;
}
