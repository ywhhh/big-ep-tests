/*
 * qos_dsmi.h - DSMI QoS/MATA wrapper for the Ascend bandwidth limiter.
 *
 * The DSMI library (libdrvdsmi_host.so) is loaded at runtime with dlopen(),
 * so the CLI binary has no link-time dependency on the driver package.
 */
#ifndef QOS_DSMI_H
#define QOS_DSMI_H

#include <stddef.h>

#define BW_MATA_RAW_SIZE    48
#define BW_GBL_RAW_SIZE     48
#define BW_MASTER_RAW_SIZE  80
#define BW_MAX_TARGET       63
#define BW_MAX_MASTERS      64

/* Parsed view of struct qos_mata_config (48 bytes). */
typedef struct {
    int           mpamid;
    unsigned int  bw_high;
    unsigned int  bw_low;
    int           hardlimit;
    int           priority;
    unsigned int  bw_adapt_en;
    unsigned int  bw_adapt_level;
    char          name[17];
    unsigned int  die_type;
} bw_mata_info;

/* Parsed view of struct qos_gbl_config (48 bytes). */
typedef struct {
    unsigned int enable;
    unsigned int autoqos_fuse_en;
    unsigned int mpamqos_fuse_mode;
    unsigned int mpam_subtype;
    unsigned int retry_start;
    unsigned int retry_stop;
} bw_gbl_info;

/* Parsed view of struct qos_master_config (80 bytes). */
typedef struct {
    int                master;
    int                mpamid;
    int                qos;
    int                pmg;
    unsigned long long bitmap[4];
    unsigned int       mode;
} bw_master_info;

/* Initialise dlopen + symbol resolution.  Returns 0 on success. */
int qos_init(char *err, size_t errsz);

/* Device discovery. */
int qos_device_count(int *count);
int qos_chip_info(int dev, char *type, size_t type_len,
                  char *name, size_t name_len,
                  char *ver, size_t ver_len);

/* MATA target configuration (target = mpamid, 0..63). */
int qos_get_mata_raw(int dev, int target, unsigned char raw[BW_MATA_RAW_SIZE]);
int qos_set_mata_raw(int dev, int target, const unsigned char raw[BW_MATA_RAW_SIZE]);
int qos_make_mata_raw(int target, unsigned int bw_high, unsigned int bw_low,
                      int hardlimit, int priority, const char *name,
                      unsigned int die_type, unsigned char raw[BW_MATA_RAW_SIZE]);
int qos_parse_mata(const unsigned char raw[BW_MATA_RAW_SIZE], bw_mata_info *out);

/* Global QoS configuration. */
int qos_get_gbl_raw(int dev, unsigned char raw[BW_GBL_RAW_SIZE]);
int qos_set_gbl_raw(int dev, const unsigned char raw[BW_GBL_RAW_SIZE]);
int qos_make_gbl_raw(unsigned int enable, unsigned int auto_fuse_en,
                     unsigned int fuse_mode, unsigned int subtype,
                     unsigned int retry_start, unsigned int retry_stop,
                     unsigned char raw[BW_GBL_RAW_SIZE]);
int qos_parse_gbl(const unsigned char raw[BW_GBL_RAW_SIZE], bw_gbl_info *out);

/* Master mapping (may be read-only inside containers; errors are reported). */
int qos_get_master_raw(int dev, int master, unsigned char raw[BW_MASTER_RAW_SIZE]);
int qos_set_master_raw(int dev, int master, const unsigned char raw[BW_MASTER_RAW_SIZE]);
int qos_make_master_raw(int master, int mpamid, int qos, int pmg,
                        unsigned long long bitmap0, unsigned int mode,
                        unsigned char raw[BW_MASTER_RAW_SIZE]);
int qos_make_master_info_raw(const bw_master_info *info,
                             unsigned char raw[BW_MASTER_RAW_SIZE]);
int qos_parse_master(const unsigned char raw[BW_MASTER_RAW_SIZE], bw_master_info *out);

/* Last error string (static buffer). */
const char *qos_last_error(void);

#endif /* QOS_DSMI_H */
