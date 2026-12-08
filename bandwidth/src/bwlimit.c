/*
 * bwlimit.c - thin ELF shell.
 *
 * Resolves its own directory, dlopen()s libbwqos.so from there, resolves
 * bwqos_main(), and calls it.  All real logic lives in the shared library.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef int (*bwqos_main_fn)(int, char **);

static int own_dir(char *out, size_t outsz)
{
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) return -1;
    exe[n] = '\0';
    char *slash = strrchr(exe, '/');
    if (!slash) return -1;
    *slash = '\0';
    if (snprintf(out, outsz, "%s", exe) >= (int)outsz) return -1;
    return 0;
}

int main(int argc, char **argv)
{
    char dir[PATH_MAX];
    char lib[PATH_MAX];

    if (own_dir(dir, sizeof(dir)) != 0) {
        fprintf(stderr, "bwlimit: cannot resolve own directory\n");
        return 127;
    }
    /* Default state directory: <tool dir>/state.  An explicit env wins. */
    setenv("BWLIMIT_HOME", dir, 0);

    const char *env_lib = getenv("BWLIMIT_LIB");
    if (env_lib && *env_lib) {
        snprintf(lib, sizeof(lib), "%s", env_lib);
    } else {
        snprintf(lib, sizeof(lib), "%s/libbwqos.so", dir);
    }

    void *h = dlopen(lib, RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        fprintf(stderr,
                "bwlimit: cannot load %s\n"
                "         %s\n"
                "         Set BWLIMIT_LIB=/path/to/libbwqos.so or rebuild with make.\n",
                lib, dlerror());
        return 127;
    }

    bwqos_main_fn fn = (bwqos_main_fn)dlsym(h, "bwqos_main");
    if (!fn) {
        fprintf(stderr, "bwlimit: %s does not export bwqos_main: %s\n",
                lib, dlerror());
        dlclose(h);
        return 127;
    }

    int rc = fn(argc, argv);
    dlclose(h);
    return rc;
}
