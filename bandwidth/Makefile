# Ascend HBM bandwidth limiter
#
#   make            build ./bwlimit and ./libbwqos.so
#   make clean
#   make check      CPU-only smoke checks (no hardware writes)
#
# The DSMI library is loaded at runtime with dlopen(); no driver .so is
# linked at build time.  Only the driver headers are needed to compile.

CC       ?= gcc
# Paths are bounded by PATH_MAX; snprintf truncation is intentional/safe.
CFLAGS   ?= -O2 -g -Wall -Wextra -Wno-unused-parameter -Wno-format-truncation
CPPFLAGS += -Isrc -I/usr/local/Ascend/driver/include
LDLIBS   += -ldl

TARGETS  = bwlimit libbwqos.so
SRC_CORE = src/bwqos.c src/qos_dsmi.c

.PHONY: all clean check

all: $(TARGETS)

libbwqos.so: $(SRC_CORE) src/qos_dsmi.h
	$(CC) $(CPPFLAGS) $(CFLAGS) -fPIC -shared -o $@ $(SRC_CORE) $(LDLIBS)

bwlimit: src/bwlimit.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -o $@ $< $(LDLIBS)

check: all
	@echo "== bwlimit --help =="
	./bwlimit --help >/dev/null
	@echo "== bwlimit --version =="
	./bwlimit --version
	@echo "== bwlimit list =="
	./bwlimit list
	@echo "== dry-run on device 0 (no hardware writes) =="
	./bwlimit apply --devices 0 --limit 1024 --dry-run
	@echo "check: OK"

clean:
	rm -f $(TARGETS)
