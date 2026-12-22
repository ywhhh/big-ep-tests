"""Per-node QoS adapter for the 16-card 950DT profile. See README for recovery."""
import datetime as dt
import fcntl
import os
from pathlib import Path
import re
import socket
import subprocess as sp
import sys
import time

TOOL = Path(os.environ.get("BWLIMIT", Path(__file__).resolve().parents[2]/"bandwidth/bwlimit")).resolve()
HOST = socket.gethostname()
CARDS = range(16)
APPLY = ['apply', '--devices', '0-15', '--target', '9', '--name', 'AIV_INS_QOS',
         '--limit', '2000', '--hardlimit', '1', '--fuse-mode', '2', '--tolerance', '0']


def require(test, message):
    if not test:
        raise RuntimeError(message)


def write(path, text):
    tmp = path.with_suffix(path.suffix + '.pending')
    tmp.write_text(text)
    tmp.replace(path)


def run(args, log, tries=1):
    for i in range(tries):
        if i:
            time.sleep(0.5)
        proc = sp.run(args, stdout=sp.PIPE, stderr=sp.PIPE, text=True, timeout=60)
        with log.open('a') as f:
            print(dt.datetime.now().isoformat(), *args, 'rc', proc.returncode, file=f)
            f.write(proc.stdout + proc.stderr)
        if not proc.returncode:
            return proc.stdout
    raise RuntimeError(f'{args[0]} {args[1]} failed, see {log}')


def show(root, name):
    for i in range(4):
        if i:
            time.sleep(1)
        raw = run([TOOL, 'show', '--devices', '0-15', '--target', '9'], root/'show.log', 3)
        if re.findall(r'^dev (\d+):$', raw, re.M) != list(map(str,CARDS)):
            continue
        if raw.count('gbl enable=') == 16 and raw.count('mata target=9 ') == 16:
            write(root/name, raw)
            return raw
    raise RuntimeError('Incomplete target 9 or GBL readback. See show.log')


def check_masters(root):
    # DSMI may deny individual master reads. Record those devices for a
    # separate bandwidth probe. The MATA/GBL checks always cover all 16 cards.
    good, gaps, errors = [], [], []
    probe_devices = set()
    for dev in CARDS:
        for master in (10,12):
            args = [TOOL, 'master', '--devices', str(dev), '--master', str(master), '--get']
            reason = f'get MASTER dev={dev} master={master} failed: ret=17'
            for attempt in range(3):
                p = sp.run(args, text=True, capture_output=True, timeout=30)
                if not p.returncode:
                    if (p.stdout.startswith(f'dev {dev} master {master}: mpamid=9 ')
                            and len(p.stdout.splitlines()) == 1 and not p.stderr.strip()):
                        good.append(p.stdout.rstrip()+'\n')
                    else:
                        errors.append(f'dev {dev} master {master} unexpected: {p.stdout.strip()} {p.stderr.strip()}')
                    break
                if (p.returncode != 1 or p.stdout.strip() or
                        p.stderr.strip() != f'[ERROR] dev {dev}: {reason}'):
                    errors.append(f'dev {dev} master {master} rc={p.returncode}: {p.stderr.strip()} {p.stdout.strip()}')
                    break
                if attempt < 2:
                    time.sleep(0.25)
            else:
                gaps.append(reason)
                probe_devices.add(dev)
    write(root/'master', ''.join(good))
    write(root/'master-missing', ''.join(line+'\n' for line in gaps))
    write(root/'master-errors', ''.join(line+'\n' for line in errors))
    write(root/'probe-devices', ''.join(f'{dev}\n' for dev in sorted(probe_devices)))
    if gaps:
        print(f'{HOST} master mappings read {len(good)}/32. ret=17 gaps in {root}/master-missing. '
              f'Probe devices {sorted(probe_devices)} separately.',
              file=sys.stderr)
    if errors:
        raise RuntimeError(f'{errors[0]}. All failures in {root}/master-errors')


def baseline(raw):
    require(len(re.findall(r"^  mata target=9 bw_high=\d+ GB/s bw_low=0 hardlimit=0 name='9:AIV_INS_QOS'", raw, re.M)) == 16,
            'Baseline is not unlimited target 9 on all 16 cards')
    require(raw.count('fuse_mode=1 ') == 16, 'Unexpected baseline GBL')
    return raw


def verify(root):
    now = show(root, 'current')
    require(now.count("target=9 bw_high=2000 GB/s bw_low=0 hardlimit=1 name='9:AIV_INS_QOS'") == 16
            and now.count('gbl enable=1 ') == 16 and now.count('fuse_mode=2 ') == 16,
            '2T target 9 readback failed')
    require(all((root/'state'/f'dev{i}.state').is_file() for i in CARDS), 'Missing device state')


def restore(root):
    # bwlimit stores raw MATA/GBL before the first write to each card. It removes
    # successful states. Explicitly select only cards with a saved snapshot.
    state = root/'state'
    if any(state.glob('dev*.state')):
        pending = [str(i) for i in CARDS if (state/f'dev{i}.state').is_file()]
        require(pending, 'No recognizable state files')
        run([TOOL, 'restore', '--devices', ','.join(pending)], root/'restore.log')
    if not (root/'before').exists():
        require(not (root/'checked').exists(), 'Original readback missing')
        return
    require(show(root, 'after') == (root/'before').read_text(), 'Restore mismatch. Compare before and after')
    require(not any(state.glob('dev*.state')), 'Residual state after restore')


def execute(root, action, hot=False):
    state = root/'state'
    if action in ('restore', 'verify') and (root/'checked').exists():
        require((root/'checked').read_text().strip()==HOST,'Recovery must run on the original node')
    if action == 'restore':
        restore(root)
        return
    if action == 'verify':
        verify(root)
        return
    require(not any(state.glob('dev*.state')), 'Unrestored state, run restore first')
    if action == 'check':
        (root/'checked').unlink(missing_ok=True)
        check_masters(root)
        now = baseline(show(root, 'initial'))
        if (root/'before').exists():
            require((root/'before').read_text() == now, 'Baseline changed, inspect before and initial')
        else:
            write(root/'before', now)
        write(root/'checked', HOST+'\n')
        return
    require((root/'checked').read_text().strip() == HOST, 'Run check first')
    expected = baseline((root/'before').read_text())
    smi = run(['npu-smi', 'info'], root/'pre-set.log', 2)
    require(len(re.findall(r'950DT\s*\|\s*OK\b', smi)) == 16, 'Expected 16 healthy 950DTs')
    require(hot or smi.count('No running processes') == 16, 'Occupied NPU, refusing set')
    require(show(root,'pre-set') == expected, 'QoS changed since check')
    run([TOOL, *APPLY, '--dry-run'], root/'dry.log')
    try:
        run([TOOL, *APPLY], root/'apply.log')
        verify(root)
    except BaseException:
        print(f'{HOST} apply failed, attempting restore', file=sys.stderr)
        restore(root)
        raise



def control(folder, action, *, hot=False):
    if action not in {"check", "set", "verify", "restore"}:
        raise ValueError(action)
    root = folder / "qos"
    state = root / "state"
    state.mkdir(parents=True, exist_ok=True)
    require(not state.is_symlink(), "Unsafe state location")
    os.environ["BWLIMIT_STATE_DIR"] = str(state.resolve())
    os.environ.pop("BWLIMIT_LIB", None)
    with (root / "control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        execute(root, action, hot)
    print(f"{HOST} QoS {action} OK", flush=True)
