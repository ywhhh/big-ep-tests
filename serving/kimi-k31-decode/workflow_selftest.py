"""Exercise schedules, barriers and rollback offline, without invoking an NPU command."""
import contextlib
import io
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
from unittest.mock import patch

import qos
import sweep


def show(limited):
    return "".join(
        f"dev {i}:\n  gbl enable=1 auto_fuse_en=1 fuse_mode={2 if limited else 1} subtype=0 retry=120/0\n"
        f"  mata target=9 bw_high={2000 if limited else 996} GB/s bw_low=0 "
        f"hardlimit={int(limited)} name='9:AIV_INS_QOS' die_type=0\n" for i in range(16))


def qos_test(root):
    def state():
        return Path(os.environ["BWLIMIT_STATE_DIR"])
    def run(cmd, *_, **kwargs):
        if cmd[0]=="npu-smi":
            out="950DT | OK | No running processes\n"*16
        elif cmd[1]=="show":
            out=show(any(state().glob("*.state")))
        elif cmd[1]=="master":
            out=f"dev {cmd[3]} master {cmd[5]}: mpamid=9 qos=0\n"
        elif cmd[1]=="apply":
            assert cmd[cmd.index("--limit")+1]=="2000" and cmd[cmd.index("--target")+1]=="9"
            if "--dry-run" not in cmd:
                for i in range(16):
                    (state()/f"dev{i}.state").touch()
                    if fail and i==2:
                        return CompletedProcess(cmd, 1, "", "partial apply")
            out=""
        elif cmd[1]=="restore":
            for i in cmd[3].split(","):
                (state()/f"dev{i}.state").unlink()
            out=""
        else:
            raise AssertionError(cmd)
        return CompletedProcess(cmd,0,out,"")
    with patch.object(qos.sp,"run",side_effect=run),patch.dict(os.environ):
        qos.control(root,"check")
        fail = False
        qos.control(root,"set")
        qos.control(root,"restore")
        fail = True
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                qos.control(root,"set")
        except RuntimeError as exc:
            assert "apply failed" in str(exc)
        else:
            raise AssertionError("Failed to detect partial apply")
        assert not list(state().glob("*.state"))
        assert (root/"qos/after").read_bytes()==(root/"qos/before").read_bytes()


def sweep_test(root,cap,limit):
    root.mkdir()
    conf=dict(capacity=cap,limit=limit)
    (root/"plan.json").write_text(json.dumps(conf))
    tags=[]
    def barrier(_):
        for i in range(4):
            n=root/f"node{i}"
            for req,ack in [("limit","limited"),("restore","restored"),("stop","closed")]:
                if (root/req).exists():
                    (n/ack).touch()
    for i in range(4):
        folder=root/f"node{i}"
        folder.mkdir()
        (folder/"started").touch()
    def run(cmd,**kwargs):
        if Path(cmd[2]).name=="bench.py":
            tag=Path(cmd[cmd.index("--out")+1]).name
            if tag.startswith("limited"):
                assert all((root/f"node{i}/limited").exists() for i in range(4))
            if tag.startswith("restored"):
                assert all((root/f"node{i}/restored").exists() for i in range(4))
            tags.append(tag)
        return CompletedProcess(cmd,0,"","")
    with patch.object(sweep.sp,"run",side_effect=run),patch.object(sweep.time,"sleep",side_effect=barrier),patch.object(sweep.signal,"signal"):
        sweep.sweep(root)
    expected = {(144,True):23, (72,True):11, (144,False):11, (72,False):6}
    assert len(tags) == expected[cap,limit]
    assert (root/"stop").exists() and (root/"restore").exists()==limit


if __name__=="__main__":
    with tempfile.TemporaryDirectory() as name:
        root=Path(name)
        qos_test(root)
        for cap in (144,72):
            for limit in (False,True):
                sweep_test(root/f"run-{cap}-{limit}",cap,limit)
    print("Offline QoS and coordinator tests passed")
