"""Exercise the debug APK on an explicitly selected ARM64 Android Emulator, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
from tempfile import TemporaryDirectory
import time
import xml.etree.ElementTree as ET

from PIL import Image

PKG = "org.armps5.station"
ROOT = Path(__file__).resolve().parent
SAMPLES = [("Intact bottle","PASS","none"), ("Small rim break","HOLD","rim damage"),
           ("Bore contamination","HOLD","contamination"), ("Large rim break","HOLD","rim damage"),
           ("Rim contamination","HOLD","contamination")]


class Device:
    def __init__(self, serial):
        self.adb = ["adb", "-s", serial]
        if not serial.startswith("emulator-") or self.shell("getprop", "ro.kernel.qemu") != "1":
            raise ValueError("Select an Android Emulator, not a physical phone.")
        if self.shell("getprop", "ro.product.cpu.abi") != "arm64-v8a":
            raise ValueError("Select an arm64-v8a emulator.")

    def shell(self, *cmd):
        return subprocess.check_output(self.adb + ["shell", shlex.join(cmd)], timeout=40).decode().strip()

    def offline(self):
        state = self.shell("dumpsys", "connectivity")
        default = re.search(r'^Active default network:\s*(\S+)', state, re.M)
        result = dict(airplane=self.shell("settings","get","global","airplane_mode_on"),
                      wifi=self.shell("settings","get","global","wifi_on"),
                      active_default_network=default.group(1) if default else "unknown")
        package = self.shell("dumpsys","package",PKG)
        result["internet_permission"] = "requested" if "android.permission.INTERNET" in package else "absent"
        if result != dict(airplane="1",wifi="0",active_default_network="none",internet_permission="absent"):
            raise ValueError(f"Offline precondition failed: {result}")
        return result

    def nodes(self):
        self.shell("uiautomator","dump","/data/local/tmp/ps5-window.xml")
        return list(ET.fromstring(self.shell("cat","/data/local/tmp/ps5-window.xml")).iter("node"))

    def click(self, text, desc=False):
        nodes = self.nodes()
        key = "content-desc" if desc else "text"
        n = next((n for n in nodes if n.get(key)==text and n.get("enabled")=="true"),None)
        if n is None: raise RuntimeError(f"Cannot locate {text}: {[n.get(key) for n in nodes if n.get(key)]}")
        self.tap_node(n)

    def tap_node(self, n):
        x,y,r,b = map(int,re.findall(r'\d+',n.get("bounds")))
        self.shell("input","tap",str((x+r)//2),str((y+b)//2))
        time.sleep(.35)

    def rows(self, after=0):
        query=f"SELECT id,time_ms,source,finding,status,advice FROM inspections WHERE id>{int(after)} ORDER BY id"
        raw=self.shell("run-as",PKG,"sqlite3","-json","databases/inspections.db",query)
        rows=json.loads(raw or "[]")
        for row in rows:
            row["finding"]=json.loads(row["finding"])
            if row["advice"] and row["status"] in ("ready","withheld"):
                row["advice"]=json.loads(row["advice"])
        return rows

    def await_row(self, after, decision, defect):
        deadline = time.monotonic()+150
        while time.monotonic()<deadline:
            rows=self.rows(after)
            if rows and rows[-1]["status"]!="pending": break
            time.sleep(.45)
        else: raise TimeoutError("Timed out waiting for saved inspection and local model.")
        assert len(rows)==1, rows
        row=rows[0]
        assert (row["finding"]["decision"],row["finding"]["defect"])==(decision,defect),row
        if decision=="HOLD":
            assert row["status"]=="ready",row
            a=row["advice"]
            assert a["generated_text_accepted"] and a["selection"] in ("A","B","C") and a["runtime_stats"]["generated_tokens"]>0,a
        print(row["source"],decision,row["status"],flush=True)
        return row

    def open_file(self, path):
        self.click("Open photo")
        def find_file():
            return next((n for n in self.nodes() if n.get("text") == path.name
                         or n.get("content-desc", "").startswith(path.name + ",")), None)
        item = find_file()
        if item is None:
            self.click("Show roots", desc=True)
            self.click("Downloads")
            for _ in range(5):
                item = find_file()
                if item is not None:
                    break
        if item is None:
            raise RuntimeError(f"Android file picker did not list {path.name}")
        self.tap_node(item)


def verify(serial, destination):
    d=Device(serial)
    d.shell("cmd","connectivity","airplane-mode","enable")
    d.shell("svc","wifi","disable")
    d.shell("svc","data","disable")
    for _ in range(20):
        try: network=d.offline(); break
        except ValueError: time.sleep(1)
    else: network=d.offline()
    destination.mkdir(parents=True,exist_ok=True)
    d.shell("am","force-stop",PKG)
    d.shell("am","start","-W","-f","0x10008000","-n",f"{PKG}/.InspectionActivity")
    current=max([r["id"] for r in d.rows()] or [0])
    start_id=current
    chosen=SAMPLES[0][0]
    evidence=[]
    for name,decision,defect in SAMPLES:
        if chosen!=name:
            d.click(chosen); d.click(name); chosen=name
        d.click("Inspect sample")
        rec=d.await_row(current,decision,defect); evidence.append(rec); current=rec["id"]
    time.sleep(1)
    screenshot=subprocess.check_output(d.adb+["exec-out","screencap","-p"])
    (destination/"inspection.png").write_bytes(screenshot)
    with TemporaryDirectory() as directory:
        root=Path(directory)
        for file, image, expected in [
            ("ps5-rotated.png", Image.open(ROOT.parent/"samples"/"part-02.png").transpose(Image.Transpose.ROTATE_90), ("HOLD","rim damage")),
            ("ps5-empty.png", Image.new("RGB",(640,640),"white"), ("RETAKE","image quality")),
        ]:
            path=root/file; image.save(path)
            remote="/sdcard/Download/"+file
            subprocess.run(d.adb+["push",str(path),remote],check=True,stdout=subprocess.DEVNULL)
            d.shell("am","broadcast","-a","android.intent.action.MEDIA_SCANNER_SCAN_FILE","-d","file://"+remote)
            d.open_file(path)
            rec=d.await_row(current,*expected); evidence.append(rec); current=rec["id"]
            rec["test_input"]=file
            rec["input_sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
    assert evidence[-2]["finding"]["clock"]!=evidence[1]["finding"]["clock"], "Rotated location did not move"
    d.shell("am","force-stop",PKG)
    d.shell("am","start","-W","-n",f"{PKG}/.InspectionActivity")
    persisted=d.rows(start_id)
    assert [r["id"] for r in persisted]==[r["id"] for r in evidence]
    assert all((r["status"],r["finding"],r["advice"])==(s["status"],s["finding"],s["advice"]) for r,s in zip(evidence,persisted))
    apk_path=d.shell("pm","path",PKG).split(":",1)[1]
    result=dict(profile=d.shell("getprop","ro.build.fingerprint"),api=int(d.shell("getprop","ro.build.version.sdk")),
                android=d.shell("getprop","ro.build.version.release"),abi=d.shell("getprop","ro.product.cpu.abi"),
                emulator=d.shell("getprop","ro.kernel.qemu"),size=d.shell("wm","size"),density=d.shell("wm","density"),
                guest_mem_total=d.shell("cat","/proc/meminfo").splitlines()[0],guest_page_bytes=int(d.shell("getconf","PAGE_SIZE")),network_before=network,
                network_after=d.offline(),apk_sha256=d.shell("sha256sum",apk_path).split()[0],
                model_sha256=d.shell("run-as",PKG,"sha256sum","files/models/llama.pte").split()[0],
                tokenizer_sha256=d.shell("run-as",PKG,"sha256sum","files/models/tokenizer.json").split()[0],
                persisted_after_restart=len(persisted),records=evidence)
    (destination/"offline-results.json").write_text(json.dumps(result,indent=2)+"\n")
    print("Saved verified evidence",destination,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial"); parser.add_argument("output",type=Path)
    opts=parser.parse_args(); verify(opts.serial,opts.output)
