"""Rebuild 4 Bambu Studio A1 PETG plates via build_v2_bambu_plates.py and CLI test-slice each
to extract exact print time, PETG gram weight, and layer count."""
import json, re, subprocess, zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(r"c:\Users\worki\Downloads\Q1 from Q1yuan robot")
D6 = ROOT / "06_Q1_V2_NoBowden_CAD"
PLATES_DIR = D6 / "bambu_a1_plates"
OUT_TMP = D6 / "bambu_a1_plates" / "_slice_check"
OUT_TMP.mkdir(parents=True, exist_ok=True)
BAMBU = r"C:\Program Files\Bambu Studio\bambu-studio.exe"

plates = sorted(PLATES_DIR.glob("Plate*.3mf"))
results = []
for p in plates:
    out_3mf = OUT_TMP / f"{p.stem}_sliced.3mf"
    if out_3mf.exists(): out_3mf.unlink()
    cmd = [BAMBU, "--slice", "1", "--export-3mf", str(out_3mf), str(p)]
    print(f"Slicing {p.name}...", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not out_3mf.exists():
        print(f"  FAILED rc={proc.returncode}\n{proc.stderr[-500:]}", flush=True)
        results.append({"plate": p.name, "ok": False, "rc": proc.returncode})
        continue
    pred_s = 0; weight_g = 0.0; layers = 0
    with zipfile.ZipFile(out_3mf) as z:
        si = z.read("Metadata/slice_info.config").decode("utf-8", errors="replace")
        mt = re.search(r'key="prediction"\s+value="(\d+)"', si)
        mw = re.search(r'key="weight"\s+value="([\d.]+)"', si)
        ml = re.search(r'key="total_layer_number"\s+value="(\d+)"', si)
        if not ml:
            # Parse from gcode header comment
            for zn in z.namelist():
                if zn.endswith(".gcode"):
                    hdr = z.read(zn)[:4000].decode("utf-8", errors="replace")
                    ml = re.search(r'total layer number:\s*(\d+)', hdr)
                    break
        if mt: pred_s = int(mt.group(1))
        if mw: weight_g = float(mw.group(1))
        if ml: layers = int(ml.group(1))
    hh, rem = divmod(pred_s, 3600); mm, ss = divmod(rem, 60)
    t_str = f"{hh}h {mm:02d}m {ss:02d}s"
    print(f"  OK: {t_str} | {weight_g:.2f} g | {layers} layers", flush=True)
    results.append({"plate": p.name, "ok": True, "seconds": pred_s, "time_str": t_str, "weight_g": round(weight_g, 2), "layers": layers})

tot_s = sum(r.get("seconds", 0) for r in results)
tot_g = sum(r.get("weight_g", 0.0) for r in results)
th, tr = divmod(tot_s, 3600); tm, ts = divmod(tr, 60)
print(f"\nTOTAL: {th}h {tm:02d}m {ts:02d}s | {tot_g:.2f} g PETG | {sum(1 for r in results if r['ok'])}/{len(results)} SLICED")
(PLATES_DIR / "V2_SLICE_RESULTS.json").write_text(json.dumps({"total_seconds": tot_s, "total_time_str": f"{th}h {tm:02d}m {ts:02d}s", "total_weight_g": round(tot_g, 2), "plates": results}, indent=2))
