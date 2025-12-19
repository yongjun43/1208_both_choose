import os, re, ast, sys, json
from pathlib import Path

ROOT = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()

IGNORE_DIRS = {
    "__pycache__", "build", "dist", ".git", "archive", "backup", "venv",
    "ftp_img","ocr_img","captured_images","debug_ocr","temp","docs","gxipy.egg-info"
}

# 1) 소스 파일 수집
py_files = []
for dp, dn, fn in os.walk(ROOT):
    dname = Path(dp).name
    if any(x in dp.split(os.sep) for x in IGNORE_DIRS):
        continue
    for f in fn:
        if f.endswith(".py"):
            p = Path(dp)/f
            py_files.append(p)

# 파일명(모듈명) -> 경로 매핑 (단순: 같은 이름 여러 개면 루트에 가까운 것 우선)
module_map = {}
for p in sorted(py_files, key=lambda x: len(x.parts)):
    mod = p.stem  # file.py -> file
    module_map.setdefault(mod, p)

# 2) import 파싱
def local_deps(py_path: Path):
    txt = py_path.read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(txt)
    except Exception:
        return set()
    deps = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                deps.add((a.name.split(".")[0], 0))
        elif isinstance(n, ast.ImportFrom):
            if n.level and n.module is None:
                # 상대 import: 같은 디렉터리 기준에서만 모듈명 추정 어려움 → 스킵
                continue
            if n.module:
                deps.add((n.module.split(".")[0], n.level or 0))
    # 로컬에 실제 파일이 있는 경우만 반환
    out = set()
    for name, level in deps:
        if name in module_map:
            out.add(module_map[name].resolve())
    return out

# 3) 진입점에서 BFS
roots = [p for p in [ROOT/"main.py", ROOT/"main_app.py"] if p.exists()]
used = set(roots)
q = list(roots)
seen = set(q)
while q:
    cur = q.pop(0)
    for dep in local_deps(cur):
        if dep not in seen:
            seen.add(dep)
            used.add(dep)
            q.append(dep)

# 4) ui 참조 스캔
ui_files = [p for p in ROOT.glob("*.ui")]
ui_refs = {}
pattern_ui = re.compile(r"""(?i)(?:uic\.loadUi\s*\(|['"]([^'"]+\.ui)['"])""")
for p in py_files:
    txt = p.read_text(encoding="utf-8", errors="ignore")
    hits = set()
    for m in pattern_ui.finditer(txt):
        s = m.group(1)
        if s and s.endswith(".ui"):
            hits.add(Path(s).name)
    if hits:
        for h in hits:
            ui_refs.setdefault(h, []).append(str(p.relative_to(ROOT)))

# 5) 로그 힌트 스캔(있으면)
log_files = [ROOT/"run.log", ROOT/"carrier_detection.log", ROOT/"trace_oer_ocr_mes.log"]
runtime_hits = set()
names_to_check = set(module_map.keys())
for lf in log_files:
    if not lf.exists(): continue
    try:
        t = lf.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        continue
    for name in names_to_check:
        # 모듈명 단어 경계 검색
        if re.search(rf"\b{name}\b", t):
            if name in module_map:
                runtime_hits.add(str(module_map[name].resolve()))

# 6) shadow risk 디렉터리
shadow_risk_dirs = []
for d in ["cv2", "import", "time", "os", "queue", "threading", "datetime", "traceback", "np"]:
    if (ROOT/d).exists() and (ROOT/d).is_dir():
        shadow_risk_dirs.append(d)

# 7) 결과 정리
all_py = set(p.resolve() for p in py_files)
unused = sorted(all_py - used, key=lambda p: str(p))
used_sorted = sorted(used, key=lambda p: str(p))

# 리포트 파일 저장
Path("reports").mkdir(exist_ok=True)
with open("reports/used_files.txt","w",encoding="utf-8") as f:
    for p in used_sorted: f.write(str(p.relative_to(ROOT))+"\n")
with open("reports/unused_files.txt","w",encoding="utf-8") as f:
    for p in unused: f.write(str(p.relative_to(ROOT))+"\n")
with open("reports/shadow_risks.txt","w",encoding="utf-8") as f:
    for d in shadow_risk_dirs: f.write(d+"\n")
with open("reports/ui_refs.json","w",encoding="utf-8") as f:
    json.dump(ui_refs, f, indent=2, ensure_ascii=False)
with open("reports/runtime_seen.txt","w",encoding="utf-8") as f:
    for p in sorted(runtime_hits): f.write(str(Path(p).relative_to(ROOT))+"\n")

# 콘솔 요약
print("== USED FILES ==", *[str(p.relative_to(ROOT)) for p in used_sorted], sep="\n")
print("\n== UNUSED FILES ==", *[str(p.relative_to(ROOT)) for p in unused], sep="\n")
print("\n== SHADOW RISK DIRS ==", *shadow_risk_dirs, sep="\n")
print("\n== UI REFS (py -> .ui) ==")
for k,v in ui_refs.items():
    print(f"  {k}:")
    for who in v: print(f"    - {who}")
print("\n== RUNTIME HINTS (from logs) ==")
for p in sorted(runtime_hits):
    print("  ", str(Path(p).relative_to(ROOT)))
