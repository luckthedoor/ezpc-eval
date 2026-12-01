"""E05 눈 색 제외 분석: 눈 색 두 속성(141 has_eye_color::yellow, 148 has_eye_color::red)을 뺀 A 선택성의 재표집 구간(탐색).

e05_reanalysis.py는 수정하지 않음. sha256을 확인한 뒤, 같은 원본에서 'LEVELS = {' 줄 앞까지만 실행함.
그 부분은 사진별 선택성 계산과 수준별 추정 함수 정의임.
이후 원본과 같은 순서로 종 재표집 가중치를 만듦(같은 seed, 같은 반복 수). 그리고 속성 목록만 바꿔 계산함.
- 전체 속성 결과는 문구별 재분석 출력(e05_reanalysis_full.json)과 같아야 함(재현 확인). --check에 그 json을 주면 대조함.
- 해석은 결과를 보기 전에 정한 "눈 색 두 속성을 빼면 구간이 0 포함" 규칙 한 줄만 사용함(출력의 audit_6_2_eye_row).
실행: python -I e05_eye_exclusion.py <e05_reanalysis.py> --emb-dir <추출 폴더> --out <json> [--check <e05_reanalysis_full.json>]
      [e05_reanalysis.py 인수: [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F] [--config-dir D] ...]
"""
import hashlib
import json
import sys
from pathlib import Path

EXPECTED_SHA = "2b8f98c0d554f2b5f6ababc90269c285d1db3c0d610d7b458893a6dc6319382f"
EXCLUDE = (141, 148)
MARK = "LEVELS = {"

src_path = Path(sys.argv[1]); argv = sys.argv[2:]
check = None
if "--check" in argv:
    i = argv.index("--check"); check = Path(argv[i + 1]); del argv[i:i + 2]
raw = src_path.read_bytes()
if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA:
    raise SystemExit("e05_reanalysis.py sha mismatch")
src = raw.decode("utf-8").replace("\r\n", "\n")
lines = src.split("\n")
cut = [k for k, l in enumerate(lines) if l.startswith(MARK)]
if len(cut) != 1:
    raise SystemExit("LEVELS line not found exactly once")
sys.argv = [str(src_path)] + argv
g = {"__name__": "e05_reanalysis_prefix", "__file__": str(src_path)}
exec(compile("\n".join(lines[:cut[0]]) + "\n", str(src_path), "exec"), g)

np = g["np"]; a = g["a"]; X = g["X"]; species = g["species"]; rng = g["rng"]
# 원본과 같은 순서로 가중치 생성(원본은 LEVELS 정의 직후 ones, ws를 만듦)
ones = np.zeros(200); ones[species] = 1.0
ws = [np.bincount(rng.choice(species, len(species)), minlength=200).astype(float) for _ in range(a.boot)]
ci = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
all_attrs = list(g["attrs"])
missing = [x for x in EXCLUDE if x not in all_attrs]
if missing:
    raise SystemExit(f"attributes not present: {missing}")


def run(attrs):
    g["attrs"] = attrs                    # attr_mean이 전역 attrs를 읽음
    o = {}
    for level, mk in (("across_colstrat", g["make_colstrat"]), ("within_species", g["make_within"])):
        fn = {(k, m): mk(X[k][m]) for k in ("sel", "own_minus_foil") for m in ("probe", "A")}
        est = {km: f(ones) for km, f in fn.items()}
        rep = {km: np.array([f(w) for w in ws]) for km, f in fn.items()}
        e = {f"{m}_{k}": {"estimate": float(est[(k, m)]), "ci95": ci(rep[(k, m)])} for (k, m) in fn}
        r = rep[("sel", "A")] / rep[("sel", "probe")]
        e["ratio_A_over_probe_sel"] = {"estimate": float(est[("sel", "A")] / est[("sel", "probe")]), "ci95": ci(r)}
        pc = fn[("sel", "A")](ones, percol=True)
        e["n_attributes_used"] = int(sum(np.any(~np.isnan(pc[[c for c in range(g["NC"]) if g["aid_of"][c] == x]])) for x in attrs))
        o[level] = e
    return o


full = run(all_attrs)                     # 같은 ws를 두 번 씀(가중치는 고정, rng 추가 사용 없음)
excl = run([x for x in all_attrs if x not in EXCLUDE])
out = {"scope": "EXPLORATORY_EYE_COLOR_EXCLUSION_CI", "excluded_attribute_ids": list(EXCLUDE),
       "n_images": int(g["n"]), "boot": a.boot, "seed": 20261112, "all_attributes": full, "excluding_eye_color": excl}
rule = {}
for level in ("across_colstrat", "within_species"):
    p = full[level]["probe_sel"]["ci95"][0] > 0
    lo, hi = excl[level]["A_sel"]["ci95"]
    rule[level] = {"probe_gate_passed_all_attributes": bool(p), "A_excl_ci95": [lo, hi], "A_excl_ci_includes_0": bool(lo <= 0 <= hi),
                   "sentence": ("반응이 소수 속성에 한정됨을 함께 보고" if lo <= 0 <= hi else
                                "눈 색 두 속성을 빼도 A 선택성 구간이 0보다 위") if p else "분류기 게이트 미통과: A 해석 안 함"}
out["audit_6_2_eye_row"] = rule
if check is not None:
    ref = json.loads(check.read_text(encoding="utf-8"))["meanfill"]
    diff = {}
    for level in ("across_colstrat", "within_species"):
        for k, m in (("sel", "A"), ("sel", "probe"), ("own_minus_foil", "A")):
            r0 = ref[level][m][k]; r1 = full[level][f"{m}_{k}"]
            diff[f"{level}/{m}/{k}"] = max(abs(r0["estimate"] - r1["estimate"]), *(abs(x - y) for x, y in zip(r0["ci95"], r1["ci95"])))
        diff[f"{level}/ratio"] = max(abs(ref[level]["ratio_A_over_probe_sel"]["estimate"] - full[level]["ratio_A_over_probe_sel"]["estimate"]),
                                     *(abs(x - y) for x, y in zip(ref[level]["ratio_A_over_probe_sel"]["ci95"], full[level]["ratio_A_over_probe_sel"]["ci95"])))
    out["reproduction_vs_reanalysis"] = {"max_abs_diff": max(diff.values()), "per_item": diff, "reference": str(check)}
Path(g["a"].out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
f3 = lambda x: "%+.4f [%+.4f, %+.4f]" % (x["estimate"], *x["ci95"])
for level in ("across_colstrat", "within_species"):
    print("==", level)
    for name, o in (("all", full), ("excl_eye", excl)):
        print("  %-8s A %s | probe %s | A/probe %s | n_attr %d" % (name, f3(o[level]["A_sel"]), f3(o[level]["probe_sel"]),
                                                                    f3(o[level]["ratio_A_over_probe_sel"]), o[level]["n_attributes_used"]))
    print("  rule:", rule[level])
if "reproduction_vs_reanalysis" in out:
    print("reproduction max_abs_diff", out["reproduction_vs_reanalysis"]["max_abs_diff"])
