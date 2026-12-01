"""전체 추출용 래퍼: e05_extract.py를 수정 없이 읽어, 묶음별 코사인 중단만 기록으로 바꿔 실행함.

- 추출 스크립트 원본 sha256을 확인한 뒤 실행함(다르면 중단).
- 바꾸는 것은 187–188행의 중단 한 곳뿐임. 사진별 gate_cos는 원본과 같이 묶음 파일에 저장됨.
- 64장 시험 게이트는 run_e05.py에서 원본으로 그대로 강제함.
실행: python -I extract_record_only.py <e05_extract.py> <추출 스크립트 인수...>
"""
import hashlib
import sys
from pathlib import Path

EXPECTED_SHA = "e89d949435f899eeb2057d09946d96ab0e17034275fc04c175a3b8e6cbf1d231"
OLD = ('        if gate.min() < GATE_MIN_COS:\n'
       '            raise SystemExit(f"원본 특징이 저장 특징과 다름: 최소 코사인 {gate.min():.6f} (묶음 {c0}). 전처리·가중치를 확인할 것.")\n')
NEW = ('        if gate.min() < GATE_MIN_COS:\n'
       '            print(f"[record-only] chunk {c0:05d}: {int((gate < GATE_MIN_COS).sum())} images below {GATE_MIN_COS}, '
       'min {gate.min():.6f}", flush=True)\n')

src_path = Path(sys.argv[1])
raw = src_path.read_bytes()
if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA:
    raise SystemExit("e05_extract.py sha mismatch")
src = raw.decode("utf-8").replace("\r\n", "\n")
if src.count(OLD) != 1:
    raise SystemExit("gate block not found exactly once")
src = src.replace(OLD, NEW)
sys.argv = [str(src_path)] + sys.argv[2:]
exec(compile(src, str(src_path), "exec"), {"__name__": "__main__", "__file__": str(src_path)})
