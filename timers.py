# timers.py
from time import perf_counter

class StageTimer:
    def __init__(self, name: str, enabled: bool = True):
        self.name = name
        self.enabled = enabled
        self._t0 = perf_counter()
        self._t_last = self._t0
        self._idx = 0
        self._pauses = {}  # key -> perf_counter() start
        if self.enabled:
            print(f"[TIMER][{self.name}] START", flush=True)

    def lap(self, label: str):
        if not self.enabled:
            return 0.0
        now = perf_counter()
        dt_ms = (now - self._t_last) * 1000.0
        total_ms = (now - self._t0) * 1000.0
        self._idx += 1
        self._t_last = now
        print(f"[TIMER][{self.name}] {self._idx:02d} {label}: +{dt_ms:.1f} ms (total {total_ms:.1f} ms)", flush=True)
        return dt_ms

    # ✅ 표준 EXT: 외부 측정값(이미 계산된 ms)을 타임라인에 기록만 한다 (totals/last에는 영향 없음)
    def ext(self, label: str, ms: float):
        if not self.enabled:
            return
        try:
            v = float(ms)
        except Exception:
            v = 0.0
        print(f"[TIMER][{self.name}] EXT {label}: {v:.1f} ms", flush=True)

    # ✅ 기존 lap_external 호출 호환(있다면 유지)
    def lap_external(self, label: str, ms: float):
        return self.ext(label, ms)

    # ✅ OK 대기시간 제외용: pause/resume 시각을 기록하고, resume에서 t0/t_last를 shift
    def pause(self, key: str = "pause"):
        if not self.enabled:
            return
        if key in self._pauses:
            return
        self._pauses[key] = perf_counter()
        print(f"[TIMER][{self.name}] PAUSE {key}", flush=True)

    def resume(self, key: str = "pause") -> float:
        if not self.enabled:
            return 0.0
        t_start = self._pauses.pop(key, None)
        if t_start is None:
            return 0.0

        now = perf_counter()
        dt = now - t_start  # seconds
        # 🔑 이 shift가 “대기시간 totals 제외”의 핵심
        self._t0 += dt
        self._t_last += dt

        dt_ms = dt * 1000.0
        print(f"[TIMER][{self.name}] RESUME {key}: -{dt_ms:.1f} ms excluded", flush=True)
        return dt_ms

    def end(self):
        if not self.enabled:
            return 0.0
        # pause가 남아있으면 자동 제외(누수 방지)
        for k in list(self._pauses.keys()):
            self.resume(k)

        now = perf_counter()
        total_ms = (now - self._t0) * 1000.0
        print(f"[TIMER][{self.name}] END total {total_ms:.1f} ms", flush=True)
        return total_ms
