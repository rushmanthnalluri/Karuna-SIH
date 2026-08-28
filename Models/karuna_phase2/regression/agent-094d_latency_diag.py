"""agent-094d latency diagnostic: is the /predict-skin double inference actually
eliminated? Decisive test = count YOLO final-linear forward-hook fires per endpoint
request (1 = dedup working, 2 = not), plus offline component medians comparable to
agent-087 (raw forward / gate.evaluate) to detect CPU contention vs code regression."""
import io, json, os, random, statistics, sys, time

BACKEND = r"D:/Karuna_Full_Project/tiny_karuna/backend"
P2 = r"D:/Karuna_Full_Project/Models/karuna_phase2"
TRAIN_CLEAN = os.path.join(P2, "datasets", "train_clean")
sys.path.insert(0, BACKEND)
os.chdir(BACKEND)

import torch  # noqa: E402
from PIL import Image  # noqa: E402
import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

main.load_ml_models()

# hook counting on the skin classifier's final Linear layer
fires = {"n": 0}
final_linear = [m for m in main.skin_model.model.modules()
                if isinstance(m, torch.nn.Linear)][-1]
h = final_linear.register_forward_hook(lambda mod, i, o: fires.__setitem__("n", fires["n"] + 1))

pool = []
for cls in sorted(os.listdir(TRAIN_CLEAN)):
    cdir = os.path.join(TRAIN_CLEAN, cls)
    if os.path.isdir(cdir):
        for fn in sorted(os.listdir(cdir)):
            pool.append(os.path.join(cdir, fn))
random.Random(42).shuffle(pool)

client = TestClient(main.app)
# warmup
for p in pool[:3]:
    with open(p, "rb") as f:
        client.post("/predict-skin", files={"file": (os.path.basename(p), f.read(), "image/jpeg")})

per_req_fires, endpoint_ms, gate_passed = [], [], 0
raw_fwd_ms, gate_eval_ms = [], []
tested = 0
for p in pool[3:60]:
    if gate_passed >= 10:
        break
    with open(p, "rb") as f:
        data = f.read()
    im = Image.open(io.BytesIO(data)).convert("RGB")
    # offline: raw forward
    t0 = time.perf_counter(); main.skin_model(im, verbose=False); raw_fwd_ms.append((time.perf_counter() - t0) * 1000)
    # offline: gate evaluate
    t0 = time.perf_counter(); gr = main.skin_gate.evaluate(im); gate_eval_ms.append((time.perf_counter() - t0) * 1000)
    if gr["status"] != "ok":
        continue
    # endpoint with fire counting
    fires["n"] = 0
    t0 = time.perf_counter()
    r = client.post("/predict-skin", files={"file": (os.path.basename(p), data, "image/jpeg")})
    el = (time.perf_counter() - t0) * 1000
    b = r.json()
    if r.status_code == 200 and "skinClass" in b:
        gate_passed += 1
        per_req_fires.append(fires["n"])
        endpoint_ms.append(el)
h.remove()

out = {
    "n_gate_passed": gate_passed,
    "forward_fires_per_endpoint_request": per_req_fires,
    "dedup_confirmed_single_forward": all(n == 1 for n in per_req_fires),
    "endpoint_ms": {"p50": round(statistics.median(endpoint_ms), 1),
                    "mean": round(statistics.mean(endpoint_ms), 1),
                    "min": round(min(endpoint_ms), 1), "max": round(max(endpoint_ms), 1)},
    "offline_raw_forward_ms": {"p50": round(statistics.median(raw_fwd_ms), 1),
                               "agent087_ref_p50": 22.35},
    "offline_gate_evaluate_ms": {"p50": round(statistics.median(gate_eval_ms), 1),
                                 "agent087_ref_p50": 31.35},
}
print(json.dumps(out, indent=1))
with open(os.path.join(P2, "regression", "agent-094d_latency_diag.json"), "w") as f:
    json.dump(out, f, indent=1)
