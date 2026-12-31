import csv
import json
import os
import sys
import threading
import time
import uuid
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from river import metrics, drift
from common import LeNet5, encode_weights, decode_weights, dirichlet_partition

BROKER = "localhost"
PORT = 1883
TOPIC_PREFIX = "vipul_fl_lenet_9821"

ALPHA = 1.0                   # Lower to 0.1 / 0.5 later for stronger non-IID skew
SAMPLES_PER_ROUND = 100       # Online samples per round
LR = 0.01                     # Slightly higher LR with momentum avoids flat Tanh start
MOMENTUM = 0.9
INJECT_DRIFT_AT_ROUND = None  # Must match fl_server.py (set to 6 to test ADWIN drift)

# Optional profile name lets multiple CMD windows on the same PC keep separate persistent IDs
PROFILE = sys.argv[1] if len(sys.argv) > 1 else "default"
ID_FILE = f".client_id_{PROFILE}"
if os.path.exists(ID_FILE):
    with open(ID_FILE, "r") as f:
        PERSIST_ID = f.read().strip()
else:
    PERSIST_ID = f"node_{uuid.uuid4().hex[:8]}"
    with open(ID_FILE, "w") as f:
        f.write(PERSIST_ID)

CLIENT_ID = None
CLIENT_INDEX = None
registered_event = threading.Event()
global_ready = threading.Event()
current_round = 0
training_done = False

model = LeNet5(n_classes=10)
optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
criterion = nn.CrossEntropyLoss()

acc_metric = metrics.Accuracy()
adwin = drift.ADWIN(delta=0.002)


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[{PERSIST_ID}] Connected to {BROKER} (rc={reason_code})", flush=True)
    client.subscribe(f"{TOPIC_PREFIX}/register/response/{PERSIST_ID}", qos=1)
    client.subscribe(f"{TOPIC_PREFIX}/global/weights", qos=1)
    client.publish(f"{TOPIC_PREFIX}/register/request", json.dumps({"persistent_id": PERSIST_ID}), qos=1)


def on_message(client, userdata, msg):
    global CLIENT_ID, CLIENT_INDEX, current_round, training_done, optimizer
    try:
        raw_text = msg.payload.decode("utf-8")
        if not raw_text:
            return
        payload = json.loads(raw_text)

        if msg.topic == f"{TOPIC_PREFIX}/register/response/{PERSIST_ID}":
            CLIENT_ID = payload["client_id"]
            CLIENT_INDEX = payload["client_index"]
            current_round = payload.get("latest_round", 0)
            training_done = payload.get("done", False)
            if payload.get("weights"):
                model.load_state_dict(decode_weights(payload["weights"]))
                optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
                print(f"[{CLIENT_ID}] Loaded Global Model Round {current_round} on startup.", flush=True)
            print(
                f"[{CLIENT_ID}] Recognized by server "
                f"(shard {CLIENT_INDEX}, starting after round {current_round}, done={training_done})",
                flush=True,
            )
            registered_event.set()
            return

        if msg.topic == f"{TOPIC_PREFIX}/global/weights":
            if CLIENT_ID is None:
                return
            if payload["round_id"] > current_round:
                model.load_state_dict(decode_weights(payload["weights"]))
                optimizer = optim.SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
                current_round = payload["round_id"]
                training_done = payload.get("done", False)
                print(
                    f"[{CLIENT_ID}] Synced Global Model Round {current_round} "
                    f"(Global Acc: {payload['global_acc']:.4f}, Global Loss: {payload['global_loss']:.4f}, Done: {training_done})",
                    flush=True,
                )
                global_ready.set()

    except Exception as e:
        print(f"[{CLIENT_ID or PERSIST_ID} ERROR] Failed handling message on {msg.topic}: {e}", flush=True)


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=PERSIST_ID)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT, 60)
client.loop_start()

print(f"[{PERSIST_ID}] Waiting for server recognition...", flush=True)
if not registered_event.wait(timeout=30.0):
    client.loop_stop()
    client.disconnect()
    raise TimeoutError("Could not register with FL server. Is fl_server.py running?")

CLIENT_CSV = f"{CLIENT_ID}_metrics.csv"
if not os.path.exists(CLIENT_CSV):
    with open(CLIENT_CSV, "w", newline="") as f:
        csv.writer(f).writerow(["round_id", "local_acc", "avg_loss", "drift_detected", "client_time_sec"])

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
all_labels = mnist_train.targets.numpy()
client_indices = dirichlet_partition(all_labels, num_clients=3, alpha=ALPHA, seed=42)[CLIENT_INDEX]

cursor = 0
while not training_done:
    r = current_round + 1
    drift_flag = False
    round_loss_sum = 0.0
    t_start = time.perf_counter()

    for s in range(1, SAMPLES_PER_ROUND + 1):
        idx = client_indices[cursor % len(client_indices)]
        cursor += 1
        img_tensor, label = mnist_train[idx]
        x_t = img_tensor.view(1, -1)

        y = int(9 - label) if (INJECT_DRIFT_AT_ROUND and r >= INJECT_DRIFT_AT_ROUND) else int(label)
        y_t = torch.tensor([y], dtype=torch.long)

        # 1. Prequential Test (before training on this sample)
        model.eval()
        with torch.no_grad():
            logits = model(x_t)
            sample_loss = criterion(logits, y_t).item()
            y_pred = int(logits.argmax(dim=1).item())
            round_loss_sum += sample_loss

        is_error = 0 if y_pred == y else 1
        acc_metric.update(y, y_pred)

        # 2. ADWIN Online Drift Detection
        adwin.update(is_error)
        if adwin.drift_detected:
            drift_flag = True
            print(f"  [!] [{CLIENT_ID}] ADWIN DRIFT DETECTED at Round {r}, Sample {s}!", flush=True)

        # 3. Online Update (single-sample step, batch_size=1)
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x_t), y_t)
        loss.backward()
        optimizer.step()

        if s % 25 == 0 or s == SAMPLES_PER_ROUND:
            print(
                f"  [{CLIENT_ID}] Round {r} | Sample {s}/{SAMPLES_PER_ROUND} "
                f"| Loss: {sample_loss:.4f} | Prequential Acc: {acc_metric.get():.4f}",
                flush=True,
            )

    client_time_sec = time.perf_counter() - t_start
    avg_round_loss = round_loss_sum / SAMPLES_PER_ROUND

    with open(CLIENT_CSV, "a", newline="") as f:
        csv.writer(f).writerow(
            [r, round(acc_metric.get(), 4), round(avg_round_loss, 4), int(drift_flag), round(client_time_sec, 4)]
        )

    update_msg = {
        "client_id": CLIENT_ID,
        "round_id": r,
        "num_samples": SAMPLES_PER_ROUND,
        "acc": round(acc_metric.get(), 4),
        "loss": round(avg_round_loss, 4),
        "drift": drift_flag,
        "client_time_sec": round(client_time_sec, 4),
        "weights": encode_weights(model.state_dict()),
    }
    client.publish(f"{TOPIC_PREFIX}/client/{CLIENT_ID}/update", json.dumps(update_msg), qos=1)
    print(
        f"[{CLIENT_ID}] Round {r} DONE | Acc: {acc_metric.get():.4f} "
        f"| Avg Loss: {avg_round_loss:.4f} | Time: {client_time_sec:.3f}s | Drift: {drift_flag}",
        flush=True,
    )

    global_ready.clear()
    if not global_ready.wait(timeout=60.0):
        print(f"[{CLIENT_ID}] Timeout waiting for global model; proceeding.", flush=True)

print(f"[{CLIENT_ID}] Session complete at Round {current_round}. Exiting cleanly.", flush=True)
time.sleep(1)
client.loop_stop()
client.disconnect()