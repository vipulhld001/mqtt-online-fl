import csv
import json
import os
import threading
import time
import uuid
from collections import defaultdict
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from common import LeNet5, encode_weights, decode_weights

BROKER = "localhost"
PORT = 1883
TOPIC_PREFIX = "vipul_fl_lenet_9821"

EXPECTED_CLIENTS = 3
MIN_CLIENTS = 2               # Aggregate with at least 2 clients if someone drops
ROUND_TIMEOUT_SEC = 15.0      # Max seconds to wait after the FIRST update of a round arrives
ROUNDS_PER_SESSION = 20       # Set to None for infinite continuous online learning
INJECT_DRIFT_AT_ROUND = None  # Must match fl_client.py (set to 6 to test ADWIN drift)

GLOBAL_CSV = "global_metrics.csv"
TIMING_CSV = "client_timings.csv"

if not os.path.exists(GLOBAL_CSV):
    with open(GLOBAL_CSV, "w", newline="") as f:
        csv.writer(f).writerow(
            ["round_id", "global_acc", "global_loss", "num_clients", "agg_time_sec", "fastest_client"]
        )

if not os.path.exists(TIMING_CSV):
    with open(TIMING_CSV, "w", newline="") as f:
        csv.writer(f).writerow(
            ["round_id", "client_id", "arrival_order", "client_time_sec", "acc", "loss"]
        )

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(Subset(mnist_test, range(1000)), batch_size=128, shuffle=False)
criterion = nn.CrossEntropyLoss()

global_model = LeNet5(n_classes=10)
round_buffer = defaultdict(dict)
fastest_by_round = {}
round_timers = {}
state_lock = threading.Lock()

latest_round = 0
session_target_round = ROUNDS_PER_SESSION

assigned_clients = {}
next_client_idx = 0


def evaluate_global(model: nn.Module, round_id: int):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            if INJECT_DRIFT_AT_ROUND and round_id >= INJECT_DRIFT_AT_ROUND:
                labels = 9 - labels
            outputs = model(images.view(images.size(0), -1))
            loss = criterion(outputs, labels)
            total_loss += loss.item() * labels.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return total_loss / total, correct / total


def fed_avg(client_updates: dict) -> dict:
    total_samples = sum(n for _, n in client_updates.values())
    first_state = next(iter(client_updates.values()))[0]
    return {
        k: sum(state[k].float() * (n / total_samples) for state, n in client_updates.values())
        for k in first_state.keys()
    }


def finalize_round(client, rid: int):
    """Aggregate and broadcast Round `rid` using whichever clients arrived."""
    global latest_round
    with state_lock:
        if rid <= latest_round or rid not in round_buffer:
            return

        updates = round_buffer.pop(rid)
        timer = round_timers.pop(rid, None)
        if timer:
            timer.cancel()

        if len(updates) < MIN_CLIENTS:
            fastest_by_round.pop(rid, None)
            print(
                f"[SERVER] Round {rid} dropped: only {len(updates)}/{MIN_CLIENTS} "
                "minimum clients arrived before timeout.",
                flush=True,
            )
            return

        fastest = fastest_by_round.pop(rid, "unknown")

        t_agg_start = time.perf_counter()
        global_state = fed_avg(updates)
        global_model.load_state_dict(global_state)
        agg_time_sec = time.perf_counter() - t_agg_start

        g_loss, g_acc = evaluate_global(global_model, rid)

        with open(GLOBAL_CSV, "a", newline="") as f:
            csv.writer(f).writerow(
                [rid, round(g_acc, 4), round(g_loss, 4), len(updates), round(agg_time_sec, 6), fastest]
            )

        is_done = (ROUNDS_PER_SESSION is not None) and (rid >= session_target_round)
        out_msg = {
            "round_id": rid,
            "global_acc": round(g_acc, 4),
            "global_loss": round(g_loss, 4),
            "agg_time_sec": round(agg_time_sec, 6),
            "done": is_done,
            "weights": encode_weights(global_state),
        }
        client.publish(f"{TOPIC_PREFIX}/global/weights", json.dumps(out_msg), qos=1, retain=False)
        print(
            f"[SERVER] ===> Round {rid} GLOBAL ({len(updates)}/{EXPECTED_CLIENTS} clients) "
            f"| Acc: {g_acc:.4f} | Loss: {g_loss:.4f} "
            f"| Agg Time: {agg_time_sec * 1000:.2f}ms | Fastest: {fastest} | Done: {is_done}",
            flush=True,
        )

        latest_round = rid


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[SERVER] Connected to {BROKER} (rc={reason_code})", flush=True)
    # Clear any stale retained global weights left on the broker from prior runs
    client.publish(f"{TOPIC_PREFIX}/global/weights", payload="", qos=1, retain=True)
    client.subscribe(f"{TOPIC_PREFIX}/register/request", qos=1)
    client.subscribe(f"{TOPIC_PREFIX}/client/+/update", qos=1)
    target_label = f"{session_target_round}" if ROUNDS_PER_SESSION is not None else "INFINITE"
    print(
        f"[SERVER] Ready — expecting {EXPECTED_CLIENTS} clients "
        f"(quorum={MIN_CLIENTS}, timeout={ROUND_TIMEOUT_SEC}s, session_target={target_label})...",
        flush=True,
    )


def on_disconnect(client, userdata, flags, reason_code, properties=None):
    print(f"[SERVER] Disconnected from {BROKER} (rc={reason_code})", flush=True)


def on_message(client, userdata, msg):
    global next_client_idx, session_target_round
    try:
        raw_text = msg.payload.decode("utf-8")
        if not raw_text:
            return
        payload = json.loads(raw_text)

        # 1. Persistent Client Registration & Automatic New Session Rollover
        if msg.topic == f"{TOPIC_PREFIX}/register/request":
            persist_id = payload["persistent_id"]
            with state_lock:
                if persist_id in assigned_clients:
                    info = assigned_clients[persist_id]
                    print(
                        f"[SERVER] Re-recognized returning client {info['client_id']} (id={persist_id})",
                        flush=True,
                    )
                else:
                    idx = next_client_idx
                    next_client_idx += 1
                    cid = f"rpi_{idx + 1}"
                    info = {"client_id": cid, "client_index": idx % EXPECTED_CLIENTS}
                    assigned_clients[persist_id] = info
                    print(
                        f"[SERVER] Registered NEW client {cid} "
                        f"(shard {info['client_index']}) [{len(assigned_clients)}/{EXPECTED_CLIENTS}]",
                        flush=True,
                    )

                if ROUNDS_PER_SESSION is not None and latest_round >= session_target_round:
                    session_target_round = latest_round + ROUNDS_PER_SESSION
                    print(
                        f"[SERVER] Starting NEW session! Target round advanced to {session_target_round}",
                        flush=True,
                    )

                info_with_round = {
                    **info,
                    "latest_round": latest_round,
                    "done": False,
                    # Always send current global weights directly on registration
                    "weights": encode_weights(global_model.state_dict()),
                }

            client.publish(f"{TOPIC_PREFIX}/register/response/{persist_id}", json.dumps(info_with_round), qos=1)
            return

        # 2. Handle Round Updates
        cid = payload["client_id"]
        rid = payload["round_id"]
        state_dict = decode_weights(payload["weights"])
        client_time = payload.get("client_time_sec", 0.0)

        with state_lock:
            if rid <= latest_round:
                return

            round_buffer[rid][cid] = (state_dict, payload["num_samples"])
            arrival_order = len(round_buffer[rid])

            if arrival_order == 1:
                fastest_by_round[rid] = cid
                t = threading.Timer(ROUND_TIMEOUT_SEC, finalize_round, args=(client, rid))
                t.daemon = True
                round_timers[rid] = t
                t.start()

            with open(TIMING_CSV, "a", newline="") as f:
                csv.writer(f).writerow([rid, cid, arrival_order, client_time, payload["acc"], payload["loss"]])

            print(
                f"[SERVER] Round {rid} | #{arrival_order} {cid} "
                f"| Time: {client_time:.3f}s | Acc: {payload['acc']:.4f} | Loss: {payload['loss']:.4f} "
                f"| Drift: {payload['drift']} [{arrival_order}/{EXPECTED_CLIENTS}]",
                flush=True,
            )

        # Fast path: aggregate immediately if all expected clients arrived
        if arrival_order >= EXPECTED_CLIENTS:
            finalize_round(client, rid)

    except Exception as e:
        print(f"[SERVER ERROR] Failed handling message on {msg.topic}: {e}", flush=True)


server = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"vipul_fl_coord_{uuid.uuid4().hex[:6]}")
server.on_connect = on_connect
server.on_disconnect = on_disconnect
server.on_message = on_message
server.connect(BROKER, PORT, 60)
server.loop_forever()