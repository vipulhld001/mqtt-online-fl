import csv
import json
import os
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
latest_round = 0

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


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[SERVER] Connected to {BROKER} (rc={reason_code})")
    client.subscribe(f"{TOPIC_PREFIX}/register/request", qos=1)
    client.subscribe(f"{TOPIC_PREFIX}/client/+/update", qos=1)
    print(f"[SERVER] Ready — waiting for {EXPECTED_CLIENTS} unique clients...")


def on_disconnect(client, userdata, flags, reason_code, properties=None):
    print(f"[SERVER] Disconnected from {BROKER} (rc={reason_code})")


def on_message(client, userdata, msg):
    global latest_round, next_client_idx
    payload = json.loads(msg.payload.decode("utf-8"))

    # 1. Persistent Client Registration
    if msg.topic == f"{TOPIC_PREFIX}/register/request":
        persist_id = payload["persistent_id"]
        if persist_id in assigned_clients:
            info = assigned_clients[persist_id]
            print(f"[SERVER] Re-recognized returning client {info['client_id']} (id={persist_id})")
        else:
            idx = next_client_idx
            next_client_idx += 1
            cid = f"rpi_{idx + 1}"
            info = {"client_id": cid, "client_index": idx % EXPECTED_CLIENTS}
            assigned_clients[persist_id] = info
            print(
                f"[SERVER] Registered NEW client {cid} "
                f"(shard {info['client_index']}) [{len(assigned_clients)}/{EXPECTED_CLIENTS}]"
            )

        info_with_round = {**info, "latest_round": latest_round}
        client.publish(f"{TOPIC_PREFIX}/register/response/{persist_id}", json.dumps(info_with_round), qos=1)
        return

    # 2. Handle Round Updates
    cid = payload["client_id"]
    rid = payload["round_id"]
    if rid <= latest_round:
        return

    state_dict = decode_weights(payload["weights"])
    round_buffer[rid][cid] = (state_dict, payload["num_samples"])
    arrival_order = len(round_buffer[rid])
    client_time = payload.get("client_time_sec", 0.0)

    if arrival_order == 1:
        fastest_by_round[rid] = cid

    with open(TIMING_CSV, "a", newline="") as f:
        csv.writer(f).writerow([rid, cid, arrival_order, client_time, payload["acc"], payload["loss"]])

    print(
        f"[SERVER] Round {rid} | #{arrival_order} {cid} "
        f"| Time: {client_time:.3f}s | Acc: {payload['acc']:.4f} | Loss: {payload['loss']:.4f} "
        f"| Drift: {payload['drift']} [{arrival_order}/{EXPECTED_CLIENTS}]"
    )

    if arrival_order >= EXPECTED_CLIENTS:
        fastest = fastest_by_round.pop(rid, "unknown")

        t_agg_start = time.perf_counter()
        global_state = fed_avg(round_buffer[rid])
        global_model.load_state_dict(global_state)
        agg_time_sec = time.perf_counter() - t_agg_start

        g_loss, g_acc = evaluate_global(global_model, rid)

        with open(GLOBAL_CSV, "a", newline="") as f:
            csv.writer(f).writerow(
                [rid, round(g_acc, 4), round(g_loss, 4), len(round_buffer[rid]), round(agg_time_sec, 6), fastest]
            )

        out_msg = {
            "round_id": rid,
            "global_acc": round(g_acc, 4),
            "global_loss": round(g_loss, 4),
            "agg_time_sec": round(agg_time_sec, 6),
            "weights": encode_weights(global_state),
        }
        client.publish(f"{TOPIC_PREFIX}/global/weights", json.dumps(out_msg), qos=1, retain=True)
        print(
            f"[SERVER] ===> Round {rid} GLOBAL | Acc: {g_acc:.4f} | Loss: {g_loss:.4f} "
            f"| Agg Time: {agg_time_sec * 1000:.2f}ms | Fastest: {fastest}"
        )

        latest_round = rid
        del round_buffer[rid]


server = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"vipul_fl_coord_{uuid.uuid4().hex[:6]}")
server.on_connect = on_connect
server.on_disconnect = on_disconnect
server.on_message = on_message
server.connect(BROKER, PORT, 60)
server.loop_forever()