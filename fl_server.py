import json
from collections import defaultdict
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from common import LeNet5, encode_weights, decode_weights

BROKER = "localhost"   # Use "localhost" when your local Mosquitto broker is running
PORT = 1883
TOPIC_PREFIX = "vipul_fl_lenet_9821"
EXPECTED_CLIENTS = 2

# Load a held-out MNIST test subset (1000 samples) for fast CPU global evaluation each round
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_test = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(Subset(mnist_test, range(1000)), batch_size=128, shuffle=False)
criterion = nn.CrossEntropyLoss()

global_model = LeNet5(n_classes=10)
round_buffer = defaultdict(dict)
latest_round = 0

# Client registration state
assigned_clients = {}
next_client_idx = 0


def evaluate_global(model: nn.Module):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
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
    print(f"[SERVER] Waiting for {EXPECTED_CLIENTS} clients to register...")


def on_message(client, userdata, msg):
    global latest_round, next_client_idx
    payload = json.loads(msg.payload.decode("utf-8"))

    # 1. Handle client ID assignment
    if msg.topic == f"{TOPIC_PREFIX}/register/request":
        temp_id = payload["temp_id"]
        if temp_id not in assigned_clients:
            idx = next_client_idx
            next_client_idx += 1
            cid = f"rpi_{idx + 1}"
            assigned_clients[temp_id] = {"client_id": cid, "client_index": idx % EXPECTED_CLIENTS}
            print(f"[SERVER] Registered {cid} (shard index {idx % EXPECTED_CLIENTS}) [{len(assigned_clients)}/{EXPECTED_CLIENTS}]")

        client.publish(
            f"{TOPIC_PREFIX}/register/response/{temp_id}",
            json.dumps(assigned_clients[temp_id]),
            qos=1,
        )
        return

    # 2. Handle round updates
    cid = payload["client_id"]
    rid = payload["round_id"]

    if rid <= latest_round:
        return

    state_dict = decode_weights(payload["weights"])
    round_buffer[rid][cid] = (state_dict, payload["num_samples"])
    print(
        f"[SERVER] Round {rid} | Received {cid} "
        f"| Acc: {payload['acc']:.4f} | Loss: {payload['loss']:.4f} | Drift: {payload['drift']} "
        f"[{len(round_buffer[rid])}/{EXPECTED_CLIENTS}]"
    )

    if len(round_buffer[rid]) >= EXPECTED_CLIENTS:
        global_state = fed_avg(round_buffer[rid])
        global_model.load_state_dict(global_state)
        g_loss, g_acc = evaluate_global(global_model)

        out_msg = {
            "round_id": rid,
            "global_acc": round(g_acc, 4),
            "global_loss": round(g_loss, 4),
            "weights": encode_weights(global_state),
        }
        client.publish(f"{TOPIC_PREFIX}/global/weights", json.dumps(out_msg), qos=1, retain=True)
        print(f"[SERVER] ===> Round {rid} GLOBAL | Acc: {g_acc:.4f} | Loss: {g_loss:.4f} | Broadcasted!")

        latest_round = rid
        del round_buffer[rid]

import uuid

def on_disconnect(client, userdata, flags, reason_code, properties=None):
    print(f"[SERVER] Disconnected from {BROKER} (rc={reason_code})")

server = mqtt.Client(
    mqtt.CallbackAPIVersion.VERSION2,
    client_id=f"vipul_fl_coord_{uuid.uuid4().hex[:6]}"
)
server.on_connect = on_connect
server.on_disconnect = on_disconnect
server.on_message = on_message
server.connect(BROKER, PORT, 60)
server.loop_forever()