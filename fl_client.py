import json
import sys
import threading
import numpy as np
import paho.mqtt.client as mqtt
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from river import metrics, drift
from deep_river import classification
from common import LeNet5, encode_weights, decode_weights, dirichlet_partition

# Pass client index via CLI: python fl_client.py 0  (use 0, 1, 2 for the 3 Pis)
CLIENT_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0
CLIENT_ID = f"rpi_{CLIENT_INDEX + 1}"
BROKER = "192.168.1.50"   # <-- Replace with your Windows PC's IPv4 address
PORT = 1883

ALPHA = 0.5               # Dirichlet non-IID concentration parameter
NUM_ROUNDS = 10           # Simulated hourly rounds
SAMPLES_PER_ROUND = 20    # Online samples seen per round (mimics hourly stream)

# 1. Load MNIST & deterministically select this Pi's Dirichlet shard
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
all_labels = np.array(mnist_train.targets)
client_indices = dirichlet_partition(all_labels, num_clients=3, alpha=ALPHA, seed=42)[CLIENT_INDEX]
print(f"[{CLIENT_ID}] Assigned {len(client_indices)} MNIST samples (Dirichlet alpha={ALPHA})")

# 2. Wrap PyTorch LeNet-5 in deep-river Classifier
model = classification.Classifier(
    module=LeNet5(n_classes=10),
    loss_fn=nn.CrossEntropyLoss(),
    optimizer_fn=optim.SGD,
    lr=0.01,
    device="cpu"
)
acc_metric = metrics.Accuracy()
adwin = drift.ADWIN(delta=0.002)

# 3. MQTT sync state
current_round = 0
global_ready = threading.Event()


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[{CLIENT_ID}] Connected to Mosquitto at {BROKER} (rc={reason_code})")
    client.subscribe("fl/global/weights", qos=1)


def on_message(client, userdata, msg):
    global current_round
    payload = json.loads(msg.payload.decode("utf-8"))
    if payload["round_id"] > current_round:
        model.module.load_state_dict(decode_weights(payload["weights"]))
        current_round = payload["round_id"]
        print(f"[{CLIENT_ID}] Synced Global Model for Round {current_round}")
        global_ready.set()


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=CLIENT_ID)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT, 60)
client.loop_start()

# 4. Run sequential online learning rounds
cursor = 0
for r in range(1, NUM_ROUNDS + 1):
    drift_flag = False
    for _ in range(SAMPLES_PER_ROUND):
        idx = client_indices[cursor % len(client_indices)]
        cursor += 1
        img_tensor, label = mnist_train[idx]
        flat = img_tensor.view(-1).numpy()
        x = {f"p{i}": float(flat[i]) for i in range(784)}
        y = int(label)

        y_pred = model.predict_one(x)
        is_error = 0 if y_pred == y else 1
        acc_metric.update(y, y_pred)
        adwin.update(is_error)
        if adwin.drift_detected:
            drift_flag = True

        model.learn_one(x, y)

    update_msg = {
        "client_id": CLIENT_ID,
        "round_id": r,
        "num_samples": SAMPLES_PER_ROUND,
        "acc": round(acc_metric.get(), 4),
        "drift": drift_flag,
        "weights": encode_weights(model.module.state_dict())
    }
    client.publish(f"fl/client/{CLIENT_ID}/update", json.dumps(update_msg), qos=1)
    print(f"[{CLIENT_ID}] Round {r}/{NUM_ROUNDS} | Acc: {acc_metric.get():.4f} | Drift: {drift_flag}")

    global_ready.clear()
    if not global_ready.wait(timeout=60.0):
        print(f"[{CLIENT_ID}] Timeout waiting for global model; proceeding.")

client.loop_stop()
client.disconnect()