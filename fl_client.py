import json
import threading
import time
import uuid
import paho.mqtt.client as mqtt
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from river import metrics, drift
from deep_river import classification
from common import LeNet5, encode_weights, decode_weights, dirichlet_partition

BROKER = "localhost"  # Match fl_server.py
PORT = 1883
TOPIC_PREFIX = "vipul_fl_lenet_9821"

ALPHA = 0.5
NUM_ROUNDS = 10
SAMPLES_PER_ROUND = 20

# Temporary unique ID used only for server registration
TEMP_ID = f"pending_{uuid.uuid4().hex[:8]}"
CLIENT_ID = None
CLIENT_INDEX = None

registered_event = threading.Event()
global_ready = threading.Event()
current_round = 0

# Wrap PyTorch LeNet-5 in deep-river Classifier
model = classification.Classifier(
    module=LeNet5(n_classes=10),
    loss_fn=nn.CrossEntropyLoss(),
    optimizer_fn=optim.SGD,
    lr=0.01,
    device="cpu",
)
acc_metric = metrics.Accuracy()
adwin = drift.ADWIN(delta=0.002)
ce_loss_fn = nn.CrossEntropyLoss()


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[{TEMP_ID}] Connected to {BROKER} (rc={reason_code})")
    client.subscribe(f"{TOPIC_PREFIX}/register/response/{TEMP_ID}", qos=1)
    client.subscribe(f"{TOPIC_PREFIX}/global/weights", qos=1)
    client.publish(f"{TOPIC_PREFIX}/register/request", json.dumps({"temp_id": TEMP_ID}), qos=1)


def on_message(client, userdata, msg):
    global CLIENT_ID, CLIENT_INDEX, current_round
    payload = json.loads(msg.payload.decode("utf-8"))

    if msg.topic == f"{TOPIC_PREFIX}/register/response/{TEMP_ID}":
        CLIENT_ID = payload["client_id"]
        CLIENT_INDEX = payload["client_index"]
        print(f"[{CLIENT_ID}] Assigned by server (shard index {CLIENT_INDEX})")
        registered_event.set()
        return

    if msg.topic == f"{TOPIC_PREFIX}/global/weights":
        if payload["round_id"] > current_round:
            model.module.load_state_dict(decode_weights(payload["weights"]))
            current_round = payload["round_id"]
            print(
                f"[{CLIENT_ID}] Synced Global Model Round {current_round} "
                f"(Global Acc: {payload['global_acc']:.4f}, Global Loss: {payload['global_loss']:.4f})"
            )
            global_ready.set()


client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=TEMP_ID)
client.on_connect = on_connect
client.on_message = on_message
client.connect(BROKER, PORT, 60)
client.loop_start()

print(f"[{TEMP_ID}] Waiting for server to assign client ID...")
if not registered_event.wait(timeout=30.0):
    raise TimeoutError("Could not register with FL server. Is fl_server.py running?")

# Load MNIST & deterministically select this client's Dirichlet shard
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])
mnist_train = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
all_labels = mnist_train.targets.numpy()
client_indices = dirichlet_partition(all_labels, num_clients=3, alpha=ALPHA, seed=42)[CLIENT_INDEX]
print(f"[{CLIENT_ID}] Assigned {len(client_indices)} MNIST samples (Dirichlet alpha={ALPHA})")

# Run sequential online learning rounds
cursor = 0
for r in range(1, NUM_ROUNDS + 1):
    drift_flag = False
    round_loss_sum = 0.0

    for s in range(1, SAMPLES_PER_ROUND + 1):
        idx = client_indices[cursor % len(client_indices)]
        cursor += 1
        img_tensor, label = mnist_train[idx]
        flat = img_tensor.view(-1).numpy()
        x = {f"p{i}": float(flat[i]) for i in range(784)}
        y = int(label)

        # Compute exact Cross-Entropy loss before the update step
        with torch.no_grad():
            x_t = torch.tensor(flat, dtype=torch.float32).unsqueeze(0)
            y_t = torch.tensor([y], dtype=torch.long)
            sample_loss = ce_loss_fn(model.module(x_t), y_t).item()
            round_loss_sum += sample_loss

        y_pred = model.predict_one(x)
        is_error = 0 if y_pred == y else 1
        acc_metric.update(y, y_pred)
        adwin.update(is_error)
        if adwin.drift_detected:
            drift_flag = True

        model.learn_one(x, y)

        if s % 5 == 0 or s == SAMPLES_PER_ROUND:
            print(
                f"  [{CLIENT_ID}] Round {r} | Sample {s}/{SAMPLES_PER_ROUND} "
                f"| Sample Loss: {sample_loss:.4f} | Running Acc: {acc_metric.get():.4f}"
            )

    avg_round_loss = round_loss_sum / SAMPLES_PER_ROUND
    update_msg = {
        "client_id": CLIENT_ID,
        "round_id": r,
        "num_samples": SAMPLES_PER_ROUND,
        "acc": round(acc_metric.get(), 4),
        "loss": round(avg_round_loss, 4),
        "drift": drift_flag,
        "weights": encode_weights(model.module.state_dict()),
    }
    client.publish(f"{TOPIC_PREFIX}/client/{CLIENT_ID}/update", json.dumps(update_msg), qos=1)
    print(
        f"[{CLIENT_ID}] Round {r}/{NUM_ROUNDS} DONE "
        f"| Acc: {acc_metric.get():.4f} | Avg Loss: {avg_round_loss:.4f} | Drift: {drift_flag}"
    )

    global_ready.clear()
    if not global_ready.wait(timeout=60.0):
        print(f"[{CLIENT_ID}] Timeout waiting for global model; proceeding.")

time.sleep(1)
client.loop_stop()
client.disconnect()