import json
from collections import defaultdict
import paho.mqtt.client as mqtt
from common import encode_weights, decode_weights

BROKER = "localhost"
PORT = 1883
EXPECTED_CLIENTS = 3

round_buffer = defaultdict(dict)
latest_round = 0


def fed_avg(client_updates: dict) -> dict:
    total_samples = sum(n for _, n in client_updates.values())
    first_state = next(iter(client_updates.values()))[0]
    return {
        k: sum(state[k].float() * (n / total_samples) for state, n in client_updates.values())
        for k in first_state.keys()
    }


def on_connect(client, userdata, flags, reason_code, properties=None):
    print(f"[SERVER] Connected to Mosquitto (rc={reason_code})")
    client.subscribe("fl/client/+/update", qos=1)


def on_message(client, userdata, msg):
    global latest_round
    payload = json.loads(msg.payload.decode("utf-8"))
    cid = payload["client_id"]
    rid = payload["round_id"]

    if rid <= latest_round:
        return  # Ignore stale updates

    state_dict = decode_weights(payload["weights"])
    round_buffer[rid][cid] = (state_dict, payload["num_samples"])
    print(
        f"[SERVER] Round {rid} | Got {cid} "
        f"(acc={payload['acc']:.4f}, drift={payload['drift']}) "
        f"[{len(round_buffer[rid])}/{EXPECTED_CLIENTS}]"
    )

    if len(round_buffer[rid]) >= EXPECTED_CLIENTS:
        global_state = fed_avg(round_buffer[rid])
        out_msg = {"round_id": rid, "weights": encode_weights(global_state)}
        client.publish("fl/global/weights", json.dumps(out_msg), qos=1, retain=True)
        print(f"[SERVER] ---> Broadcasted Global LeNet-5 for Round {rid}")
        latest_round = rid
        del round_buffer[rid]


server = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="fl_coordinator")
server.on_connect = on_connect
server.on_message = on_message
server.connect(BROKER, PORT, 60)
server.loop_forever()