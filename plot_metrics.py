import glob
import pandas as pd
import matplotlib.pyplot as plt

global_df = pd.read_csv("global_metrics.csv")
timing_df = pd.read_csv("client_timings.csv")
client_files = sorted(glob.glob("rpi_*_metrics.csv"))

print("\n=== Client Speed Leaderboard ===")
summary = (
    timing_df.groupby("client_id")
    .agg(
        mean_time_sec=("client_time_sec", "mean"),
        avg_arrival_rank=("arrival_order", "mean"),
        first_place_wins=("arrival_order", lambda s: (s == 1).sum()),
    )
    .sort_values("mean_time_sec")
)
print(summary)
print(f"\nMean Server FedAvg Aggregation Time: {global_df['agg_time_sec'].mean() * 1000:.2f} ms\n")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(17, 4.8))

# 1. Accuracy
ax1.plot(global_df["round_id"], global_df["global_acc"], "k-o", linewidth=2.5, label="Global (FedAvg)")
for f in client_files:
    cid = f.replace("_metrics.csv", "")
    df = pd.read_csv(f)
    ax1.plot(df["round_id"], df["local_acc"], "--o", alpha=0.85, label=f"{cid} (Online)")
    drifts = df[df["drift_detected"] == 1]
    if not drifts.empty:
        ax1.scatter(drifts["round_id"], drifts["local_acc"], color="red", s=90, zorder=5, label=f"{cid} Drift")

ax1.set_title("Global vs. Local Prequential Accuracy", fontweight="bold")
ax1.set_xlabel("Round")
ax1.set_ylabel("Accuracy")
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8)

# 2. Loss
ax2.plot(global_df["round_id"], global_df["global_loss"], "k-o", linewidth=2.5, label="Global (FedAvg)")
for f in client_files:
    cid = f.replace("_metrics.csv", "")
    df = pd.read_csv(f)
    ax2.plot(df["round_id"], df["avg_loss"], "--o", alpha=0.85, label=f"{cid} (Online)")

ax2.set_title("Global vs. Local Average Loss", fontweight="bold")
ax2.set_xlabel("Round")
ax2.set_ylabel("Cross-Entropy Loss")
ax2.grid(alpha=0.3)
ax2.legend(fontsize=8)

# 3. Timing
for cid, grp in timing_df.groupby("client_id"):
    ax3.plot(grp["round_id"], grp["client_time_sec"], "-o", linewidth=1.8, label=f"{cid} Compute (s)")

ax3.set_title("Execution & Aggregation Timing", fontweight="bold")
ax3.set_xlabel("Round")
ax3.set_ylabel("Client Compute Time (s)", fontweight="bold")
ax3.grid(alpha=0.3)

ax3_right = ax3.twinx()
ax3_right.plot(
    global_df["round_id"],
    global_df["agg_time_sec"] * 1000,
    "k--s",
    linewidth=2.0,
    label="Server FedAvg (ms)",
)
ax3_right.set_ylabel("Server Agg Time (ms)", fontweight="bold", color="black")

lines_left, labels_left = ax3.get_legend_handles_labels()
lines_right, labels_right = ax3_right.get_legend_handles_labels()
ax3.legend(lines_left + lines_right, labels_left + labels_right, fontsize=8, loc="best")

plt.tight_layout()
plt.savefig("fl_online_results.png", dpi=200)
plt.show()