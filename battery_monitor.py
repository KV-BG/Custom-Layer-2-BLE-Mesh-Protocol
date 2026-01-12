import matplotlib.pyplot as plt
from collections import defaultdict

class BatteryMonitor:
    def __init__(self, nodes):
        """
        nodes: list of Node objects
        """
        self.nodes = nodes
        self.history = defaultdict(list)  # node_id -> list of battery levels over time
        self.time_steps = []

    def record(self, step):
        """Call this every simulation frame"""
        self.time_steps.append(step)
        for node in self.nodes:
            self.history[node.id].append(node.battery)

    def plot(self, show=True, save_path=None):
        """Plot battery levels over time"""
        plt.figure(figsize=(12,6))
        for node_id, battery_list in self.history.items():
            plt.plot(self.time_steps, battery_list, label=f'Node {node_id}')
        plt.xlabel("Simulation Step")
        plt.ylabel("Battery Level (%)")
        plt.title("Node Battery Levels Over Time")
        plt.ylim(0, 100)
        plt.grid(True)
        # Optional: only show legend for first few nodes to avoid clutter
        if len(self.nodes) <= 10:
            plt.legend()
        if save_path:
            plt.savefig(save_path, bbox_inches='tight')
        if show:
            plt.show()
