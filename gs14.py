import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from node import Node
from battery_monitor import BatteryMonitor

# --- CONFIGURATION ---
NUM_NODES = 50
AREA_SIZE = 100
BLUETOOTH_RANGE = 20
SPEED = 1.0
MAX_FRAMES = 500
ALPHA = 0.05  # battery vs distance weight

# --- CONNECTIONS ---
active_connections = []
click_buffer = []

# --- INITIALIZE NODES ---
nodes = [Node(i, np.random.rand(2) * AREA_SIZE,
              (np.random.rand(2) - 0.5) * SPEED,
              battery=100.0) for i in range(NUM_NODES)]
monitor = BatteryMonitor(nodes)

# --- RECOVERY TRACKING ---
failure_frame = None
all_messages_blocked = False
recovery_frame = None
recovery_times = []  # list of (failure_frame, recovery_frame)

# --- PLOT SETUP ---
fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(0, AREA_SIZE)
ax.set_ylim(0, AREA_SIZE)
ax.axis("off")

node_positions = np.array([node.pos for node in nodes])
node_scatter = ax.scatter(node_positions[:,0], node_positions[:,1],
                          s=50, c='green', edgecolors='k', alpha=1.0)

edge_collection = LineCollection([], colors='#ccffcc', linewidths=1)
ax.add_collection(edge_collection)
path_collection = LineCollection([], colors='red', linewidths=3)
ax.add_collection(path_collection)

# --- CLICK HANDLER ---
def get_closest_node(x, y):
    return min(nodes, key=lambda n: np.linalg.norm(n.pos - np.array([x, y])))

def on_click(event):
    """Left-click: select connection | Right-click: fail node"""
    global click_buffer, active_connections, failure_frame, all_messages_blocked
    if event.xdata is None or event.ydata is None:
        return

    clicked_node = get_closest_node(event.xdata, event.ydata)

    # Robust click detection
    # LEFT CLICK = 1, RIGHT CLICK = 3 (Windows/Linux) / 2 (Mac)
    if event.button == 1:  # left-click
        click_buffer.append(clicked_node)
        if len(click_buffer) == 2:
            src_node, dst_node = click_buffer
            if src_node.id != dst_node.id:
                active_connections.append((src_node.id, dst_node.id))
            click_buffer.clear()
    elif event.button in [3, 2]:  # right-click (Windows/Linux) or Mac
        if clicked_node.state != "failed":
            clicked_node.state = "failed"
            failure_frame = None
            all_messages_blocked = True
            print(f"Node {clicked_node.id} manually FAILED via click")

fig.canvas.mpl_connect('button_press_event', on_click)

# --- NODE COLOR / SIZE HELPER ---
def node_color_and_size(node, articulation_points=set()):
    if node.state == "failed":
        color = "black"
    elif node.is_source:
        color = "yellow"
    elif node.is_target:
        color = "cyan"
    elif node.relay_count > 0:
        color = "gray"
    elif node.id in articulation_points:
        color = "orange"  # critical node
    elif node.state == "depleted":
        color = "red"
    else:
        color = "green"
    size = 30 + node.battery*0.7
    alpha = max(node.battery/100, 0.2)
    return color, size, alpha

# --- GREEDY BATTERY-AWARE ROUTING ---
message_energy_log = []

def greedy_battery_path(G, src_id, dst_id):
    path = [src_id]
    visited = set(path)
    current = src_id
    while current != dst_id:
        neighbors = [n for n in G.neighbors(current) if n not in visited and nodes[n].state=="available"]
        if not neighbors:
            return None
        dst_pos = nodes[dst_id].pos
        scores = [(nodes[n].battery - ALPHA * np.linalg.norm(nodes[n].pos - dst_pos), n) for n in neighbors]
        scores.sort(reverse=True)
        next_node = scores[0][1]
        path.append(next_node)
        visited.add(next_node)
        current = next_node
    return path

# --- UPDATE FUNCTION ---
def update(frame):
    global failure_frame, recovery_frame, all_messages_blocked

    # MOVE NODES
    for node in nodes:
        node.move(AREA_SIZE)

    # BUILD GRAPH
    G = nx.Graph()
    G.add_nodes_from([n.id for n in nodes if n.state != "failed"])
    for i in range(NUM_NODES):
        for j in range(i+1, NUM_NODES):
            if nodes[i].state != "failed" and nodes[j].state != "failed":
                if np.linalg.norm(nodes[i].pos - nodes[j].pos) <= BLUETOOTH_RANGE:
                    G.add_edge(nodes[i].id, nodes[j].id)

    # RESET NODE STATES
    for node in nodes:
        node.relay_count = 0
        node.is_source = False
        node.is_target = False

    all_path_edges = []
    status_lines = []

    # --- MULTI-CONNECTION ROUTING ---
    for src_id, dst_id in active_connections:
        src_node = nodes[src_id]
        dst_node = nodes[dst_id]
        if src_node.state=="failed" or dst_node.state=="failed":
            status_lines.append(f"{src_id} → {dst_id}: BLOCKED (source/target failed)")
            continue
        src_node.is_source = True
        dst_node.is_target = True

        path = greedy_battery_path(G, src_id, dst_id)
        if not path:
            status_lines.append(f"{src_id} → {dst_id}: BLOCKED")
            continue

        edges = list(zip(path, path[1:]))
        all_path_edges.extend(edges)

        # Loop Killer
        message_forwarded = set()
        for nid in path[1:-1]:
            if nid not in message_forwarded:
                nodes[nid].relay_count += 1
                message_forwarded.add(nid)

        energy_used = sum([0.5 for nid in path[1:-1]])
        message_energy_log.append((src_id,dst_id,len(path)-1,energy_used))
        status_lines.append(f"{src_id} → {dst_id}: CONNECTED ({len(path)-1} hops)")

    # --- CHECK RECOVERY ---
    if all_messages_blocked:
        blocked_count = sum(
            1 for src_id, dst_id in active_connections
            if nodes[src_id].state=="failed" or nodes[dst_id].state=="failed" or
               greedy_battery_path(G, src_id, dst_id) is None
        )
        if blocked_count == 0:
            recovery_frame = frame
            all_messages_blocked = False
            print(f"Network recovered at frame {recovery_frame}")
            if failure_frame is not None:
                recovery_times.append((failure_frame, recovery_frame))

    # --- UPDATE BATTERY ---
    for node in nodes:
        if node.relay_count > 0:
            node.drain_battery(relay_drain=0.5, idle_drain=0.0)
        elif node.state=="available":
            node.drain_battery(relay_drain=0.0, idle_drain=0.01)
        node.update_state()

    monitor.record(frame)

    # --- ARTICULATION POINTS ---
    art_points = set(nx.articulation_points(G))

    # --- VISUALIZATION ---
    node_positions = np.array([node.pos for node in nodes])
    node_scatter.set_offsets(node_positions)
    colors, sizes, alphas = zip(*[node_color_and_size(n, articulation_points=art_points) for n in nodes])
    node_scatter.set_color(colors)
    node_scatter.set_sizes(sizes)
    node_scatter.set_alpha(alphas)

    edges = [(nodes[u].pos, nodes[v].pos) for u,v in G.edges()]
    edge_collection.set_segments(edges)
    if all_path_edges:
        path_edges = [(nodes[u].pos, nodes[v].pos) for u,v in all_path_edges]
        path_collection.set_segments(path_edges)
        path_widths = [2 + 2 * min(nodes[u].battery, nodes[v].battery)/100 for u,v in all_path_edges]
        path_collection.set_linewidths(path_widths)
    else:
        path_collection.set_segments([])

    num_components = nx.number_connected_components(G)
    recovery_msg = f" | Recovered in {recovery_frame - failure_frame} frames" if recovery_frame else ""
    status_msg = "\n".join(status_lines)
    ax.set_title(f"Week 3: Interactive Resilience | Components: {num_components}{recovery_msg}\n{status_msg}", fontsize=10)

# --- RUN SIMULATION ---
ani = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=50, blit=False, repeat=False)

# --- Show animation (blocking) ---
plt.show(block=True)  # ensures animation finishes before recovery plot

# --- PLOT RECOVERY TIMES AFTER ANIMATION ---
if recovery_times:
    durations = [r - f for f,r in recovery_times]
    frames_idx = range(1, len(durations)+1)
    plt.figure(figsize=(8,5))
    plt.bar(frames_idx, durations, color='orange')
    plt.xlabel("Failure Event #")
    plt.ylabel("Recovery Time (frames)")
    plt.title("Network Recovery Times After Node Failures")
    plt.xticks(frames_idx)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()
