import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from node import Node
from battery_monitor import BatteryMonitor  # Import the monitor

# --- CONFIGURATION ---
NUM_NODES = 50
AREA_SIZE = 100
BLUETOOTH_RANGE = 20
SPEED = 1.0
MAX_FRAMES = 2000  # Total frames to run simulation

# --- CONNECTIONS ---
active_connections = []
click_buffer = []

# --- INITIALIZE NODES ---
nodes = [Node(i, np.random.rand(2) * AREA_SIZE,
              (np.random.rand(2) - 0.5) * SPEED,
              battery=100.0) for i in range(NUM_NODES)]

# --- BATTERY MONITOR ---
monitor = BatteryMonitor(nodes)

# --- PLOT SETUP ---
fig, ax = plt.subplots(figsize=(10, 8))

def get_closest_node(x, y):
    min_dist = float('inf')
    closest = None
    for node in nodes:
        dist = np.linalg.norm(node.pos - np.array([x, y]))
        if dist < min_dist:
            min_dist = dist
            closest = node
    return closest

def on_click(event):
    global click_buffer, active_connections
    if event.xdata is None or event.ydata is None:
        return
    clicked_node = get_closest_node(event.xdata, event.ydata)
    click_buffer.append(clicked_node)
    if len(click_buffer) == 2:
        src_node, dst_node = click_buffer
        if src_node.id != dst_node.id:
            active_connections.append((src_node.id, dst_node.id))
        click_buffer.clear()

fig.canvas.mpl_connect('button_press_event', on_click)

# --- NODE COLOR HELPER ---
def node_color(node):
    if node.is_source:
        return "yellow"
    elif node.is_target:
        return "cyan"
    elif node.is_critical:
        return "orange"
    elif node.relay_count > 0:
        return "gray"
    elif node.state == "depleted":
        return "black"
    else:
        return "green"

# --- MAIN UPDATE LOOP ---
def update(frame):
    ax.clear()

    # 1. MOVE NODES
    for node in nodes:
        node.move(AREA_SIZE)

    # 2. BUILD GRAPH
    G = nx.Graph()
    G.add_nodes_from([node.id for node in nodes])
    for i in range(NUM_NODES):
        for j in range(i+1, NUM_NODES):
            if np.linalg.norm(nodes[i].pos - nodes[j].pos) <= BLUETOOTH_RANGE:
                G.add_edge(nodes[i].id, nodes[j].id)

    # 2b. DETECT ARTICULATION POINTS
    critical_nodes = list(nx.articulation_points(G))
    for node in nodes:
        node.is_critical = node.id in critical_nodes

    # 3. ROUTING
    all_path_edges = []
    all_path_nodes = set()
    current_busy_nodes = set()
    sources = set()
    targets = set()
    status_lines = []

    # Reset relay counts and roles
    for node in nodes:
        node.relay_count = 0
        node.is_source = False
        node.is_target = False

    for src_id, dst_id in active_connections:
        src_node = nodes[src_id]
        dst_node = nodes[dst_id]
        src_node.is_source = True
        dst_node.is_target = True
        sources.add(src_id)
        targets.add(dst_id)

        # Attempt routing avoiding busy, critical, and depleted nodes
        allowed_nodes = [
            n.id for n in nodes
            if (n.state=="available" or n.id in (src_id,dst_id))
            and n.id not in critical_nodes
            and n.state != "depleted"
        ]
        if src_id not in allowed_nodes:
            allowed_nodes.append(src_id)
        if dst_id not in allowed_nodes:
            allowed_nodes.append(dst_id)
        G2 = G.subgraph(allowed_nodes).copy()

        try:
            path = nx.shortest_path(G2, src_id, dst_id)
            edges = list(zip(path, path[1:]))
            all_path_edges.extend(edges)
            all_path_nodes.update(path)
            for nid in path[1:-1]:
                current_busy_nodes.add(nid)
            status_lines.append(f"{src_id} → {dst_id}: CONNECTED ({len(path)-1} hops)")
        except nx.NetworkXNoPath:
            status_lines.append(f"{src_id} → {dst_id}: BLOCKED")

    # 4. UPDATE NODE STATES & BATTERY
    for node in nodes:
        # Drain battery
        node.drain_battery(relay_drain=0.5, idle_drain=0.01)
        node.relay_count = 1 if node.id in current_busy_nodes else 0
        node.update_state()

    # 5. RECORD BATTERY FOR MONITORING
    monitor.record(frame)

    # 6. VISUALIZATION
    nx.draw_networkx_edges(G, {n.id:n.pos for n in nodes}, ax=ax, edge_color="#ccffcc", width=1)
    if all_path_edges:
        nx.draw_networkx_edges(G, {n.id:n.pos for n in nodes}, ax=ax, edgelist=all_path_edges, edge_color="red", width=3)
    nx.draw_networkx_nodes(G, {n.id:n.pos for n in nodes}, ax=ax,
                           node_color=[node_color(n) for n in nodes],
                           node_size=60)

    # STATUS TEXT
    status_msg = "\n".join(status_lines) if status_lines else "No active connections (click two nodes to create one)"
    ax.set_title(f"GhostMesh Routing (Battery + Resilience)\n{status_msg}", fontsize=10)
    ax.set_xlim(0, AREA_SIZE)
    ax.set_ylim(0, AREA_SIZE)
    ax.axis("off")

# --- RUN SIMULATION ---
ani = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=100, repeat=False)
plt.show()

# --- AFTER SIMULATION: PLOT BATTERY HISTORY ---
monitor.plot()
