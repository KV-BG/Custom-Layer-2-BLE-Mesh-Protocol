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
MAX_FRAMES = 2000

# --- CONNECTIONS ---
active_connections = []
click_buffer = []

# --- INITIALIZE NODES ---
nodes = [Node(i, np.random.rand(2) * AREA_SIZE,
              (np.random.rand(2) - 0.5) * SPEED,
              battery=100.0) for i in range(NUM_NODES)]

monitor = BatteryMonitor(nodes)

# --- PLOT SETUP ---
fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(0, AREA_SIZE)
ax.set_ylim(0, AREA_SIZE)
ax.axis("off")

# Pre-create node scatter
node_positions = np.array([node.pos for node in nodes])
node_colors = ['green'] * NUM_NODES
node_sizes = [50] * NUM_NODES
node_scatter = ax.scatter(node_positions[:,0], node_positions[:,1],
                          s=node_sizes, c=node_colors, edgecolors='k', alpha=1.0)

# Pre-create edges
edge_collection = LineCollection([], colors='#ccffcc', linewidths=1)
ax.add_collection(edge_collection)
path_collection = LineCollection([], colors='red', linewidths=3)
ax.add_collection(path_collection)

# --- CLICK HANDLER ---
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

# --- NODE COLOR / SIZE HELPER ---
def node_color_and_size(node):
    if node.is_source:
        color = "yellow"
    elif node.is_target:
        color = "cyan"
    elif node.is_critical:
        color = "orange"
    elif node.relay_count > 0:
        color = "gray"
    elif node.state == "depleted":
        color = "black"
    else:
        color = "green"
    size = 30 + node.battery*0.7
    alpha = max(node.battery/100, 0.2)
    return color, size, alpha

# --- UPDATE FUNCTION ---
def update(frame):
    # MOVE NODES
    for node in nodes:
        node.move(AREA_SIZE)

    # BUILD GRAPH
    G = nx.Graph()
    G.add_nodes_from([node.id for node in nodes])
    for i in range(NUM_NODES):
        for j in range(i+1, NUM_NODES):
            if np.linalg.norm(nodes[i].pos - nodes[j].pos) <= BLUETOOTH_RANGE:
                G.add_edge(nodes[i].id, nodes[j].id)

    # COMPUTE CRITICAL NODES LESS FREQUENTLY
    if frame % 5 == 0:
        critical_nodes = list(nx.articulation_points(G))
    else:
        critical_nodes = [n.id for n in nodes if n.is_critical]

    # RESET RELAYS
    for node in nodes:
        node.relay_count = 0
        node.is_source = False
        node.is_target = False

    # ROUTING
    all_path_edges = []
    current_busy_nodes = set()
    status_lines = []

    for src_id, dst_id in active_connections:
        src_node = nodes[src_id]
        dst_node = nodes[dst_id]
        src_node.is_source = True
        dst_node.is_target = True

        allowed_nodes = [n.id for n in nodes
                         if (n.state=='available' or n.id in (src_id,dst_id))
                         and n.id not in critical_nodes
                         and n.state != 'depleted']
        for special_id in [src_id, dst_id]:
            if special_id not in allowed_nodes:
                allowed_nodes.append(special_id)
        G2 = G.subgraph(allowed_nodes).copy()

        try:
            path = nx.shortest_path(G2, src_id, dst_id)
            edges = list(zip(path, path[1:]))
            all_path_edges.extend(edges)
            for nid in path[1:-1]:
                current_busy_nodes.add(nid)
            status_lines.append(f"{src_id} → {dst_id}: CONNECTED ({len(path)-1} hops)")
        except nx.NetworkXNoPath:
            status_lines.append(f"{src_id} → {dst_id}: BLOCKED")

    # UPDATE BATTERY & STATE CORRECTLY
    for node in nodes:
        if node.relay_count > 0:
            node.drain_battery(relay_drain=0.5, idle_drain=0.0)
        elif node.state == "available":
            node.drain_battery(relay_drain=0.0, idle_drain=0.01)
        node.update_state()

    # RECORD BATTERY
    monitor.record(frame)

    # UPDATE NODE SCATTER
    node_positions = np.array([node.pos for node in nodes])
    node_scatter.set_offsets(node_positions)
    colors, sizes, alphas = zip(*[node_color_and_size(n) for n in nodes])
    node_scatter.set_color(colors)
    node_scatter.set_sizes(sizes)
    node_scatter.set_alpha(alphas)

    # UPDATE EDGES
    edges = [(nodes[u].pos, nodes[v].pos) for u,v in G.edges()]
    edge_collection.set_segments(edges)
    if all_path_edges:
        path_edges = [(nodes[u].pos, nodes[v].pos) for u,v in all_path_edges]
        path_collection.set_segments(path_edges)
        path_widths = [2 + 2 * min(nodes[u].battery, nodes[v].battery)/100 for u,v in all_path_edges]
        path_collection.set_linewidths(path_widths)
    else:
        path_collection.set_segments([])

    # TITLE
    status_msg = "\n".join(status_lines) if status_lines else "No active connections (click two nodes)"
    ax.set_title(f"GhostMesh Routing (Battery + Resilience)\n{status_msg}", fontsize=10)

# --- RUN SIMULATION ---
ani = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=50, blit=False, repeat=False)
plt.show()

# --- PLOT BATTERY HISTORY AFTER SIMULATION ---
monitor.plot()
