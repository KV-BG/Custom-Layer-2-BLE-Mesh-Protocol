import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation

# --- CONFIGURATION ---
NUM_NODES = 50
AREA_SIZE = 100
BLUETOOTH_RANGE = 20
SPEED = 1.0

# --- STATE ---
pos = {i: np.random.rand(2) * AREA_SIZE for i in range(NUM_NODES)}
velocities = {i: (np.random.rand(2) - 0.5) * SPEED for i in range(NUM_NODES)}

active_connections = []   # list of (src, dst)
click_buffer = []         # to hold two clicks

# NEW: node availability state
node_state = {i: "available" for i in range(NUM_NODES)}

# Setup plot
fig, ax = plt.subplots(figsize=(10, 8))


def get_closest_node(x, y):
    min_dist = float('inf')
    closest = None
    for i in range(NUM_NODES):
        dist = np.linalg.norm(pos[i] - np.array([x, y]))
        if dist < min_dist:
            min_dist = dist
            closest = i
    return closest


def on_click(event):
    global click_buffer, active_connections

    if event.xdata is None or event.ydata is None:
        return

    clicked_node = get_closest_node(event.xdata, event.ydata)
    click_buffer.append(clicked_node)

    # Form a connection when we have 2 nodes
    if len(click_buffer) == 2:
        src, dst = click_buffer
        if src != dst:
            active_connections.append((src, dst))
        click_buffer = []


fig.canvas.mpl_connect('button_press_event', on_click)


def update(frame):
    global pos, node_state

    ax.clear()

    # --- 1. Move nodes ---
    for i in range(NUM_NODES):
        pos[i] += velocities[i]
        for dim in [0, 1]:
            if pos[i][dim] < 0 or pos[i][dim] > AREA_SIZE:
                velocities[i][dim] *= -1

    # --- 2. Build the base graph ---
    G = nx.Graph()
    G.add_nodes_from(range(NUM_NODES))

    for i in range(NUM_NODES):
        for j in range(i + 1, NUM_NODES):
            if np.linalg.norm(pos[i] - pos[j]) <= BLUETOOTH_RANGE:
                G.add_edge(i, j)

    # --- 3. Routing ---
    all_path_edges = []
    all_path_nodes = set()
    current_busy_nodes = set()  # relay nodes for THIS FRAME
    sources = set()
    targets = set()

    status_lines = []

    # Process each user-defined connection
    for (src, dst) in active_connections:

        sources.add(src)
        targets.add(dst)

        try:
            # Only available nodes (plus src, dst) are allowed
            allowed_nodes = [
                n for n in G.nodes
                if node_state[n] == "available" or n in (src, dst)
            ]

            G2 = G.subgraph(allowed_nodes).copy()

            # BFS / shortest path
            path = nx.shortest_path(G2, source=src, target=dst)

            # Store edges/nodes for visualization
            edges = list(zip(path, path[1:]))
            all_path_edges.extend(edges)
            all_path_nodes.update(path)

            # Mark relay nodes (this path only)
            for n in path[1:-1]:
                current_busy_nodes.add(n)

            status_lines.append(f"{src} → {dst}: CONNECTED ({len(path)-1} hops)")

        except nx.NetworkXNoPath:
            status_lines.append(f"{src} → {dst}: BLOCKED")

    # --- 4. Update node states for next frame ---
    # Everything resets to available
    for n in node_state:
        node_state[n] = "available"

    # Mark only the currently-used relay nodes as busy
    for n in current_busy_nodes:
        node_state[n] = "busy"

    # --- 5. Visualization ---

    # Potential edges (green)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#ccffcc', width=1)

    # Active routes (red)
    if all_path_edges:
        nx.draw_networkx_edges(G, pos, ax=ax, edgelist=all_path_edges,
                               edge_color='red', width=3)

    # Node colors
    node_colors = []
    for i in range(NUM_NODES):
        if i in sources:
            node_colors.append('yellow')
        elif i in targets:
            node_colors.append('cyan')
        elif node_state[i] == "busy":
            node_colors.append('gray')
        elif i in all_path_nodes:
            node_colors.append('red')
        else:
            node_colors.append('black')

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=60, node_color=node_colors)

    # Status info
    if not status_lines:
        status_msg = "No active connections (click two nodes to create one)"
    else:
        status_msg = "\n".join(status_lines)

    ax.set_title(f"GhostMesh Routing (State-Aware Mesh)\n{status_msg}", fontsize=10)
    ax.set_xlim(0, AREA_SIZE)
    ax.set_ylim(0, AREA_SIZE)
    ax.axis('off')


ani = FuncAnimation(fig, update, frames=200, interval=50, repeat=True)
plt.show()
