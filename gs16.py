import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from node import Node
from battery_monitor import BatteryMonitor
import random

# --- CONFIGURATION ---
NUM_NODES = 50
AREA_SIZE = 100
BLUETOOTH_RANGE = 20
SPEED = 1.0
MAX_FRAMES = 2000
ALPHA = 0.05
MAX_HOPS = 20  # max hops for random walk
G_ALPHA = 1.0
G_BETA = 3.0

# --- CONNECTIONS ---
active_connections = []  # list of (src_id, dst_id)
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

node_positions = np.array([node.pos for node in nodes])
node_scatter = ax.scatter(node_positions[:,0], node_positions[:,1],
                          s=50, c='green', edgecolors='k', alpha=1.0)

edge_collection = LineCollection([], colors='#ccffcc', linewidths=1)
ax.add_collection(edge_collection)
path_collection = LineCollection([], colors='magenta', linewidths=3)
ax.add_collection(path_collection)

# --- CLICK HANDLER (only left click for connection) ---
def get_closest_node(x, y):
    return min(nodes, key=lambda n: np.linalg.norm(n.pos - np.array([x, y])))

def on_click(event):
    if event.xdata is None or event.ydata is None:
        return
    clicked_node = get_closest_node(event.xdata, event.ydata)
    if event.button == 1:  # left click = select connection
        click_buffer.append(clicked_node)
        if len(click_buffer) == 2:
            src_node, dst_node = click_buffer
            if src_node.id != dst_node.id:
                active_connections.append((src_node.id, dst_node.id))
                print(f"Connection requested: {src_node.id} → {dst_node.id}")
            click_buffer.clear()

fig.canvas.mpl_connect('button_press_event', on_click)

# --- NODE COLOR / SIZE HELPER ---
def node_color_and_size(node):
    if node.state == "failed":
        color = "black"
    elif node.is_source:
        color = "yellow"
    elif node.is_target:
        color = "cyan"
    elif node.relay_count > 0:
        color = "gray"
    elif node.state == "depleted":
        color = "red"
    else:
        color = "green"
    size = 30 + node.battery*0.7
    alpha = max(node.battery/100, 0.2)
    return color, size, alpha

# --- GHOST RANDOM-WALK ROUTING ---
# def ghost_random_walk(G, src_id, dst_id, max_hops=MAX_HOPS):
#     path = [src_id]
#     current = src_id
#     for _ in range(max_hops):
#         neighbors = [n for n in G.neighbors(current)
#                      if nodes[n].state=="available" and n not in path]
#         if not neighbors:
#             return None  # blocked
#         # choose neighbor weighted by battery
#         batteries = np.array([nodes[n].battery for n in neighbors])
#         if batteries.sum() == 0:
#             probabilities = np.ones(len(neighbors))/len(neighbors)
#         else:
#             probabilities = batteries / batteries.sum()
#         next_node = np.random.choice(neighbors, p=probabilities)
#         path.append(next_node)
#         current = next_node
#         if current == dst_id:
#             return path
#     return None  # max hops exceeded

# --- REPLACEMENT FUNCTION: The "Compass" Walk ---
def ghost_gradient_walk(G, src_id, dst_id, max_hops=MAX_HOPS, alpha=1.0, beta=3.0):
    """
    Routes a packet using a probabilistic gradient descent.
    alpha: Weight for Battery (Higher = prioritize health)
    beta: Weight for Distance (Higher = prioritize direction/speed)
    """
    path = [src_id]
    current = src_id
    target_pos = nodes[dst_id].pos
    
    for _ in range(max_hops):
        # 1. Get valid neighbors
        neighbors = [n for n in G.neighbors(current) 
                     if nodes[n].state != "failed" and n not in path]
        
        if not neighbors:
            return None  # Dead end (Blocked)

        # 2. Check if we can just jump to target directly
        if dst_id in neighbors:
            path.append(dst_id)
            return path

        # 3. Calculate Scores (The "Compass" Logic)
        scores = []
        for n in neighbors:
            # Distance Factor: Inverse distance to target
            dist_to_target = np.linalg.norm(nodes[n].pos - target_pos)
            # Avoid division by zero with small epsilon
            dist_score = 1.0 / (dist_to_target + 0.1) 
            
            # Battery Factor: Normalize 0-100 to 0.0-1.0
            batt_score = nodes[n].battery / 100.0
            
            # Combined Score
            # We raise distance to power of 'beta' to make the "magnet" stronger
            score = (batt_score ** alpha) * (dist_score ** beta)
            scores.append(score)
        
        scores = np.array(scores)
        
        # 4. Handle edge case: All neighbors have 0 score (dead batteries)
        if scores.sum() == 0:
            probabilities = np.ones(len(neighbors)) / len(neighbors)
        else:
            probabilities = scores / scores.sum()
            
        # 5. Roll the Dice
        next_node = np.random.choice(neighbors, p=probabilities)
        
        path.append(next_node)
        current = next_node
        
    return None  # Max hops exceeded

# --- UPDATE FUNCTION ---
message_energy_log = []

def update(frame):
    # MOVE NODES
    for node in nodes:
        node.move(AREA_SIZE)

    # BUILD GRAPH
    G = nx.Graph()
    G.add_nodes_from([n.id for n in nodes if n.state!="failed"])
    for i in range(NUM_NODES):
        for j in range(i+1, NUM_NODES):
            if nodes[i].state!="failed" and nodes[j].state!="failed":
                if np.linalg.norm(nodes[i].pos - nodes[j].pos) <= BLUETOOTH_RANGE:
                    G.add_edge(nodes[i].id, nodes[j].id)

    # RESET NODE STATES
    for node in nodes:
        node.relay_count = 0
        node.is_source = False
        node.is_target = False

    all_path_edges = []
    status_lines = []

    # --- MULTI-CONNECTION GHOST ROUTING ---
    for src_id, dst_id in active_connections:
        src_node = nodes[src_id]
        dst_node = nodes[dst_id]
        if src_node.state=="failed" or dst_node.state=="failed":
            status_lines.append(f"{src_id} → {dst_id}: BLOCKED (source/target failed)")
            continue

        src_node.is_source = True
        dst_node.is_target = True

        path = ghost_gradient_walk(G, src_id, dst_id, alpha=G_ALPHA, beta=G_BETA)
        if not path:
            status_lines.append(f"{src_id} → {dst_id}: BLOCKED")
            continue

        edges = list(zip(path, path[1:]))
        all_path_edges.extend(edges)

        # Relay battery drain
        for nid in path[1:-1]:
            nodes[nid].relay_count += 1

        energy_used = sum([0.5 for nid in path[1:-1]])
        message_energy_log.append((src_id, dst_id, len(path)-1, energy_used))
        status_lines.append(f"{src_id} → {dst_id}: DELIVERED ({len(path)-1} hops)")

    # --- UPDATE BATTERY ---
    for node in nodes:
        if node.relay_count > 0:
            node.drain_battery(relay_drain=0.5, idle_drain=0.0)
        else:
            node.drain_battery(relay_drain=0.0, idle_drain=0.01)
        node.update_state()

    monitor.record(frame)

    # --- VISUALIZATION ---
    node_positions = np.array([node.pos for node in nodes])
    node_scatter.set_offsets(node_positions)
    colors, sizes, alphas = zip(*[node_color_and_size(n) for n in nodes])
    node_scatter.set_color(colors)
    node_scatter.set_sizes(sizes)
    node_scatter.set_alpha(alphas)

    edges = [(nodes[u].pos, nodes[v].pos) for u,v in G.edges()]
    edge_collection.set_segments(edges)
    if all_path_edges:
        path_edges = [(nodes[u].pos, nodes[v].pos) for u,v in all_path_edges]
        path_collection.set_segments(path_edges)
    else:
        path_collection.set_segments([])

    status_msg = "\n".join(status_lines)
    ax.set_title(f"Week 4: GhostMesh Random Walk Routing\n{status_msg}", fontsize=10)

# --- RUN SIMULATION ---
ani = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=50, blit=False, repeat=False)
plt.show(block=True)

monitor.plot()

# --- PLOT MESSAGE HOP STATISTICS AFTER SIMULATION ---
if message_energy_log:
    hops = [entry[2] for entry in message_energy_log]
    plt.figure(figsize=(8,5))
    plt.hist(hops, bins=range(1,max(hops)+2), color='magenta', edgecolor='k')
    plt.xlabel("Hops per message")
    plt.ylabel("Number of messages")
    plt.title("GhostMesh: Message Hop Count Distribution")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()
