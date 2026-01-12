import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection
from node import Node
from battery_monitor import BatteryMonitor
# from utility import check_line_of_sight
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

# --- OBSTACLE CONFIGURATION ---
# A vertical wall in the center (x, y, width, height)
WALL = {'x': 40, 'y': 20, 'w': 20, 'h': 60} 

def draw_wall(ax):
    """Visualizes the obstacle"""
    rect = plt.Rectangle((WALL['x'], WALL['y']), WALL['w'], WALL['h'], 
                         color='black', alpha=0.7)
    ax.add_patch(rect)

# Move these Wall Corners OUTSIDE the function so they are calculated once
wx, wy, ww, wh = WALL['x'], WALL['y'], WALL['w'], WALL['h']
WALL_CORNERS = [
    (wx, wy), (wx + ww, wy),          # Bottom edge
    (wx + ww, wy), (wx + ww, wy + wh),# Right edge
    (wx + ww, wy + wh), (wx, wy + wh),# Top edge
    (wx, wy + wh), (wx, wy)           # Left edge
]

def ccw(A, B, C):
    # Pure float math is faster than numpy for simple checks
    return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

def intersect(p1, p2, p3, p4):
    return ccw(p1,p3,p4) != ccw(p2,p3,p4) and ccw(p1,p2,p3) != ccw(p1,p2,p4)

def check_line_of_sight(pos1, pos2):
    """Optimized LOS check"""
    # Check intersection with the 4 pre-calculated wall sides
    # We iterate through the corners 2 at a time
    for i in range(0, 8, 2):
        p3 = WALL_CORNERS[i]
        p4 = WALL_CORNERS[i+1]
        if intersect(pos1, pos2, p3, p4):
            return False
    return True

# --- CONNECTIONS ---
active_connections = []  # list of (src_id, dst_id)
click_buffer = []

# --- INITIALIZE NODES ---
# --- NEW CODE (Rejection Sampling) ---
def get_valid_start_pos(wall):
    """Finds a random position that is NOT inside the wall."""
    wx, wy, ww, wh = wall['x'], wall['y'], wall['w'], wall['h']
    
    while True:
        # 1. Pick a random spot
        pos = np.random.rand(2) * AREA_SIZE
        
        # 2. Check if inside wall
        if (wx < pos[0] < wx + ww) and (wy < pos[1] < wy + wh):
            continue # Bad spot, try again
            
        # 3. If we get here, it's safe
        return pos

# Initialize Nodes with valid positions
nodes = []
for i in range(NUM_NODES):
    start_pos = get_valid_start_pos(WALL)
    # Random velocity
    start_vel = (np.random.rand(2) - 0.5) * SPEED
    
    new_node = Node(id=i, pos=start_pos, velocity=start_vel, battery=100.0)
    nodes.append(new_node)
monitor = BatteryMonitor(nodes)

# --- PLOT SETUP ---
fig, ax = plt.subplots(figsize=(10, 8))
ax.set_xlim(0, AREA_SIZE)
ax.set_ylim(0, AREA_SIZE)
ax.axis("off")

draw_wall(ax)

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
# --- ADAPTIVE ROUTING (The "Smart" Node) ---
# --- ADAPTIVE ROUTING V2 (With Backtracking) ---
# --- ADAPTIVE ROUTING V2 (With Backtracking) ---
def ghost_adaptive_walk(G, src_id, dst_id, max_hops=MAX_HOPS):
    path = [src_id]
    current = src_id
    visited = set([src_id])
    target_pos = nodes[dst_id].pos
    
    for _ in range(max_hops):
        neighbors = [n for n in G.neighbors(current) if nodes[n].state != "failed"]
        
        # 1. Standard Check: Don't visit the same guy twice...
        valid_neighbors = [n for n in neighbors if n not in visited]
        
        # 2. INSTANT WIN CHECK
        if dst_id in neighbors: # Check ALL neighbors, even visited ones, for the target
            path.append(dst_id)
            return path

        # 3. PANIC CHECK (Are we stuck?)
        current_dist = np.linalg.norm(nodes[current].pos - target_pos)
        
        # If we have valid forward neighbors, check if they improve position
        if valid_neighbors:
            best_neighbor_dist = min([np.linalg.norm(nodes[n].pos - target_pos) for n in valid_neighbors])
            is_stuck = best_neighbor_dist >= current_dist
        else:
            is_stuck = True # No forward options implies we are stuck!

        # 4. MODE SELECTION
        if not is_stuck:
            # PRECISION MODE (Greedy)
            alpha, beta = 1.0, 4.0
            candidates = valid_neighbors # Only move forward
        else:
            # PANIC MODE (Slosh / Backtrack)
            alpha, beta = 0.5, 0.0
            
            # CRITICAL FIX: If we are stuck, we ALLOW revisiting old nodes 
            # (except the one we literally just came from, to prevent instant ping-pong)
            if len(path) > 1:
                previous_node = path[-2]
                candidates = [n for n in neighbors if n != previous_node]
            else:
                candidates = neighbors
                
            # If still no candidates (completely isolated), die.
            if not candidates:
                return None

        # 5. SCORING (Same as before)
        scores = []
        for n in candidates:
            dist_to_target = np.linalg.norm(nodes[n].pos - target_pos)
            batt_score = nodes[n].battery / 100.0
            
            if beta > 0:
                dist_score = 1.0 / (dist_to_target + 0.1)
                dist_term = dist_score ** beta
            else:
                dist_term = 1.0 
            
            score = (batt_score ** alpha) * dist_term
            scores.append(score)
        
        scores = np.array(scores)
        if scores.sum() == 0:
            probs = np.ones(len(candidates)) / len(candidates)
        else:
            probs = scores / scores.sum()
            
        next_node = np.random.choice(candidates, p=probs)
        
        # If we are backtracking, we don't add to visited (or we remove from visited)
        # to ensure we don't block future paths.
        if next_node in visited:
            # We are retracing steps. Ideally, we shouldn't punish this in panic mode.
            pass
        else:
            visited.add(next_node)

        path.append(next_node)
        current = next_node
        
    return None
# --- UPDATE FUNCTION ---
message_energy_log = []

def update(frame):
    # MOVE NODES
    for node in nodes:
        node.move(AREA_SIZE, wall=WALL)

    # BUILD GRAPH
    # OPTIMIZED GRAPH BUILDING
    G = nx.Graph()
    G.add_nodes_from([n.id for n in nodes if n.state!="failed"])
    
    # Extract positions once
    positions = np.array([n.pos for n in nodes])
    
    for i in range(NUM_NODES):
        # Only check nodes with index > i (upper triangle)
        # Pre-filter candidates based on simple x/y difference (Manhattan Distance) 
        # to avoid square root math for far-away nodes.
        for j in range(i + 1, NUM_NODES):
            p1 = positions[i]
            p2 = positions[j]
            
            # 1. Fast Box Check (Avoid Square Root if obviously too far)
            if abs(p1[0] - p2[0]) > BLUETOOTH_RANGE or abs(p1[1] - p2[1]) > BLUETOOTH_RANGE:
                continue
                
            # 2. Euclidean Check (Math without function call overhead)
            dist_sq = (p1[0]-p2[0])**2 + (p1[1]-p2[1])**2
            range_sq = BLUETOOTH_RANGE**2
            
            if dist_sq <= range_sq:
                # 3. Wall Check (The expensive part)
                # Only runs if they are actually close enough
                if check_line_of_sight(p1, p2): 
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

        path = ghost_adaptive_walk(G, src_id, dst_id)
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

    return node_scatter, edge_collection, path_collection

# --- RUN SIMULATION ---
ani = FuncAnimation(fig, update, frames=MAX_FRAMES, interval=50, blit=True, repeat=False)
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
