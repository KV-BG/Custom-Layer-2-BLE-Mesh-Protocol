import networkx as nx
import random
import matplotlib.pyplot as plt
import numpy as np

# --- STEP 1: CREATE THE ENVIRONMENT ---
# We use a Random Geometric Graph to simulate your campus mesh.
# 100 nodes, connected if they are within distance 0.15
N = 100
G = nx.random_geometric_graph(N, 0.15)

# Safety check: Ensure the graph is connected (no isolated islands)
while not nx.is_connected(G):
    G = nx.random_geometric_graph(N, 0.15)

# --- STEP 2: THE RANDOM WALK FUNCTION ---
def simulate_random_walk(graph, start_node, max_steps):
    current_node = start_node
    visited_nodes = set([current_node]) # Track unique nodes visited
    coverage_history = [1] # Stats for plotting (Start with 1 node visited)
    
    path = [current_node] # To visualize the route later

    for _ in range(max_steps):
        # A. Get valid neighbors (The Transition Options)
        neighbors = list(graph.neighbors(current_node))
        
        # B. The Markov Step (Memoryless Choice)
        if neighbors:
            next_node = random.choice(neighbors) # Pick one uniformly at random
            current_node = next_node
        
        # C. Update Stats
        visited_nodes.add(current_node)
        coverage_history.append(len(visited_nodes))
        path.append(current_node)
        
        # Optimization: Stop if we have covered 100% of the network
        if len(visited_nodes) == len(graph.nodes):
            break
            
    return coverage_history, path

# --- STEP 3: RUN SIMULATION ---
start_node = list(G.nodes)[0]
steps = 2000 # Give it enough time
history, path = simulate_random_walk(G, start_node, steps)

# --- STEP 4: VISUALIZE THE PROOF ---
plt.figure(figsize=(10, 6))

# Plot the "Convergence Curve"
plt.plot(history, color='blue', linewidth=2, label='Unique Nodes Visited')
plt.axhline(y=N, color='red', linestyle='--', label=f'Total Network Size ({N})')

plt.title('Convergence Proof: Random Walk on GhostMesh', fontsize=14)
plt.xlabel('Time (Hops)', fontsize=12)
plt.ylabel('Network Coverage (Count)', fontsize=12)
plt.legend()
plt.grid(True, alpha=0.3)

# Show the mixing time (when did we hit 100%?)
if len(history) < steps:
    print(f"Convergence achieved in {len(history)} hops!")
else:
    print(f"Coverage after {steps} hops: {history[-1]}/{N}")

plt.show()