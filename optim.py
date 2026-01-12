import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns  # Install with: pip install seaborn
from node import Node
import networkx as nx

# --- CONFIGURATION ---
NUM_NODES = 50
AREA_SIZE = 100
BLUETOOTH_RANGE = 20
NUM_SIMS_PER_CELL = 20  # How many times to repeat each alpha/beta combo
MAX_HOPS = 30

# --- THE MATRIX RANGES ---
# We will test Alpha from 0.0 to 4.0
# We will test Beta from 0.0 to 5.0
alpha_values = [0.0, 1.0, 2.0, 4.0]
beta_values = [0.0, 1.0, 2.0, 4.0, 6.0]

# Storage for results
pdr_matrix = np.zeros((len(alpha_values), len(beta_values)))
hops_matrix = np.zeros((len(alpha_values), len(beta_values)))

# --- REUSABLE SIMULATION FUNCTION ---
def run_single_experiment(alpha, beta):
    # 1. Setup Nodes (Fast Setup)
    nodes = [Node(i, np.random.rand(2)*AREA_SIZE, np.random.rand(2)-0.5) for i in range(NUM_NODES)]
    
    # 2. Build Graph (Simple Euclidean for speed)
    G = nx.Graph()
    positions = np.array([n.pos for n in nodes])
    for i in range(NUM_NODES):
        for j in range(i+1, NUM_NODES):
            dist = np.linalg.norm(positions[i] - positions[j])
            if dist <= BLUETOOTH_RANGE:
                G.add_edge(i, j)
    
    # 3. Send Message
    src, dst = np.random.choice(range(NUM_NODES), 2, replace=False)
    
    # --- ROUTING LOGIC (Simplified for Sweep) ---
    path = [src]
    current = src
    visited = set([src])
    target_pos = nodes[dst].pos
    
    for _ in range(MAX_HOPS):
        neighbors = list(G.neighbors(current))
        valid = [n for n in neighbors if n not in visited]
        
        if dst in neighbors: return len(path) # Success! Return hops
        if not valid: return None # Failure (Dead end)
        
        # UTILITY FUNCTION (The Core Experiment)
        scores = []
        for n in valid:
            dist = np.linalg.norm(nodes[n].pos - target_pos)
            batt = nodes[n].battery / 100.0
            
            # Prevent divide by zero in distance
            if beta > 0:
                dist_term = (1.0 / (dist + 0.1)) ** beta
            else:
                dist_term = 1.0 # Pure Random Walk if Beta=0
            
            score = (batt ** alpha) * dist_term
            scores.append(score)
            
        scores = np.array(scores)
        if scores.sum() == 0: probs = np.ones(len(valid))/len(valid)
        else: probs = scores / scores.sum()
        
        next_node = np.random.choice(valid, p=probs)
        visited.add(next_node)
        path.append(next_node)
        current = next_node
        
    return None # Max hops exceeded

# --- THE SWEEP LOOP ---
print(f"Starting Parameter Sweep ({len(alpha_values)}x{len(beta_values)})...")

for i, alpha in enumerate(alpha_values):
    for j, beta in enumerate(beta_values):
        success_count = 0
        total_hops = 0
        
        for _ in range(NUM_SIMS_PER_CELL):
            hops = run_single_experiment(alpha, beta)
            if hops is not None:
                success_count += 1
                total_hops += hops
        
        # Calculate Metrics
        pdr = (success_count / NUM_SIMS_PER_CELL) * 100
        avg_hops = (total_hops / success_count) if success_count > 0 else MAX_HOPS
        
        pdr_matrix[i, j] = pdr
        hops_matrix[i, j] = avg_hops
        print(f"  Alpha={alpha}, Beta={beta} -> PDR: {pdr}%")

# --- VISUALIZATION (HEATMAPS) ---
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Plot 1: Resilience (PDR)
sns.heatmap(pdr_matrix, annot=True, fmt=".1f", ax=axes[0], cmap="RdYlGn",
            xticklabels=beta_values, yticklabels=alpha_values)
axes[0].set_title("Metric 1: Delivery Ratio (%) - Higher is Better")
axes[0].set_xlabel("Beta (Distance Weight)")
axes[0].set_ylabel("Alpha (Battery Weight)")

# Plot 2: Efficiency (Hops)
sns.heatmap(hops_matrix, annot=True, fmt=".1f", ax=axes[1], cmap="YlGnBu",
            xticklabels=beta_values, yticklabels=alpha_values)
axes[1].set_title("Metric 2: Avg Hop Count - Lower is Better")
axes[1].set_xlabel("Beta (Distance Weight)")
axes[1].set_ylabel("Alpha (Battery Weight)")

plt.tight_layout()
plt.show()