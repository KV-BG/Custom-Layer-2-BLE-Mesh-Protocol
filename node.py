import numpy as np

class Node:
    def __init__(self, id, pos, velocity, battery=100.0):
        self.id = id
        self.pos = np.array(pos)
        self.velocity = np.array(velocity)
        self.state = "available"    # "available" or "busy"
        self.relay_count = 0
        self.is_source = False
        self.is_target = False
        self.is_critical = False
        self.battery = battery      # NEW: battery level (0-100%)

    def move(self, area_size, wall=None):
        # 1. Calculate the 'Proposed' new position
        potential_pos = self.pos + self.velocity
        
        collision = False
        
        # 2. Check Obstacle Collision (The Wall)
        if wall:
            wx, wy, ww, wh = wall['x'], wall['y'], wall['w'], wall['h']
            
            # Is the potential position INSIDE the rectangle?
            # We use a small buffer (+/- 1) to prevent them getting stuck exactly on the line
            if (wx < potential_pos[0] < wx + ww) and \
               (wy < potential_pos[1] < wy + wh):
                collision = True
        
        # 3. React to Collision
        if collision:
            # Simple Physics: Bounce back
            self.velocity *= -1 
            # We do NOT update self.pos this frame (we freeze for 1 tick)
            # This prevents them from teleporting inside the wall
        else:
            # No collision, proceed with movement
            self.pos = potential_pos

        # 4. Canvas Boundary Checks (Keep them in the park)
        for dim in (0, 1):
            if self.pos[dim] < 0 or self.pos[dim] > area_size:
                self.velocity[dim] *= -1
                # Clamp position to be safe
                self.pos[dim] = np.max([0, np.min([self.pos[dim], area_size])])

    def update_state(self):
        # if battery depleted, node becomes unavailable automatically
        if self.battery <= 0:
            self.state = "depleted"
        else:
            self.state = "busy" if self.relay_count > 0 else "available"

    def drain_battery(self, relay_drain=0.5, idle_drain=0.01):
        # drain battery per frame
        if self.relay_count > 0:
            self.battery -= relay_drain
        else:
            self.battery -= idle_drain
        if self.battery < 0:
            self.battery = 0