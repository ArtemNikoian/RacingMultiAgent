import numpy as np
import math
from scipy.spatial import KDTree

class DriftingEnv:
    def __init__(self, render_mode=None, track_data=None, num_agents=5, enable_collisions=False):
        self.render_mode = render_mode
        self.num_agents = num_agents
        self.enable_collisions = enable_collisions
        
        # Car properties - now arrays for multiple agents
        self.car_radius = 5  # For collision detection
        self.car_x = np.zeros(num_agents)
        self.car_y = np.zeros(num_agents)
        self.car_angle = np.zeros(num_agents)
        self.car_velocity = np.zeros(num_agents)
        self.car_angular_velocity = np.zeros(num_agents)
        self.car_crashed = np.zeros(num_agents, dtype=bool)
        self.max_velocity = 15
        self.max_angular_velocity = 5
        
        # Track properties
        self.track_width = 20
        self.track_segments = []
        self.centerline_points = []
        self.track_boundaries = []
        self.checkpoint_index = np.zeros(num_agents, dtype=int)
        self.laps_completed = np.zeros(num_agents, dtype=int)
        self.last_checkpoint_side = [None] * num_agents
        self.last_checkpoint_inside = [False] * num_agents
        self.prev_car_x = np.zeros(num_agents)
        self.prev_car_y = np.zeros(num_agents)
        self._visual_initialized = False
        self._visual_fig = None
        self._visual_ax = None
        
        # Track data
        self.track_data = track_data
        
        # Physics
        self.friction = 0.98
        self.acceleration = 0.3
        self.turn_speed = 0.08
        self.brake_power = 0.2
        
        # Episode
        self.steps = 0
        self.max_steps = 400
        
        # Observation configuration
        self.lookahead_distances = [20, 40, 60, 80]
        
        if self.track_data is not None:
            self._load_track_from_data(self.track_data)
        else:
            self.generate_track()
        self.reset()
    
    def _load_track_from_data(self, track_data):
        """Load track from pre-generated track data"""
        centerline = track_data['centerline']
        inner_boundary = track_data['inner_boundary']
        outer_boundary = track_data['outer_boundary']
        
        self.centerline_points = centerline
        self.centerline_kdtree = KDTree(centerline)
        
        # Calculate cumulative distance along centerline for progress tracking
        self.centerline_cumulative_dist = np.zeros(len(centerline))
        total_length = 0
        lengths = []
        for i in range(len(centerline)):
            next_idx = (i + 1) % len(centerline)
            length = np.linalg.norm(centerline[next_idx] - centerline[i])
            lengths.append(length)
            total_length += length
            self.centerline_cumulative_dist[i] = total_length
        
        self.track_total_length = total_length
        
        # Place 64 checkpoints evenly along track
        num_checkpoints = 64
        self.track_segments = []
        target_spacing = total_length / num_checkpoints
        
        current_length = 0
        centerline_idx = 0
        for checkpoint_idx in range(num_checkpoints):
            target_length = checkpoint_idx * target_spacing
            
            while centerline_idx < len(centerline) and current_length + lengths[centerline_idx] < target_length:
                current_length += lengths[centerline_idx]
                centerline_idx += 1
            
            if centerline_idx >= len(centerline):
                centerline_idx = centerline_idx % len(centerline)
                current_length = 0
            
            remaining = target_length - current_length
            segment_length = lengths[centerline_idx] if lengths[centerline_idx] > 0 else 1
            t = remaining / segment_length if segment_length > 0 else 0
            
            p1 = centerline[centerline_idx]
            next_idx = (centerline_idx + 1) % len(centerline)
            p2 = centerline[next_idx]
            
            x = p1[0] + t * (p2[0] - p1[0])
            y = p1[1] + t * (p2[1] - p1[1])
            
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            direction = np.arctan2(dy, dx)
            
            self.track_segments.append({
                'x': x,
                'y': y,
                'direction': direction,
                'checkpoint': checkpoint_idx,
                'perp': np.array([-np.sin(direction), np.cos(direction)])
            })
        
        self.track_boundaries = []
        for i in range(len(centerline)):
            p1 = centerline[i]
            next_idx = (i + 1) % len(centerline)
            p2 = centerline[next_idx]
            
            dx = p2[0] - p1[0]
            dy = p2[1] - p1[1]
            length = np.sqrt(dx*dx + dy*dy)
            
            if length > 0:
                perp_x = -dy / length
                perp_y = dx / length
            else:
                perp_x, perp_y = 0, 0
            
            inner_p1 = inner_boundary[i]
            outer_p1 = outer_boundary[i]
            width = np.linalg.norm(outer_p1 - inner_p1)
            
            self.track_boundaries.append({
                'p1': p1,
                'p2': p2,
                'perp': np.array([perp_x, perp_y])
            })
        
        if 'widths' in track_data:
            self.track_width = np.mean(track_data['widths'])
        else:
            widths = []
            for i in range(len(inner_boundary)):
                width = np.linalg.norm(outer_boundary[i] - inner_boundary[i])
                widths.append(width)
            self.track_width = np.mean(widths) if widths else 20
        
        self.inner_boundary = inner_boundary
        self.outer_boundary = outer_boundary
    
    def generate_track(self):
        """Generate a track from 8 random points (same as before, just storing cumulative distances)"""
        # [Previous generate_track code here - I'll skip for brevity, but you need to add cumulative distance tracking]
        # Similar to _load_track_from_data, calculate self.centerline_cumulative_dist and self.track_total_length
        pass
    
    def get_car_progress(self, agent_idx):
        """Get car's progress along track (distance from start following centerline)"""
        if self.car_crashed[agent_idx]:
            return -1  # Crashed cars have no progress
        
        # Find nearest point on centerline
        car_pos = np.array([self.car_x[agent_idx], self.car_y[agent_idx]])
        _, nearest_idx = self.centerline_kdtree.query(car_pos)
        
        # Get cumulative distance to this point plus checkpoint progress
        base_distance = self.centerline_cumulative_dist[nearest_idx]
        checkpoint_bonus = self.checkpoint_index[agent_idx] * (self.track_total_length / len(self.track_segments))
        
        return base_distance + checkpoint_bonus
    
    def find_nearest_opponents(self, agent_idx):
        """Find 3 nearest opponents based on track progress"""
        if self.car_crashed[agent_idx]:
            # If agent crashed, return dummy data
            return np.zeros(15)
        
        my_progress = self.get_car_progress(agent_idx)
        
        # Calculate progress for all other active agents
        opponent_data = []
        for i in range(self.num_agents):
            if i == agent_idx or self.car_crashed[i]:
                continue
            
            opponent_progress = self.get_car_progress(i)
            progress_diff = abs(opponent_progress - my_progress)
            
            # Handle wrap-around (someone ahead who lapped)
            if progress_diff > self.track_total_length / 2:
                progress_diff = self.track_total_length - progress_diff
            
            opponent_data.append((progress_diff, i))
        
        # Sort by progress difference (nearest first)
        opponent_data.sort(key=lambda x: x[0])
        
        # Get up to 3 nearest opponents
        features = []
        for j in range(3):
            if j < len(opponent_data):
                _, opp_idx = opponent_data[j]
                
                # Relative position
                rel_x = self.car_x[opp_idx] - self.car_x[agent_idx]
                rel_y = self.car_y[opp_idx] - self.car_y[agent_idx]
                
                # Relative velocity
                rel_vx = self.car_velocity[opp_idx] * np.cos(self.car_angle[opp_idx]) - \
                         self.car_velocity[agent_idx] * np.cos(self.car_angle[agent_idx])
                rel_vy = self.car_velocity[opp_idx] * np.sin(self.car_angle[opp_idx]) - \
                         self.car_velocity[agent_idx] * np.sin(self.car_angle[agent_idx])
                
                # Relative angle
                rel_angle = self.car_angle[opp_idx] - self.car_angle[agent_idx]
                # Normalize to [-pi, pi]
                rel_angle = (rel_angle + np.pi) % (2 * np.pi) - np.pi
                
                features.extend([rel_x / 100, rel_y / 100, rel_vx / 15, rel_vy / 15, rel_angle / np.pi])
            else:
                # Pad with zeros if fewer than 3 opponents
                features.extend([0, 0, 0, 0, 0])
        
        return np.array(features)
    
    def reset(self):

        """Reset environment to initial state"""

        # Place all cars at the same starting position (checkpoint 0)
        # Offset them slightly to the side to avoid initial overlaps

        start_checkpoint = self.track_segments[0]
        
        for i in range(self.num_agents):

            # Calculate perpendicular offset for side-by-side starting positions

            perp = start_checkpoint['perp']

            # Spread agents across track width (e.g., for 2 agents: -5 and +5 from center)

            offset_distance = (i - (self.num_agents - 1) / 2) * (self.track_width / (self.num_agents + 1))

            

            self.car_x[i] = start_checkpoint['x'] + perp[0] * offset_distance

            self.car_y[i] = start_checkpoint['y'] + perp[1] * offset_distance

            self.car_angle[i] = start_checkpoint['direction']

            self.car_velocity[i] = 0

            self.car_angular_velocity[i] = 0

            self.car_crashed[i] = False

            self.checkpoint_index[i] = 0  # All agents start at checkpoint 0

            self.laps_completed[i] = 0

            self.last_checkpoint_side[i] = None

            self.last_checkpoint_inside[i] = False

            self.prev_car_x[i] = self.car_x[i]

            self.prev_car_y[i] = self.car_y[i]

    

        self.steps = 0

        

        # Return observations for all agents

        return [self.get_observation(i) for i in range(self.num_agents)]
    
    def get_observation(self, agent_idx):
        """Get observation for a specific agent (12 base + 15 opponent = 27 features)"""
        if self.car_crashed[agent_idx]:
            return np.zeros(27)
        
        # Base observations (12 features - same as before)
        obs = []
        obs.append(self.car_velocity[agent_idx] / self.max_velocity)
        obs.append(self.car_angular_velocity[agent_idx] / self.max_angular_velocity)
        
        # Distance to track boundaries in 8 directions
        angles = np.linspace(0, 2*np.pi, 8, endpoint=False)
        for angle in angles:
            dist = self.cast_ray(agent_idx, angle)
            obs.append(dist / 100)
        
        # Track direction alignment
        next_checkpoint = self.track_segments[self.checkpoint_index[agent_idx]]
        track_direction = next_checkpoint['direction']
        angle_diff = self.car_angle[agent_idx] - track_direction
        angle_diff = (angle_diff + np.pi) % (2 * np.pi) - np.pi
        obs.append(angle_diff / np.pi)
        
        # Distance to next checkpoint
        dx = next_checkpoint['x'] - self.car_x[agent_idx]
        dy = next_checkpoint['y'] - self.car_y[agent_idx]
        dist_to_checkpoint = np.sqrt(dx**2 + dy**2)
        obs.append(min(dist_to_checkpoint / 100, 1.0))
        
        # Add opponent observations (15 features)
        opponent_features = self.find_nearest_opponents(agent_idx)
        obs.extend(opponent_features)
        
        return np.array(obs)
    
    def is_on_track(self, x, y, is_car=False):
        """Check if a point is within track boundaries using KD-tree"""
        # Use KD-tree for fast nearest neighbor lookup
        if hasattr(self, 'centerline_kdtree') and hasattr(self, 'inner_boundary') and hasattr(self, 'outer_boundary'):
            point = np.array([x, y])
            
            # Find closest point on centerline using KD-tree (O(log n) instead of O(n))
            dist_to_center, closest_idx = self.centerline_kdtree.query(point)
            
            # Get boundaries at closest point
            inner_pt = self.inner_boundary[closest_idx]
            outer_pt = self.outer_boundary[closest_idx]
            
            # Calculate track width at this point
            track_width_here = np.linalg.norm(outer_pt - inner_pt)
            
            # Point is on track if it's within track width
            radius_threshold = self.car_radius if is_car else 0
            if dist_to_center < (track_width_here + radius_threshold) * 0.7:
                dist_to_inner = np.linalg.norm(point - inner_pt)
                dist_to_outer = np.linalg.norm(point - outer_pt)
                if dist_to_inner < track_width_here * 1.2 and dist_to_outer < track_width_here * 1.2:
                    return True
            return False
        
        # Fallback: iterate through boundaries (shouldn't reach for loaded tracks)
        min_dist_inner = float('inf')
        min_dist_outer = float('inf')
        
        for i in range(len(self.inner_boundary)):
            inner_point = self.inner_boundary[i]
            outer_point = self.outer_boundary[i]
            
            dist_inner = np.sqrt((x - inner_point[0])**2 + (y - inner_point[1])**2)
            dist_outer = np.sqrt((x - outer_point[0])**2 + (y - outer_point[1])**2)
            
            min_dist_inner = min(min_dist_inner, dist_inner)
            min_dist_outer = min(min_dist_outer, dist_outer)
        
        radius_threshold = self.car_radius if is_car else 0
        on_track = min_dist_outer < (self.track_width + radius_threshold) and \
                   min_dist_inner > radius_threshold
        
        return on_track
    
    def cast_ray(self, agent_idx, relative_angle):
        """Cast ray from car in given direction to find distance to track edge"""
        angle = self.car_angle[agent_idx] + relative_angle
        max_ray_distance = 100
        
        left = 0
        right = max_ray_distance
        
        x_far = self.car_x[agent_idx] + max_ray_distance * math.cos(angle)
        y_far = self.car_y[agent_idx] + max_ray_distance * math.sin(angle)
        
        if self.is_on_track(x_far, y_far):
            return max_ray_distance
        
        while right - left > 1:
            mid = (left + right) / 2
            x = self.car_x[agent_idx] + mid * math.cos(angle)
            y = self.car_y[agent_idx] + mid * math.sin(angle)
            
            if self.is_on_track(x, y):
                left = mid
            else:
                right = mid
        
        return left
    
    def check_collisions(self):
        """Check and resolve collisions between all pairs of active cars"""
        if not self.enable_collisions:
            return
        
        for i in range(self.num_agents):
            if self.car_crashed[i]:
                continue
            
            for j in range(i + 1, self.num_agents):
                if self.car_crashed[j]:
                    continue
                
                # Calculate distance between cars
                dx = self.car_x[j] - self.car_x[i]
                dy = self.car_y[j] - self.car_y[i]
                dist = np.sqrt(dx**2 + dy**2)
                
                # Check if collision occurred
                if dist < 2 * self.car_radius:
                    # Elastic collision response
                    # Collision normal (from i to j)
                    if dist < 0.1:
                        dist = 0.1  # Avoid division by zero
                    nx = dx / dist
                    ny = dy / dist
                    
                    # Relative velocity
                    v1x = self.car_velocity[i] * np.cos(self.car_angle[i])
                    v1y = self.car_velocity[i] * np.sin(self.car_angle[i])
                    v2x = self.car_velocity[j] * np.cos(self.car_angle[j])
                    v2y = self.car_velocity[j] * np.sin(self.car_angle[j])
                    
                    # Velocity components along collision normal
                    v1n = v1x * nx + v1y * ny
                    v2n = v2x * nx + v2y * ny
                    
                    # Don't resolve if velocities are separating
                    if v1n - v2n <= 0:
                        continue
                    
                    # Elastic collision: exchange normal components
                    v1n_new = v2n
                    v2n_new = v1n
                    
                    # Reconstruct velocities
                    v1x_new = v1x + (v1n_new - v1n) * nx
                    v1y_new = v1y + (v1n_new - v1n) * ny
                    v2x_new = v2x + (v2n_new - v2n) * nx
                    v2y_new = v2y + (v2n_new - v2n) * ny
                    
                    # Update velocities and angles
                    self.car_velocity[i] = np.sqrt(v1x_new**2 + v1y_new**2)
                    self.car_angle[i] = np.arctan2(v1y_new, v1x_new)
                    self.car_velocity[j] = np.sqrt(v2x_new**2 + v2y_new**2)
                    self.car_angle[j] = np.arctan2(v2y_new, v2x_new)
                    
                    # Separate cars to avoid overlap
                    overlap = 2 * self.car_radius - dist
                    self.car_x[i] -= nx * overlap / 2
                    self.car_y[i] -= ny * overlap / 2
                    self.car_x[j] += nx * overlap / 2
                    self.car_y[j] += ny * overlap / 2
    
    def step(self, actions):
        """
        Step all agents simultaneously
        actions: list of [acceleration, steering] for each agent
        Returns: observations, rewards, terminateds, truncateds, infos (all lists)
        """
        observations = []
        rewards = []
        terminateds = []
        truncateds = []
        infos = []
        
        # Update all agents
        for i in range(self.num_agents):
            if self.car_crashed[i]:
                # Crashed agents don't move
                observations.append(np.zeros(27))
                rewards.append(0)
                terminateds.append(True)
                truncateds.append(False)
                infos.append({})
                continue
            
            acceleration, steering = actions[i]
            
            # Update velocity
            if acceleration > 0:
                self.car_velocity[i] += acceleration * self.acceleration
            else:
                self.car_velocity[i] += acceleration * self.brake_power
            
            prev_x = self.car_x[i]
            prev_y = self.car_y[i]
            self.car_velocity[i] *= self.friction
            self.car_velocity[i] = np.clip(self.car_velocity[i], -self.max_velocity, self.max_velocity)
            
            # Update angular velocity
            speed_ratio = abs(self.car_velocity[i]) / self.max_velocity
            turn_effectiveness = max(0.3, 1.0 - speed_ratio * 0.7)
            self.car_angular_velocity[i] = steering * self.turn_speed * turn_effectiveness
            
            # Update angle and position
            self.car_angle[i] += self.car_angular_velocity[i]
            self.car_angle[i] = self.car_angle[i] % (2 * math.pi)
            
            self.car_x[i] += self.car_velocity[i] * math.cos(self.car_angle[i])
            self.car_y[i] += self.car_velocity[i] * math.sin(self.car_angle[i])
            self.prev_car_x[i] = prev_x
            self.prev_car_y[i] = prev_y
        
        # Check collisions between all active agents
        self.check_collisions()
        
        # Calculate rewards and check termination for each agent
        for i in range(self.num_agents):
            if self.car_crashed[i]:
                observations.append(np.zeros(27))
                rewards.append(0)
                terminateds.append(True)
                truncateds.append(False)
                infos.append({})
                continue
            
            reward = self.calculate_reward(i)
            
            # Check if agent crashed
            if not self.is_on_track(self.car_x[i], self.car_y[i], is_car=True):
                self.car_crashed[i] = True
                terminated = True
            else:
                terminated = False
            
            observations.append(self.get_observation(i))
            rewards.append(reward)
            terminateds.append(terminated)
            truncateds.append(False)
            infos.append({})
        
        # Update global step counter
        self.steps += 1
        
        # Check if episode should end (all crashed or time limit)
        all_crashed = np.all(self.car_crashed)
        time_limit_reached = self.steps >= self.max_steps
        
        if all_crashed or time_limit_reached:
            for i in range(self.num_agents):
                truncateds[i] = time_limit_reached and not terminateds[i]
        
        return observations, rewards, terminateds, truncateds, infos
    
    def calculate_reward(self, agent_idx):
        """Calculate reward for specific agent based on progress"""
        if self.car_crashed[agent_idx]:
            return 0
        
        reward = 0
        next_checkpoint = self.track_segments[self.checkpoint_index[agent_idx]]
        
        prev_side = self._checkpoint_side(next_checkpoint, self.prev_car_x[agent_idx], self.prev_car_y[agent_idx])
        side = self._checkpoint_side(next_checkpoint, self.car_x[agent_idx], self.car_y[agent_idx])
        was_inside = self.last_checkpoint_inside[agent_idx]
        inside_box = self._is_within_checkpoint_box(next_checkpoint, self.car_x[agent_idx], self.car_y[agent_idx])
        self.last_checkpoint_inside[agent_idx] = inside_box
        
        to_car_x = self.car_x[agent_idx] - next_checkpoint['x']
        to_car_y = self.car_y[agent_idx] - next_checkpoint['y']
        
        crossed = (prev_side * side < 0)
        entered_box = inside_box and not was_inside
        
        if crossed or entered_box:
            car_direction = self.car_angle[agent_idx]
            track_direction = next_checkpoint['direction']
            
            angle_diff = abs(car_direction - track_direction)
            angle_diff = min(angle_diff, 2*np.pi - angle_diff)
            
            if angle_diff < np.pi/2:
                dist_from_checkpoint = np.sqrt(to_car_x**2 + to_car_y**2)
                
                if dist_from_checkpoint < self.track_width * 1.5 or inside_box:
                    reward += 1
                    self.checkpoint_index[agent_idx] = (self.checkpoint_index[agent_idx] + 1) % len(self.track_segments)
                    self.last_checkpoint_inside[agent_idx] = False
                    
                    new_checkpoint = self.track_segments[self.checkpoint_index[agent_idx]]
                    new_side = self._checkpoint_side(new_checkpoint, self.car_x[agent_idx], self.car_y[agent_idx])
                    if new_side == 0:
                        offset_x = self.car_x[agent_idx] + np.cos(self.car_angle[agent_idx]) * 1e-3
                        offset_y = self.car_y[agent_idx] + np.sin(self.car_angle[agent_idx]) * 1e-3
                        new_side = self._checkpoint_side(new_checkpoint, offset_x, offset_y)
                    self.last_checkpoint_side[agent_idx] = new_side if new_side != 0 else -1
                    
                    if self.checkpoint_index[agent_idx] == 0:
                        self.laps_completed[agent_idx] += 1
                        reward += 40
                else:
                    self.last_checkpoint_side[agent_idx] = side if side != 0 else prev_side
            else:
                self.last_checkpoint_side[agent_idx] = side if side != 0 else prev_side
        else:
            self.last_checkpoint_side[agent_idx] = side if side != 0 else prev_side
        
        return reward
    
    def _is_within_checkpoint_box(self, checkpoint, x, y):
        dir_vec = np.array([np.cos(checkpoint['direction']), np.sin(checkpoint['direction'])])
        rel = np.array([x - checkpoint['x'], y - checkpoint['y']])
        along = np.dot(rel, dir_vec)
        perp = np.dot(rel, checkpoint['perp'])
        half_length = self.track_width * 0.5
        half_width = self.track_width
        return abs(along) <= half_length and abs(perp) <= half_width
    
    def _checkpoint_side(self, checkpoint, x, y, epsilon=1e-6):
        perp = checkpoint['perp']
        dot = (x - checkpoint['x']) * perp[0] + (y - checkpoint['y']) * perp[1]
        if dot > epsilon:
            return 1
        if dot < -epsilon:
            return -1
        return 0
    
    def render(self):
        """Simple text-based rendering"""
        if self.render_mode == "human":
            active_count = np.sum(~self.car_crashed)
            print(f"Step {self.steps}/{self.max_steps}, Active agents: {active_count}/{self.num_agents}")