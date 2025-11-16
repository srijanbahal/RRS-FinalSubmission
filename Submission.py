
import math
import random
import pygame
from collections import deque
from Box2D.b2 import world, polygonShape, dynamicBody, staticBody
import json
import os
import logging
from dotenv import load_dotenv

load_dotenv()

try:
    from groq import Groq
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("Groq library not found. Install with: pip install groq")

# Setup logging for LLM decisions
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('llm_decisions.log'),
        logging.StreamHandler()
    ]
)
llm_logger = logging.getLogger('LLM_Decisions')

# ---------- CONFIG ----------
pygame.init()
info = pygame.display.Info()
SCREEN_W, SCREEN_H = info.current_w, info.current_h
BASE_W, BASE_H = 1920, 1080

# Physics world scaling factor (Box2D works best with small numbers)
PPM = 20.0

WORLD_W, WORLD_H = 3000, 2000
FPS = 60
TIME_STEP = 1.0 / FPS

NUM_AI = 7  # 7 F1 teams racing
LAPS_TO_FINISH = 5

# LLM Configuration (Groq - Llama 70b)
# To use LLM agents:
# 1. Install: pip install groq
# 2. Set your Groq API key: export GROQ_API_KEY='your-key-here' (Linux/Mac) 
#    or set GROQ_API_KEY=your-key-here (Windows)
#    Get your API key from: https://console.groq.com/
# 3. Set USE_LLM = True below
# Note: Groq offers fast inference speeds. Adjust LLM_DECISION_INTERVAL to control API call frequency.
USE_LLM = True  # Set to False to use traditional AI (no API calls)
LLM_MODEL = "llama-3.3-70b-versatile"  # Groq's Llama 70b model (fast inference)
LLM_TEMPERATURE = 0.3  # Lower temperature for more consistent decisions (0.0-1.0)
LLM_DECISION_INTERVAL = 3  # Make LLM decision every N frames (3 = ~20 decisions/sec at 60fps - good balance)

# Car physics (now used to apply forces)
ACCEL_FORCE = 30.0    # SCALED DOWN significantly for visible overtaking
BRAKE_FORCE = 80.0    # SCALED DOWN proportionally
TURN_TORQUE = 80.0    # SCALED DOWN for smoother steering
DRAG = 0.992

# Tire compounds
TIRE_COMPOUNDS = {
    'soft': {'grip': 1.25, 'color': (255, 50, 50)},
    'medium': {'grip': 1.0, 'color': (255, 200, 0)},
    'hard': {'grip': 0.85, 'color': (220, 220, 220)},
}

# Engine modes
ENGINE_MODES = {
    'qualifying': {'power': 1.15},
    'race': {'power': 1.0},
    'conservation': {'power': 0.8},
}

# ========== RED & BLACK THEME (Trackshift Style) ==========
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK_BG = (10, 10, 10)  # Pure black background
PANEL_BG = (20, 20, 20)  # Dark gray panels
HEADER_BG = (15, 15, 15)  # Slightly lighter header
GRAY = (150, 150, 150)  # Medium gray
DARK_GRAY = (40, 40, 40)  # Dark gray
RED = (220, 0, 0)  # Primary red accent
RED_BRIGHT = (255, 50, 50)  # Bright red
RED_DARK = (150, 0, 0)  # Dark red
YELLOW = (200, 150, 0)  # Muted yellow for positions
ORANGE = (200, 100, 0)  # Muted orange for positions
GREEN = (100, 150, 100)  # Muted green (minimal use)
LIGHT_GRAY = (200, 200, 200)  # Light text
TRACK_GRAY = (60, 65, 75)  # Track color (unchanged for visibility)
GRASS_GREEN = (34, 139, 34)  # Grass (unchanged)
SAND_YELLOW = (238, 203, 173)  # Sand (unchanged)
UI_BORDER = RED  # Red borders
ACCENT_RED = RED  # Primary accent
# Telemetry colors - muted, professional
TELEMETRY_BG = (15, 15, 15)
TELEMETRY_BAR_BG = (30, 30, 30)
TELEMETRY_TEXT = (220, 220, 220)


screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("RRS - Reinforcement Racing System")
clock = pygame.time.Clock()

# ========== DYNAMIC FONT AND UI SCALING ==========
def scale_x(val): return int(val * (SCREEN_W / BASE_W))
def scale_y(val): return int(val * (SCREEN_H / BASE_H))
def get_scaled_font_size(base_size):
    scale_factor = min(SCREEN_W / BASE_W, SCREEN_H / BASE_H)
    return max(10, int(base_size * scale_factor))

# Poppins font - primary font for UI
def get_font(size, bold=False):
    """Get Poppins font, fallback to system fonts."""
    font_names = ["Helvetica"]
    for name in font_names:
        try:
            return pygame.font.SysFont(name, size, bold=bold)
        except:
            continue
    # Fallback to default
    return pygame.font.Font(None, size)

font_xs = get_font(get_scaled_font_size(14))
font_sm = get_font(get_scaled_font_size(18))
font_md = get_font(get_scaled_font_size(22))
font_lg = get_font(get_scaled_font_size(26), bold=True)
font_xl = get_font(get_scaled_font_size(32), bold=True)
font_xxl = get_font(get_scaled_font_size(40), bold=True)  # For RRS branding

def clamp(x, a, b): return max(a, min(b, x))
def lerp(a, b, t): return a + (b - a) * t

def catmull_rom_spline(p0, p1, p2, p3, t):
    t2, t3 = t * t, t * t * t
    x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
    y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
    return x, y



# ---------- Track ----------
class Track:
    def __init__(self):
        """
        Redesigned F1-style circuit:
        - Long main straight
        - Tight hairpin
        - Flowing esses
        - Narrower track width
        """
        # NEW: More complex control points for a "real" circuit
        control_points = [
            (1000, 1800), # 0: Start/Finish Line
            (1800, 1800), # 1: End of Main Straight
            (2200, 1600), # 2: T1 Entry
            (2250, 1200), # 3: T2 Apex
            (2100, 900),  # 4: T3 (Hairpin entry)
            (1900, 800),  # 5: Hairpin Apex
            (1700, 900),  # 6: Hairpin Exit
            (1500, 1100), # 7: Esses Entry
            (1300, 1300), # 8: Esses Middle
            (1100, 1400), # 9: Esses Exit
            (700, 1400),  # 10: Back "Straight"
            (500, 1500),  # 11: Chicane Entry
            (650, 1650),  # 12: Chicane Middle
            (800, 1700),  # 13: Chicane Exit
        ]

        self.waypoints = []
        num_points = len(control_points)
        for i in range(num_points):
            p0, p1 = control_points[(i - 1 + num_points) % num_points], control_points[i]
            p2, p3 = control_points[(i + 1) % num_points], control_points[(i + 2) % num_points]
            
            # More points for smoother curves on complex track
            for t_step in range(100): 
                self.waypoints.append(catmull_rom_spline(p0, p1, p2, p3, t_step / 100.0))

        # Geometry parameters
        # CHANGED: Narrower track
        self.track_width, self.barrier_width = 100, 15

        # CHANGED: Start line moved to new main straight
        self.start_line = (1400, 1800)

        # CHANGED: Pit lane moved to be parallel to new main straight
        self.pit_rect = pygame.Rect(950, 1850, 800, 60)

    def draw(self, surf, cam_offset):
        surf.fill(GRASS_GREEN)
        pygame.draw.rect(surf, GRASS_GREEN, (0, 0, surf.get_width(), surf.get_height()))

        # Draw sand background (large to prevent leaks)
        track_points = [(p[0] - cam_offset[0], p[1] - cam_offset[1]) for p in self.waypoints]
        pygame.draw.lines(surf, SAND_YELLOW, True, track_points, self.track_width + 180)

        # Draw main asphalt track
        pygame.draw.lines(surf, TRACK_GRAY, True, track_points, self.track_width + 20)

        # Barriers
        for i, p1 in enumerate(track_points):
            p2 = track_points[(i + 1) % len(track_points)]
            dx, dy = p2[0] - p1[0], p2[1] - p1[1]
            mag = math.hypot(dx, dy)
            if mag == 0:
                continue
            nx, ny = -dy / mag, dx / mag
            # CHANGED: Uses new self.track_width
            offset = self.track_width / 2 + self.barrier_width / 2

            p1_outer = (p1[0] + nx * offset, p1[1] + ny * offset)
            p2_outer = (p2[0] + nx * offset, p2[1] + ny * offset)
            p1_inner = (p1[0] - nx * offset, p1[1] - ny * offset)
            p2_inner = (p2[0] - nx * offset, p2[1] - ny * offset)

            color = RED if (i % 16 < 8) else WHITE
            pygame.draw.line(surf, color, p1_outer, p2_outer, self.barrier_width)
            pygame.draw.line(surf, color, p1_inner, p2_inner, self.barrier_width)

        # Draw pit lane
        pit_rect = self.pit_rect.move(-cam_offset[0], -cam_offset[1])
        pygame.draw.rect(surf, (50, 50, 65), pit_rect)
        pygame.draw.rect(surf, WHITE, pit_rect, 2)
        pit_text = font_sm.render("PIT LANE", True, YELLOW)
        surf.blit(pit_text, (pit_rect.x + 10, pit_rect.y + 10))

        # --- NEW: REALISTIC START LINE ---
        sx, sy = self.start_line[0] - cam_offset[0], self.start_line[1] - cam_offset[1]
        
        # Line is perpendicular to the track (which is horizontal here)
        # So, it's a vertical line.
        start_y = sy - self.track_width / 2
        num_checkers = 10 # 10 checkers high
        checker_height = self.track_width / num_checkers
        checker_width = 20 # How "thick" the line is
        
        for i in range(num_checkers):
            color = BLACK if i % 2 == 0 else WHITE
            pygame.draw.rect(
                surf, color,
                (sx - checker_width / 2,
                 start_y + i * checker_height,
                 checker_width, 
                 checker_height + 1) # +1 to fill gaps
            )
        # -----------------------------------

        # Centerline dots
        for i in range(0, len(self.waypoints), 20):
            x, y = self.waypoints[i]
            pygame.draw.circle(surf, WHITE, (int(x - cam_offset[0]), int(y - cam_offset[1])), 3)
    
    def get_closest_point_on_track(self, car_x, car_y):
        """Find the closest point on the track centerline to a given position."""
        min_dist = float('inf')
        closest_point = self.waypoints[0]
        closest_idx = 0
        
        for i, (wx, wy) in enumerate(self.waypoints):
            dist = math.hypot(wx - car_x, wy - car_y)
            if dist < min_dist:
                min_dist = dist
                closest_point = (wx, wy)
                closest_idx = i
        
        return closest_point, closest_idx, min_dist
    
    def get_track_normal(self, waypoint_idx):
        """Get the normal vector (perpendicular) to the track at a waypoint."""
        wp1 = self.waypoints[waypoint_idx]
        wp2 = self.waypoints[(waypoint_idx + 5) % len(self.waypoints)]  # Look ahead a bit
        
        dx = wp2[0] - wp1[0]
        dy = wp2[1] - wp1[1]
        mag = math.hypot(dx, dy)
        
        if mag == 0:
            return (1, 0)  # Default normal
        
        # Normal vector (perpendicular to track direction)
        nx = -dy / mag
        ny = dx / mag
        
        return (nx, ny)
    
    def get_distance_from_track_center(self, car_x, car_y):
        """Get the perpendicular distance from car to track centerline."""
        closest_point, closest_idx, dist_to_center = self.get_closest_point_on_track(car_x, car_y)
        normal = self.get_track_normal(closest_idx)
        
        # Vector from closest point to car
        dx = car_x - closest_point[0]
        dy = car_y - closest_point[1]
        
        # Project onto normal to get perpendicular distance
        perpendicular_dist = dx * normal[0] + dy * normal[1]
        
        return perpendicular_dist, closest_point, closest_idx


# # ---------- Car ----------
# class Car:
#     def __init__(self, sim_world, id, x, y, color, team_name, initial_angle=0.0):
#         # Telemetry-related properties
#         self.fuel = 100.0          # percentage
#         self.tire_wear = 0.0       # percentage
#         self.tire_temp = 45.0      # °C
#         self.brake_temp = 40.0     # °C
#         self.engine_temp = 85.0    # °C
#         self.ers = 100.0           # %
#         self.downforce_level = 5
#         self.drs_enabled = False

#         self.id, self.team_name, self.color = id, team_name, color
#         self.width, self.length = 20, 36
        
#         # ========== PyBox2D BODY CREATION ==========
#         self.body = sim_world.CreateDynamicBody(
#             position=(x / PPM, y / PPM),
#             angle=initial_angle,  # FIXED: Set initial angle to face track direction
#             linearDamping=0.8,   # Simulates friction and air resistance
#             angularDamping=4.0, # Makes turning more stable
#         )
#         self.body.userData = self # Link the body back to the car object
#         shape = polygonShape(box=(self.length / 2 / PPM, self.width / 2 / PPM))
#         self.body.CreateFixture(shape=shape, density=1.0)
#         # ==========================================
        
#         # Public properties read from physics body
#         self.x, self.y, self.angle, self.speed = x, y, math.degrees(initial_angle), 0

#         self.lap, self.finished, self.position = 0, False, 1
#         self.total_time, self.current_lap_time, self.best_lap, self.last_lap_time = 0.0, 0.0, None, None
        
#         self.tire_compound = random.choice(['soft', 'medium', 'hard'])
#         self.engine_mode = 'race'
#         self.in_pit, self.pit_stops = False, 0
#         self.waypoint_index = 0
#         self._last_pass = None

#     def get_lateral_velocity(self):
#         """Returns the sideways velocity vector."""
#         right_normal = self.body.GetWorldVector((0, 1))
#         return right_normal.dot(self.body.linearVelocity) * right_normal

#     def update_physics(self, action):
#         """
#         Apply forces and torques to this car's physics body based on control actions.
#         Realistic and stable F1-style vehicle dynamics tuned for Box2D.
#         """
#         # ---------------------------------------------------
#         # CONFIGURABLE PARAMETERS (tune these as needed)
#         # ---------------------------------------------------
#         grip = TIRE_COMPOUNDS[self.tire_compound]['grip']
#         engine_power = ENGINE_MODES[self.engine_mode]['power']
#         max_accel_force = ACCEL_FORCE * engine_power
#         max_brake_force = BRAKE_FORCE
#         max_turn_torque = TURN_TORQUE
#         lateral_grip_factor = 12.0 * grip     # INCREASED for better track adhesion
#         longitudinal_drag_coeff = 0.25        # 0.2–0.3 is realistic
#         angular_vel_limit = 8.0               # REDUCED for more stable turning
#         angular_vel_damp_factor = 0.85        # STRONGER damping for stability
#         steer_speed_scale_min = 0.5           # stronger steering at low speed
#         steer_speed_scale_max = 15.0          # weaker steering at high speed (increased range)
#         throttle_smooth = 0.15                # SMOOTHER throttle response
#         # ---------------------------------------------------

#         # --- Smoothed throttle for stability ---
#         throttle_cmd = clamp(action.get('throttle', 0.0), -1.0, 1.0)
#         self.throttle_input = getattr(self, 'throttle_input', 0.0)
#         self.throttle_input = lerp(self.throttle_input, throttle_cmd, throttle_smooth)

#         steer_input = clamp(action.get('steer', 0.0), -1.0, 1.0)

#         # --- Get orientation vectors ---
#         forward_normal = self.body.GetWorldVector(localVector=(1, 0))
#         right_normal   = self.body.GetWorldVector(localVector=(0, 1))
#         vel = self.body.linearVelocity

#         # ===================================================
#         # 1️⃣  LATERAL FRICTION  (kill side slip)
#         # ===================================================
#         lateral_speed = right_normal.dot(vel)
#         lateral_impulse = -right_normal * clamp(
#             lateral_speed * self.body.mass,
#             -self.body.mass * lateral_grip_factor,
#             self.body.mass * lateral_grip_factor,
#         )
#         self.body.ApplyLinearImpulse(lateral_impulse, self.body.worldCenter, True)

#         # ===================================================
#         # 2️⃣  LONGITUDINAL DRAG (air resistance)
#         # ===================================================
#         forward_speed = forward_normal.dot(vel)
#         drag_force = -forward_normal * forward_speed * abs(forward_speed) * longitudinal_drag_coeff
#         self.body.ApplyForce(drag_force, self.body.worldCenter, True)

#         # ===================================================
#         # 3️⃣  ACCELERATION / BRAKING
#         # ===================================================
#         if self.throttle_input > 0.0:
#             # accelerate
#             accel_force = forward_normal * max_accel_force * self.throttle_input
#             self.body.ApplyForce(accel_force, self.body.worldCenter, True)
#         elif self.throttle_input < 0.0:
#             # braking
#             brake_force = forward_normal * max_brake_force * self.throttle_input
#             self.body.ApplyForce(brake_force, self.body.worldCenter, True)

#         # ===================================================
#         # 4️⃣  STEERING TORQUE (speed-scaled)
#         # ===================================================
#         speed = max(self.body.linearVelocity.length, steer_speed_scale_min)
#         speed_factor = clamp(speed, steer_speed_scale_min, steer_speed_scale_max)
#         turn_strength = max_turn_torque * steer_input / speed_factor
#         self.body.ApplyTorque(turn_strength, True)

#         # ===================================================
#         # 5️⃣  STABILIZATION (spin and velocity clamping)
#         # ===================================================
#         if abs(self.body.angularVelocity) > angular_vel_limit:
#             self.body.angularVelocity *= angular_vel_damp_factor

#         # --- optional tiny linear damping correction ---
#         if vel.length > 0.001:
#             self.body.linearDamping = 0.3 + 0.1 * (1.0 - grip)
#         else:
#             self.body.linearDamping = 1.0

#     def apply_track_constraints(self, track):
#         """Apply forces to keep car within track boundaries."""
#         if not hasattr(self, 'x') or not hasattr(self, 'y'):
#             return
        
#         perpendicular_dist, closest_point, closest_idx = track.get_distance_from_track_center(self.x, self.y)
#         max_off_track = track.track_width / 2 * 0.85  # Allow 85% of track width (some margin for turns)
        
#         # If car is too far from centerline, apply correction force
#         if abs(perpendicular_dist) > max_off_track:
#             # Get normal vector
#             normal = track.get_track_normal(closest_idx)
            
#             # Calculate direction vector from car to closest point on track
#             dx = closest_point[0] - self.x
#             dy = closest_point[1] - self.y
#             dist_to_closest = math.hypot(dx, dy)
            
#             if dist_to_closest > 0.1:  # Avoid division by zero
#                 # Normalize direction to track center
#                 direction_to_center = (dx / dist_to_closest, dy / dist_to_closest)
#             else:
#                 # If already at closest point, use normal
#                 # Determine which way to push based on perpendicular_dist sign
#                 if perpendicular_dist > 0:
#                     # Car is on positive side (right), push left (negative normal)
#                     direction_to_center = (-normal[0], -normal[1])
#                 else:
#                     # Car is on negative side (left), push right (positive normal)
#                     direction_to_center = normal
            
#             # Calculate correction force (stronger the further off track)
#             off_track_amount = abs(perpendicular_dist) - max_off_track
#             correction_strength = min(off_track_amount * 8.0, 200.0)  # Increased correction force
            
#             # Apply correction force toward track center
#             correction_force = (
#                 direction_to_center[0] * correction_strength / PPM,
#                 direction_to_center[1] * correction_strength / PPM
#             )
#             self.body.ApplyForce(correction_force, self.body.worldCenter, True)
            
#             # Also reduce speed if significantly off track
#             if abs(perpendicular_dist) > max_off_track * 1.3:
#                 # Moderate braking if way off track
#                 forward_normal = self.body.GetWorldVector(localVector=(1, 0))
#                 brake_force = -forward_normal * self.body.linearVelocity.length * 1.5
#                 self.body.ApplyForce(brake_force, self.body.worldCenter, True)

        
#     def check_pit_stop(self):
#         """Simulated pit stop entry, stay, and exit."""
#         # Start pit stop if fuel/tire thresholds crossed and not already in pit
#         if not self.in_pit and (self.fuel < 15.0 or self.tire_wear > 80.0):
#             # Drive toward pit lane
#             self.target_pit = (random.uniform(1850, 2100), random.uniform(1520, 1580))
#             self.in_pit = True
#             self.pit_timer = 0.0
#             self.pit_stops += 1

#         # If in pit lane, simulate being stationary for a while
#         if self.in_pit:
#             self.pit_timer += 1 / FPS

#             # During first 1s: move slowly into pit lane area
#             if self.pit_timer < 1.0:
#                 tx, ty = self.target_pit
#                 dx, dy = tx - self.x, ty - self.y
#                 angle = math.atan2(dy, dx)
#                 self.body.linearVelocity = (math.cos(angle) * 2.0 / PPM, math.sin(angle) * 2.0 / PPM)

#             # Stay still during service
#             elif 1.0 <= self.pit_timer < 4.0:
#                 self.body.linearVelocity = (0, 0)

#             # Exit pit after 4s
#             else:
#                 self.in_pit = False
#                 self.target_pit = None
#                 self.fuel = 100.0
#                 self.tire_wear = 0.0
#                 self.tire_temp = 45.0
#                 self.brake_temp = 40.0
#                 self.engine_temp = 85.0
#                 self.ers = 100.0




#     def sync_with_physics(self):
#         """Updates car's state from its physics body."""
#         pos = self.body.position
#         self.x, self.y = pos.x * PPM, pos.y * PPM
#         self.angle = math.degrees(self.body.angle)
#         self.speed = self.body.linearVelocity.length * PPM
#         # Simple telemetry simulation
#         self.fuel = max(0.0, self.fuel - 0.01)                 # burns fuel slowly
#         self.tire_wear = min(100.0, self.tire_wear + 0.005)    # tires wear over time
#         self.tire_temp = min(130.0, self.tire_temp + abs(self.speed) * 0.002)
#         self.brake_temp = min(1000.0, self.brake_temp + abs(self.speed) * 0.005)
#         self.engine_temp = clamp(85.0 + abs(self.speed) * 0.02, 85.0, 130.0)
#         self.ers = max(0.0, self.ers - 0.002)
#         self.check_pit_stop()



#     def draw(self, surf, cam_offset):
#         car_surf = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
#         pygame.draw.rect(car_surf, self.color, (0, 0, self.length, self.width), border_radius=4)
#         pygame.draw.rect(car_surf, (30, 30, 30), (self.length * 0.4, 4, self.length * 0.25, self.width - 8), border_radius=2)
#         tire_color = TIRE_COMPOUNDS[self.tire_compound]['color']
#         pygame.draw.circle(car_surf, tire_color, (self.length - 8, 4), 3)
#         pygame.draw.circle(car_surf, tire_color, (self.length - 8, self.width - 4), 3)
        
#         rotated = pygame.transform.rotate(car_surf, -self.angle)
#         rect = rotated.get_rect(center=(self.x - cam_offset[0], self.y - cam_offset[1]))
#         surf.blit(rotated, rect.topleft)
    
# ---------- Decision Analysis System (XAI) ----------
class DecisionAnalysisSystem:
    """Dynamic decision analysis system that matches keywords to current race conditions."""
    def __init__(self):
        # Decision database with keywords
        self.decisions = [
            {
                "id": 1,
                "decision": "Pit this lap for medium tyres",
                "xai_explanation": {
                    "reasoning": "Tyre degradation has reached the steep drop-off phase (0.18s/lap loss). Gap to car ahead is 2.7s; projected rejoin gap is 20.4s. Fresh mediums provide 0.95s/lap advantage. Monte Carlo simulations show a 74% overtake probability within 6 laps.",
                    "expected_outcome": "Gain 1 position within 5–6 laps",
                    "risk": "Low"
                },
                "keywords": ["pit stop", "tyre degradation", "lap time delta", "undercut", "rejoin gap"]
            },
            {
                "id": 2,
                "decision": "Hold defensive line at Turn 4",
                "xai_explanation": {
                    "reasoning": "Opponent behind has 11 km/h DRS advantage. Counter-overtake success rate at T4 is 23%. High risk of front-wing damage. Recommended to recharge 4% ERS and attempt at next DRS zone.",
                    "expected_outcome": "Maintain position with reduced risk",
                    "risk": "Medium"
                },
                "keywords": ["defence", "DRS", "ERS recharge", "collision risk", "turn entry"]
            },
            {
                "id": 3,
                "decision": "Apply 60-meter lift-and-coast for next 3 laps",
                "xai_explanation": {
                    "reasoning": "Fuel delta is -1.0kg and brake temps at 940°C. Lift-and-coast reduces fuel burn by 0.32kg/lap and lowers brake temps by ~35°C. Lap time loss limited to 0.18s.",
                    "expected_outcome": "Stabilize fuel and brake temperatures",
                    "risk": "Low"
                },
                "keywords": ["lift-and-coast", "fuel delta", "brake temperature", "thermal management", "consumption"]
            },
            {
                "id": 4,
                "decision": "Stay out for 2 more laps before pitting",
                "xai_explanation": {
                    "reasoning": "Tyre wear rate stable at 0.06s/lap. Pitting now drops into dense traffic costing 5.2 seconds. Extending stint gives 62% overcut potential.",
                    "expected_outcome": "Better rejoin window",
                    "risk": "Low"
                },
                "keywords": ["stint management", "tyre wear", "overcut", "rejoin window", "degradation threshold"]
            },
            {
                "id": 5,
                "decision": "Increase engine mode to Mode 6 for next 4 laps",
                "xai_explanation": {
                    "reasoning": "Tyres in optimal temperature (88–92°C). Car ahead losing pace due to overheating. Engine Mode 6 gives 0.42s/lap gain for 2.8% more fuel burn.",
                    "expected_outcome": "Net 1.8s race-time gain",
                    "risk": "Medium"
                },
                "keywords": ["engine mode", "fuel consumption", "tyre temperature", "push phase", "delta"]
            },
            {
                "id": 6,
                "decision": "Deploy 6% ERS at exit of Turn 10",
                "xai_explanation": {
                    "reasoning": "Opponent traction loss due to 104°C rear-left tyre. 6% ERS gives +13 km/h top speed. Predicted 67% overtake success.",
                    "expected_outcome": "Overtake on next straight",
                    "risk": "Medium"
                },
                "keywords": ["ERS deployment", "traction", "tyre temperature", "acceleration", "overtaking probability"]
            },
            {
                "id": 7,
                "decision": "Switch to intermediate tyres at end of lap",
                "xai_explanation": {
                    "reasoning": "Grip coefficient down 7%. Rain intensity rising to 0.8 mm/min. Slicks would lose 2.4s/lap. Intermediates stabilize pace.",
                    "expected_outcome": "Time loss minimized in wet transition",
                    "risk": "Low"
                },
                "keywords": ["weather", "grip coefficient", "rainfall", "slicks", "intermediate tyres"]
            },
            {
                "id": 8,
                "decision": "Box immediately under Safety Car",
                "xai_explanation": {
                    "reasoning": "Pit delta reduced by 10.8s under SC. Tyre life at 54% entering non-linear wear zone. Traffic-free rejoin predicted. 81% probability of gaining 1–2 places.",
                    "expected_outcome": "Gain positions with minimal pit loss",
                    "risk": "Low"
                },
                "keywords": ["safety car", "pit delta", "tyre life", "rejoin window", "free stop"]
            },
            {
                "id": 9,
                "decision": "Reduce brake bias by 1.5% and short-shift gears 3–5",
                "xai_explanation": {
                    "reasoning": "Brake temps at 980°C risk fade. Oil temp at 123°C. Short-shifting lowers RPM and oil temps by ~4°C/lap. Brake bias shift reduces load by 2.1%.",
                    "expected_outcome": "Lower brake and engine temperatures",
                    "risk": "Medium"
                },
                "keywords": ["brake bias", "short-shifting", "oil temperature", "thermal load", "RPM"]
            },
            {
                "id": 10,
                "decision": "Driver delayed pit stop by 2 laps",
                "xai_explanation": {
                    "reasoning": "Ideal pit: Lap 17. Actual pit: Lap 19. Drop-off at 0.22s/lap caused 6.4s total loss. One position lost to Car #11. Models predicted 5.8–7.1s loss.",
                    "expected_outcome": "Post-analysis deviation insight",
                    "risk": "High"
                },
                "keywords": ["deviation analysis", "tyre drop-off", "time loss", "stint extension", "position loss"]
            }
        ]
        self.current_decision = None
        self.decision_update_counter = 0
        self.decision_update_interval = 180  # Update every 3 seconds at 60fps
    
    def analyze_state(self, haas_car, all_cars, track):
        """Analyze current state and match to best decision based on keywords."""
        if not haas_car:
            return None
        
        # Extract current state features for keyword matching
        state_features = []
        
        # Tyre-related
        if haas_car.tire_wear > 60:
            state_features.extend(["tyre degradation", "tyre wear", "tyre drop-off", "degradation threshold"])
        if haas_car.tire_wear > 75:
            state_features.extend(["pit stop", "stint management"])
        
        # Fuel-related
        if haas_car.fuel < 30:
            state_features.extend(["fuel delta", "fuel consumption", "consumption"])
        if haas_car.fuel < 20:
            state_features.extend(["lift-and-coast", "thermal management"])
        
        # Temperature-related (simulated from brake/engine)
        brake_temp = 600 + (haas_car.speed * 2)  # Simulated brake temp
        if brake_temp > 900:
            state_features.extend(["brake temperature", "thermal load", "thermal management"])
        if brake_temp > 950:
            state_features.extend(["brake bias", "lift-and-coast"])
        
        # Position/racing
        if haas_car.position > 1:
            state_features.extend(["overtaking probability", "acceleration", "push phase"])
        if haas_car.position < 4:
            state_features.extend(["defence", "DRS", "collision risk"])
        
        # ERS (simulated)
        ers_level = 100 - (haas_car.fuel * 0.5)  # Simulated ERS
        if ers_level < 50:
            state_features.extend(["ERS recharge", "ERS deployment"])
        
        # Calculate match scores for each decision
        best_match = None
        best_score = 0
        
        for decision in self.decisions:
            score = 0
            for keyword in decision["keywords"]:
                if any(kw in state_features for kw in [keyword.lower()]):
                    score += 1
            # Bonus for exact matches
            for feature in state_features:
                if feature in [kw.lower() for kw in decision["keywords"]]:
                    score += 2
            
            if score > best_score:
                best_score = score
                best_match = decision
        
        # If no good match, use a default based on current situation
        if not best_match or best_score < 2:
            if haas_car.tire_wear > 70:
                best_match = self.decisions[0]  # Pit for tyres
            elif haas_car.fuel < 25:
                best_match = self.decisions[3]  # Lift-and-coast
            elif haas_car.position > 3:
                best_match = self.decisions[5]  # ERS deployment
            else:
                best_match = self.decisions[4]  # Engine mode
        
        return best_match
    
    def get_current_decision(self, haas_car, all_cars, track):
        """Get current decision, updating periodically."""
        self.decision_update_counter += 1
        if self.decision_update_counter >= self.decision_update_interval or self.current_decision is None:
            self.current_decision = self.analyze_state(haas_car, all_cars, track)
            self.decision_update_counter = 0
        return self.current_decision
    
    def get_deviation_analysis(self, haas_car, ideal_decision):
        """Analyze how driver deviates from ideal decision."""
        if not haas_car or not ideal_decision:
            return None
        
        # Compare actual state vs ideal decision
        deviation_text = ""
        
        if "pit stop" in ideal_decision["decision"].lower():
            # Check if should have pitted
            if haas_car.tire_wear > 75 and not haas_car.in_pit:
                deviation_text = f"⚠️ Should pit now (Tire: {haas_car.tire_wear:.1f}%)"
            elif haas_car.in_pit:
                deviation_text = "✅ Following pit strategy"
            else:
                deviation_text = f"⏳ Monitoring tire wear ({haas_car.tire_wear:.1f}%)"
        
        elif "lift-and-coast" in ideal_decision["decision"].lower():
            if haas_car.fuel < 20:
                deviation_text = f"⚠️ Low fuel ({haas_car.fuel:.1f}%) - should lift-and-coast"
            else:
                deviation_text = f"✅ Fuel management OK ({haas_car.fuel:.1f}%)"
        
        elif "engine mode" in ideal_decision["decision"].lower():
            if haas_car.position > 3:
                deviation_text = f"⚠️ Position P{haas_car.position} - should push harder"
            else:
                deviation_text = f"✅ Position P{haas_car.position} - maintaining pace"
        
        elif "ERS" in ideal_decision["decision"].lower():
            ers_sim = 100 - (haas_car.fuel * 0.5)
            if ers_sim < 30:
                deviation_text = f"⚠️ Low ERS ({ers_sim:.0f}%) - should recharge"
            else:
                deviation_text = f"✅ ERS available ({ers_sim:.0f}%)"
        
        else:
            deviation_text = "📊 Analyzing driver performance..."
        
        return deviation_text

# ---------- Car ----------
class Car:
    def __init__(self, sim_world, id, x, y, color, team_name, initial_angle=0.0):
        # Telemetry-related properties
        self.fuel = 100.0          # percentage
        self.tire_wear = 0.0       # percentage
        self.tire_temp = 45.0      # °C
        self.brake_temp = 40.0     # °C
        self.engine_temp = 85.0    # °C
        self.ers = 100.0           # %
        self.downforce_level = 5
        self.drs_enabled = False

        # --- ADDED FOR TRAILS ---
        self.trail = deque(maxlen=40) # Stores the last 40 positions
        self.waypoints = None # We will set this from the simulation
        # --- END OF ADDED ---

        self.id, self.team_name, self.color = id, team_name, color
        self.width, self.length = 20, 36
        
        # ========== PyBox2D BODY CREATION ==========
        self.body = sim_world.CreateDynamicBody(
            position=(x / PPM, y / PPM),
            angle=initial_angle,  # FIXED: Set initial angle to face track direction
            linearDamping=0.8,   # Simulates friction and air resistance
            angularDamping=4.0, # Makes turning more stable
        )
        self.body.userData = self # Link the body back to the car object
        shape = polygonShape(box=(self.length / 2 / PPM, self.width / 2 / PPM))
        self.body.CreateFixture(shape=shape, density=1.0)
        # ==========================================
        
        # Public properties read from physics body
        self.x, self.y, self.angle, self.speed = x, y, math.degrees(initial_angle), 0

        self.lap, self.finished, self.position = 0, False, 1
        self.total_time, self.current_lap_time, self.best_lap, self.last_lap_time = 0.0, 0.0, None, None
        
        self.tire_compound = random.choice(['soft', 'medium', 'hard'])
        self.engine_mode = 'race'
        self.in_pit, self.pit_stops = False, 0
        self.waypoint_index = 0
        self._last_pass = None

    def get_lateral_velocity(self):
        """Returns the sideways velocity vector."""
        right_normal = self.body.GetWorldVector((0, 1))
        return right_normal.dot(self.body.linearVelocity) * right_normal

    def update_physics(self, action):
        """
        Apply forces and torques to this car's physics body based on control actions.
        Realistic and stable F1-style vehicle dynamics tuned for Box2D.
        """
        # ---------------------------------------------------
        # CONFIGURABLE PARAMETERS (tune these as needed)
        # ---------------------------------------------------
        grip = TIRE_COMPOUNDS[self.tire_compound]['grip']
        engine_power = ENGINE_MODES[self.engine_mode]['power']
        max_accel_force = ACCEL_FORCE * engine_power
        max_brake_force = BRAKE_FORCE
        max_turn_torque = TURN_TORQUE
        lateral_grip_factor = 12.0 * grip     # INCREASED for better track adhesion
        longitudinal_drag_coeff = 0.25        # 0.2–0.3 is realistic
        angular_vel_limit = 8.0               # REDUCED for more stable turning
        angular_vel_damp_factor = 0.85        # STRONGER damping for stability
        steer_speed_scale_min = 0.5           # stronger steering at low speed
        steer_speed_scale_max = 15.0          # weaker steering at high speed (increased range)
        throttle_smooth = 0.15                # SMOOTHER throttle response
        # ---------------------------------------------------

        # --- Smoothed throttle for stability ---
        throttle_cmd = clamp(action.get('throttle', 0.0), -1.0, 1.0)
        self.throttle_input = getattr(self, 'throttle_input', 0.0)
        self.throttle_input = lerp(self.throttle_input, throttle_cmd, throttle_smooth)

        steer_input = clamp(action.get('steer', 0.0), -1.0, 1.0)

        # --- Get orientation vectors ---
        forward_normal = self.body.GetWorldVector(localVector=(1, 0))
        right_normal   = self.body.GetWorldVector(localVector=(0, 1))
        vel = self.body.linearVelocity

        # ===================================================
        # 1️⃣  LATERAL FRICTION  (kill side slip)
        # ===================================================
        lateral_speed = right_normal.dot(vel)
        lateral_impulse = -right_normal * clamp(
            lateral_speed * self.body.mass,
            -self.body.mass * lateral_grip_factor,
            self.body.mass * lateral_grip_factor,
        )
        self.body.ApplyLinearImpulse(lateral_impulse, self.body.worldCenter, True)

        # ===================================================
        # 2️⃣  LONGITUDINAL DRAG (air resistance)
        # ===================================================
        forward_speed = forward_normal.dot(vel)
        drag_force = -forward_normal * forward_speed * abs(forward_speed) * longitudinal_drag_coeff
        self.body.ApplyForce(drag_force, self.body.worldCenter, True)

        # ===================================================
        # 3️⃣  ACCELERATION / BRAKING
        # ===================================================
        if self.throttle_input > 0.0:
            # accelerate
            accel_force = forward_normal * max_accel_force * self.throttle_input
            self.body.ApplyForce(accel_force, self.body.worldCenter, True)
        elif self.throttle_input < 0.0:
            # braking
            brake_force = forward_normal * max_brake_force * self.throttle_input
            self.body.ApplyForce(brake_force, self.body.worldCenter, True)

        # ===================================================
        # 4️⃣  STEERING TORQUE (speed-scaled)
        # ===================================================
        speed = max(self.body.linearVelocity.length, steer_speed_scale_min)
        speed_factor = clamp(speed, steer_speed_scale_min, steer_speed_scale_max)
        turn_strength = max_turn_torque * steer_input / speed_factor
        self.body.ApplyTorque(turn_strength, True)

        # ===================================================
        # 5️⃣  STABILIZATION (spin and velocity clamping)
        # ===================================================
        if abs(self.body.angularVelocity) > angular_vel_limit:
            self.body.angularVelocity *= angular_vel_damp_factor

        # --- optional tiny linear damping correction ---
        if vel.length > 0.001:
            self.body.linearDamping = 0.3 + 0.1 * (1.0 - grip)
        else:
            self.body.linearDamping = 1.0

    def apply_track_constraints(self, track):
        """Apply forces to keep car within track boundaries."""
        if not hasattr(self, 'x') or not hasattr(self, 'y'):
            return
        
        perpendicular_dist, closest_point, closest_idx = track.get_distance_from_track_center(self.x, self.y)
        max_off_track = track.track_width / 2 * 0.85  # Allow 85% of track width (some margin for turns)
        
        # If car is too far from centerline, apply correction force
        if abs(perpendicular_dist) > max_off_track:
            # Get normal vector
            normal = track.get_track_normal(closest_idx)
            
            # Calculate direction vector from car to closest point on track
            dx = closest_point[0] - self.x
            dy = closest_point[1] - self.y
            dist_to_closest = math.hypot(dx, dy)
            
            if dist_to_closest > 0.1:  # Avoid division by zero
                # Normalize direction to track center
                direction_to_center = (dx / dist_to_closest, dy / dist_to_closest)
            else:
                # If already at closest point, use normal
                # Determine which way to push based on perpendicular_dist sign
                if perpendicular_dist > 0:
                    # Car is on positive side (right), push left (negative normal)
                    direction_to_center = (-normal[0], -normal[1])
                else:
                    # Car is on negative side (left), push right (positive normal)
                    direction_to_center = normal
            
            # Calculate correction force (stronger the further off track)
            off_track_amount = abs(perpendicular_dist) - max_off_track
            correction_strength = min(off_track_amount * 8.0, 200.0)  # Increased correction force
            
            # Apply correction force toward track center
            correction_force = (
                direction_to_center[0] * correction_strength / PPM,
                direction_to_center[1] * correction_strength / PPM
            )
            self.body.ApplyForce(correction_force, self.body.worldCenter, True)
            
            # Also reduce speed if significantly off track
            if abs(perpendicular_dist) > max_off_track * 1.3:
                # Moderate braking if way off track
                forward_normal = self.body.GetWorldVector(localVector=(1, 0))
                brake_force = -forward_normal * self.body.linearVelocity.length * 1.5
                self.body.ApplyForce(brake_force, self.body.worldCenter, True)

        
    def check_pit_stop(self):
        """Simulated pit stop entry, stay, and exit."""
        # Start pit stop if fuel/tire thresholds crossed and not already in pit
        if not self.in_pit and (self.fuel < 15.0 or self.tire_wear > 80.0):
            # Drive toward pit lane
            self.target_pit = (random.uniform(1850, 2100), random.uniform(1520, 1580))
            self.in_pit = True
            self.pit_timer = 0.0
            self.pit_stops += 1

        # If in pit lane, simulate being stationary for a while
        if self.in_pit:
            self.pit_timer += 1 / FPS

            # During first 1s: move slowly into pit lane area
            if self.pit_timer < 1.0:
                tx, ty = self.target_pit
                dx, dy = tx - self.x, ty - self.y
                angle = math.atan2(dy, dx)
                self.body.linearVelocity = (math.cos(angle) * 2.0 / PPM, math.sin(angle) * 2.0 / PPM)

            # Stay still during service
            elif 1.0 <= self.pit_timer < 4.0:
                self.body.linearVelocity = (0, 0)

            # Exit pit after 4s
            else:
                self.in_pit = False
                self.target_pit = None
                self.fuel = 100.0
                self.tire_wear = 0.0
                self.tire_temp = 45.0
                self.brake_temp = 40.0
                self.engine_temp = 85.0
                self.ers = 100.0




    def sync_with_physics(self):
        """Updates car's state from its physics body."""
        # If finished, don't update position (stays at start line)
        if self.finished:
            self.speed = 0
            return
        
        pos = self.body.position
        self.x, self.y = pos.x * PPM, pos.y * PPM
        self.angle = math.degrees(self.body.angle)
        self.speed = self.body.linearVelocity.length * PPM

        # --- ADDED FOR TRAILS ---
        # Add to trail only if Haas and moving
        if self.team_name == "Haas" and self.speed > 1.0:
            self.trail.append((self.x, self.y))
        elif self.team_name == "Haas" and len(self.trail) > 0:
            # Clear trail if stopped
            self.trail.clear()
        # --- END OF ADDED ---

        # Simple telemetry simulation
        self.fuel = max(0.0, self.fuel - 0.01)                 # burns fuel slowly
        self.tire_wear = min(100.0, self.tire_wear + 0.005)    # tires wear over time
        self.tire_temp = min(130.0, self.tire_temp + abs(self.speed) * 0.002)
        self.brake_temp = min(1000.0, self.brake_temp + abs(self.speed) * 0.005)
        self.engine_temp = clamp(85.0 + abs(self.speed) * 0.02, 85.0, 130.0)
        self.ers = max(0.0, self.ers - 0.002)
        self.check_pit_stop()



    def draw(self, surf, cam_offset):
        # --- ADDED FOR TRAILS ---
        if self.team_name == "Haas" and self.waypoints:
            # 1. Draw "Ideal Path" (Green Trail)
            # Draw the next 40 waypoints from the car's current index
            if hasattr(self, 'waypoint_index'):
                for i in range(1, 40, 2): # skip every other point
                    idx = (self.waypoint_index + i) % len(self.waypoints)
                    wp_x, wp_y = self.waypoints[idx]
                    draw_x, draw_y = int(wp_x - cam_offset[0]), int(wp_y - cam_offset[1])
                    pygame.draw.circle(surf, GREEN, (draw_x, draw_y), 3)

            # 2. Draw "Actual Path" (Car-Color Trail)
            # Iterate backwards to draw fading trail
            for i, pos in enumerate(reversed(self.trail)):
                if i % 2 == 0: # skip points to make it "dotted"
                    draw_x, draw_y = int(pos[0] - cam_offset[0]), int(pos[1] - cam_offset[1])
                    
                    # Calculate fading alpha (transparency)
                    alpha = max(0, 255 - (i * (255 // len(self.trail))))
                    
                    # Create a temporary surface for transparency
                    trail_surf = pygame.Surface((10, 10), pygame.SRCALPHA)
                    trail_color = self.color + (alpha,) # Add alpha to color
                    pygame.draw.circle(trail_surf, trail_color, (5, 5), 4)
                    surf.blit(trail_surf, (draw_x - 5, draw_y - 5))
        # --- END OF ADDED ---

        car_surf = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        pygame.draw.rect(car_surf, self.color, (0, 0, self.length, self.width), border_radius=4)
        pygame.draw.rect(car_surf, (30, 30, 30), (self.length * 0.4, 4, self.length * 0.25, self.width - 8), border_radius=2)
        tire_color = TIRE_COMPOUNDS[self.tire_compound]['color']
        pygame.draw.circle(car_surf, tire_color, (self.length - 8, 4), 3)
        pygame.draw.circle(car_surf, tire_color, (self.length - 8, self.width - 4), 3)
        
        rotated = pygame.transform.rotate(car_surf, -self.angle)
        rect = rotated.get_rect(center=(self.x - cam_offset[0], self.y - cam_offset[1]))
        surf.blit(rotated, rect.topleft)    
    

# # ---------- LLM Agent Controller ----------
# class LLMAgentController:
#     """LLM-powered agent that makes intelligent racing decisions for each car."""
#     def __init__(self, car, waypoints, track, agent_id, all_cars=None):
#         self.car = car
#         self.waypoints = waypoints
#         self.track = track
#         self.agent_id = agent_id
#         self.all_cars = all_cars  # Reference to all cars for collision detection and competitive behavior
#         self.frame_count = 0
#         self.last_decision = {'throttle': 1.0, 'steer': 0.0}
        
#         # Initialize Groq LLM client if available
#         self.use_llm = False
#         if LLM_AVAILABLE and USE_LLM:
#             api_key = os.getenv('GROQ_API_KEY')
#             if api_key:
#                 try:
#                     self.llm_client = Groq(api_key=api_key)
#                     self.use_llm = True
#                 except Exception as e:
#                     print(f"Warning: Failed to initialize Groq LLM client for Agent {agent_id}: {e}")
#                     self.llm_client = None
#             else:
#                 print(f"Warning: GROQ_API_KEY not found. Agent {agent_id} will use fallback AI.")
#                 print("Get your API key from: https://console.groq.com/")
#                 self.llm_client = None
#         else:
#             self.llm_client = None
        
#         # Fallback to traditional AI if LLM not available
#         if not self.llm_client:
#             self.fallback_ai = AIController(car, waypoints)
    
#     def _get_car_state(self):
#         """Get comprehensive car state including collision detection and competitive info."""
#         perpendicular_dist, closest_point, closest_idx = self.track.get_distance_from_track_center(self.car.x, self.car.y)
#         max_off_track = self.track.track_width / 2 * 0.85
#         distance_from_center = abs(perpendicular_dist)
        
#         # Get upcoming waypoints
#         look_ahead_points = []
#         for i in range(5, 50, 5):
#             idx = (closest_idx + i) % len(self.waypoints)
#             look_ahead_points.append(self.waypoints[idx])
        
#         # Calculate upcoming corner sharpness (separate immediate vs upcoming)
#         max_angle_change = 0.0
#         immediate_angle_change = 0.0  # Next 3 waypoints (immediate corner)
#         if len(look_ahead_points) > 1:
#             prev_angle = math.degrees(math.atan2(look_ahead_points[0][1] - self.car.y, 
#                                                   look_ahead_points[0][0] - self.car.x))
#             for i, wp in enumerate(look_ahead_points[1:], 1):
#                 angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
#                 angle_change = abs((angle - prev_angle + 540) % 360 - 180)
#                 max_angle_change = max(max_angle_change, angle_change)
#                 if i <= 3:  # Immediate corner (first 15 waypoints)
#                     immediate_angle_change = max(immediate_angle_change, angle_change)
#                 prev_angle = angle
        
#         # Get desired angle
#         if look_ahead_points:
#             target_wp = look_ahead_points[min(2, len(look_ahead_points)-1)]
#             desired_angle = math.degrees(math.atan2(target_wp[1] - self.car.y, target_wp[0] - self.car.x))
#             angle_diff = (desired_angle - self.car.angle + 540) % 360 - 180
#         else:
#             angle_diff = 0
        
#         # COLLISION DETECTION - Check for nearby cars
#         collision_threats = []
#         nearest_car_ahead = None
#         nearest_car_behind = None
#         min_distance_ahead = float('inf')
#         min_distance_behind = float('inf')
        
#         if self.all_cars:
#             for other_car in self.all_cars:
#                 if other_car != self.car:
#                     # Calculate distance
#                     dx = other_car.x - self.car.x
#                     dy = other_car.y - self.car.y
#                     distance = math.hypot(dx, dy)
                    
#                     # Determine if ahead or behind based on waypoint progress
#                     waypoint_diff = other_car.waypoint_index - self.car.waypoint_index
#                     # Handle wrap-around
#                     if abs(waypoint_diff) > len(self.waypoints) / 2:
#                         waypoint_diff = waypoint_diff - len(self.waypoints) if waypoint_diff > 0 else waypoint_diff + len(self.waypoints)
                    
#                     is_ahead = waypoint_diff > 0 or (waypoint_diff == 0 and other_car.lap > self.car.lap)
                    
#                     # Check for collision threat (within 80 pixels = ~4 meters)
#                     if distance < 80:
#                         collision_threats.append({
#                             'id': other_car.id,
#                             'team': other_car.team_name,
#                             'distance': distance,
#                             'is_ahead': is_ahead,
#                             'relative_angle': math.degrees(math.atan2(dy, dx)),
#                             'speed': other_car.speed
#                         })
                    
#                     # Track nearest cars for competitive behavior
#                     if is_ahead and distance < min_distance_ahead:
#                         min_distance_ahead = distance
#                         nearest_car_ahead = {
#                             'id': other_car.id,
#                             'team': other_car.team_name,
#                             'distance': distance,
#                             'position': other_car.position,
#                             'speed': other_car.speed,
#                             'lap': other_car.lap
#                         }
#                     elif not is_ahead and distance < min_distance_behind:
#                         min_distance_behind = distance
#                         nearest_car_behind = {
#                             'id': other_car.id,
#                             'team': other_car.team_name,
#                             'distance': distance,
#                             'position': other_car.position,
#                             'speed': other_car.speed,
#                             'lap': other_car.lap
#                         }
        
#         # Detect straight section after corner (for aggressive acceleration)
#         is_exiting_corner = False
#         straight_ahead = False
#         if len(look_ahead_points) > 6:
#             # Check if angle changes decrease (corner is ending, straight ahead)
#             recent_angles = []
#             for i in range(min(5, len(look_ahead_points))):
#                 wp = look_ahead_points[i]
#                 angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
#                 recent_angles.append(angle)
            
#             later_angles = []
#             for i in range(min(5, len(look_ahead_points)-5), min(10, len(look_ahead_points))):
#                 wp = look_ahead_points[i]
#                 angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
#                 later_angles.append(angle)
            
#             if len(recent_angles) > 1 and len(later_angles) > 1:
#                 # Calculate angle variations
#                 recent_variation = sum(abs((recent_angles[i] - recent_angles[i-1] + 540) % 360 - 180) 
#                                      for i in range(1, len(recent_angles))) / (len(recent_angles) - 1) if len(recent_angles) > 1 else 0
#                 later_variation = sum(abs((later_angles[i] - later_angles[i-1] + 540) % 360 - 180) 
#                                     for i in range(1, len(later_angles))) / (len(later_angles) - 1) if len(later_angles) > 1 else 0
                
#                 if later_variation < recent_variation * 0.6 and recent_variation > 15:
#                     is_exiting_corner = True
#                 if later_variation < 8:  # Very straight
#                     straight_ahead = True
        
#         # Competitive indicators
#         is_behind = self.car.position > 1
#         gap_to_leader = self.car.position - 1
#         can_overtake = nearest_car_ahead is not None and nearest_car_ahead['distance'] < 120 and nearest_car_ahead['speed'] < self.car.speed * 1.15
#         under_threat = nearest_car_behind is not None and nearest_car_behind['distance'] < 100 and nearest_car_behind['speed'] > self.car.speed * 0.9
        
#         return {
#             'speed': self.car.speed,
#             'position': self.car.position,
#             'lap': self.car.lap,
#             'fuel': self.car.fuel,
#             'tire_wear': self.car.tire_wear,
#             'distance_from_track_center': distance_from_center,
#             'max_off_track': max_off_track,
#             'off_track_percentage': (distance_from_center / max_off_track * 100) if max_off_track > 0 else 0,
#             'upcoming_corner_sharpness': max_angle_change,
#             'immediate_corner_sharpness': immediate_angle_change,  # NEW: immediate corner detection
#             'angle_to_next_waypoint': angle_diff,
#             'current_angle': self.car.angle,
#             'desired_angle': desired_angle if look_ahead_points else self.car.angle,
#             'is_off_track': distance_from_center > max_off_track,
#             'is_critically_off_track': distance_from_center > max_off_track * 1.3,
#             'is_exiting_corner': is_exiting_corner,  # NEW: detecting when exiting corner
#             'straight_ahead': straight_ahead,  # NEW: detecting straight sections
#             # Collision detection
#             'collision_threats': collision_threats,
#             'has_collision_threat': len(collision_threats) > 0,
#             'nearest_car_ahead': nearest_car_ahead,
#             'nearest_car_behind': nearest_car_behind,
#             # Competitive behavior
#             'is_behind': is_behind,
#             'gap_to_leader': gap_to_leader,
#             'can_overtake': can_overtake,
#             'under_threat': under_threat
#         }
    
#     def _create_llm_prompt(self, state):
#         """Create a comprehensive prompt focusing on smooth cornering, collision avoidance, and competitive racing."""
        
#         # Format collision threats
#         collision_str = ""
#         if state['has_collision_threat']:
#             for threat in state['collision_threats']:
#                 direction = "ahead" if threat['is_ahead'] else "behind"
#                 collision_str += f"\n  - {threat['id']} ({threat['team']}): {threat['distance']:.1f} pixels {direction}, Speed {threat['speed']:.1f} kph"
#         else:
#             collision_str = "  - None (clear path)"
        
#         # Format nearest cars
#         ahead_str = ""
#         if state['nearest_car_ahead']:
#             c = state['nearest_car_ahead']
#             ahead_str = f"\n- NEAREST AHEAD: {c['id']} ({c['team']}) - {c['distance']:.1f} pixels, Speed {c['speed']:.1f} kph, Position P{c['position']}"
        
#         behind_str = ""
#         if state['nearest_car_behind']:
#             c = state['nearest_car_behind']
#             behind_str = f"\n- NEAREST BEHIND: {c['id']} ({c['team']}) - {c['distance']:.1f} pixels, Speed {c['speed']:.1f} kph, Position P{c['position']}"
        
#         prompt = f"""You are an elite F1 driver controlling {self.car.id} ({self.car.team_name}). Your goal is to WIN with SMOOTH, PRECISE driving.

# ═══════════════════════════════════════════════════════════════════════════
# RACE STATUS
# ═══════════════════════════════════════════════════════════════════════════
# Position: P{state['position']}/{NUM_AI} | Lap: {state['lap']}/{LAPS_TO_FINISH} | Speed: {state['speed']:.1f} kph
# Fuel: {state['fuel']:.1f}% | Tire Wear: {state['tire_wear']:.1f}%
# {'⚠️ YOU ARE BEHIND - ACCELERATE TO CATCH UP!' if state['is_behind'] else '✅ You are leading or in good position'}

# ═══════════════════════════════════════════════════════════════════════════
# TRACK POSITION & CORNERS
# ═══════════════════════════════════════════════════════════════════════════
# Distance from Center: {state['distance_from_track_center']:.1f} pixels (max {state['max_off_track']:.1f})
# Status: {'🔴 CRITICALLY OFF TRACK - RETURN NOW!' if state['is_critically_off_track'] else '⚠️ OFF TRACK - CORRECT!' if state['is_off_track'] else '✅ ON TRACK'}

# IMMEDIATE CORNER (next 15 waypoints - ACT NOW):
# - Sharpness: {state['immediate_corner_sharpness']:.1f} degrees
# - Type: {'🔴 VERY SHARP (>45°) - BRAKE HARD NOW (0.2-0.4 throttle)' if state['immediate_corner_sharpness'] > 45 else '⚠️ SHARP (30-45°) - REDUCE SPEED (0.4-0.6 throttle)' if state['immediate_corner_sharpness'] > 30 else '🟡 MEDIUM (15-30°) - MODERATE (0.6-0.8 throttle)' if state['immediate_corner_sharpness'] > 15 else '✅ STRAIGHT - FULL THROTTLE'}

# UPCOMING CORNER (next 50 waypoints - PLAN AHEAD):
# - Max Sharpness: {state['upcoming_corner_sharpness']:.1f} degrees
# - Angle to Waypoint: {state['angle_to_next_waypoint']:.1f} degrees

# ACCELERATION OPPORTUNITIES:
# - Exiting Corner: {'✅ YES - ACCELERATE NOW!' if state.get('is_exiting_corner', False) else '❌ NO'}
# - Straight Ahead: {'✅ YES - FULL THROTTLE!' if state.get('straight_ahead', False) else '❌ NO'}

# ═══════════════════════════════════════════════════════════════════════════
# COLLISION DETECTION
# ═══════════════════════════════════════════════════════════════════════════
# Cars Nearby (collision risk):
# {collision_str}
# {'⚠️ COLLISION RISK - ADJUST SPEED AND POSITION!' if state['has_collision_threat'] else '✅ Clear path'}

# Competitor Positions:
# {ahead_str}{behind_str}

# ═══════════════════════════════════════════════════════════════════════════
# STRATEGIC SITUATION
# ═══════════════════════════════════════════════════════════════════════════
# - Can Overtake: {'✅ YES - Car ahead is close and slower' if state['can_overtake'] else '❌ NO'}
# - Under Threat: {'⚠️ YES - Car behind is catching up' if state['under_threat'] else '✅ NO'}
# - Gap to Leader: {state['gap_to_leader']} positions

# ═══════════════════════════════════════════════════════════════════════════
# YOUR DECISION - PRIORITY ORDER
# ═══════════════════════════════════════════════════════════════════════════

# 1. 🔴 AVOID COLLISIONS (HIGHEST PRIORITY)
#    - If collision_threats exist, REDUCE throttle (-0.3 to -0.5) and steer away
#    - Maintain safe distance (at least 50 pixels from other cars)

# 2. 🔴 STAY ON TRACK
#    - If off-track > 70%: BRAKE HARD (-0.7 to -0.9) and steer aggressively toward centerline
#    - If off-track 50-70%: Moderate brake (-0.4 to -0.6) and correct steering

# 3. 🔴 SMOOTH CORNERING (CRITICAL FOR STABILITY)
#    - IMMEDIATE corner > 45°: BRAKE EARLY (throttle 0.2-0.4) BEFORE entering corner
#    - IMMEDIATE corner 30-45°: Reduce speed (throttle 0.4-0.6) BEFORE corner
#    - IMMEDIATE corner 15-30°: Moderate speed (throttle 0.6-0.8)
#    - IMMEDIATE corner < 15°: Near full throttle (0.85-1.0)
#    - STEERING: Match angle_diff smoothly - avoid sudden jerky movements
#    - For smooth turns: Use gradual steering (0.3-0.7) not full lock (1.0) unless very sharp

# 4. 🏁 COMPETITIVE BEHAVIOR
#    - If behind (position > 1): Use FULL THROTTLE (1.0) on straights to catch up
#    - If can_overtake: Full throttle + precise steering to pass safely
#    - If under_threat: Maintain speed and defend position

# 5. 🟢 STRAIGHTS & ACCELERATION OPPORTUNITIES
#    - ALWAYS full throttle (1.0) on straights - accelerate whenever possible!
#    - When exiting corner: IMMEDIATELY go to full throttle (1.0) to maximize speed
#    - When straight_ahead detected: FULL THROTTLE (1.0)
#    - Small angle difference (<10°): FULL THROTTLE (1.0)
#    - Default assumption: ACCELERATE unless there's a reason to brake

# STEERING GUIDELINES (for SMOOTH, NON-WOBBLY turns):
# - Angle diff > 45°: Strong steering (0.6-0.9) - but SMOOTH, not jerky
# - Angle diff 25-45°: Moderate steering (0.4-0.7) - GRADUAL
# - Angle diff 10-25°: Gentle steering (0.2-0.5) - SMOOTH
# - Angle diff < 10°: Minimal steering (0.0-0.3)
# - AVOID: Sudden changes, full lock (1.0) unless absolutely necessary
# - PREFER: Gradual, smooth steering adjustments

# THROTTLE GUIDELINES (ACCELERATE AGGRESSIVELY):
# - Very Sharp Immediate Corner (>45°): 0.2-0.4 (brake hard BEFORE corner only)
# - Sharp Immediate Corner (30-45°): 0.4-0.6 (brake moderately BEFORE corner only)
# - Medium Immediate Corner (15-30°): 0.6-0.8
# - Exiting Corner: IMMEDIATELY 1.0 (full throttle to accelerate out)
# - Straight Section: ALWAYS 1.0 (full throttle)
# - Gentle Turn (<15°): 0.95-1.0 (near full throttle)
# - Small Angle (<8°): 1.0 (full throttle)
# - Collision threat: -0.3 to -0.5 (brake to avoid)
# - Off-track: -0.5 to -0.9 (brake to return)
# - Behind others: 1.0 (FULL throttle on straights to catch up)
# - DEFAULT: Use 1.0 (full throttle) unless there's a corner or obstacle

# Respond with ONLY valid JSON (no markdown):
# {{
#     "throttle": <float -1.0 to 1.0>,
#     "steer": <float -1.0 to 1.0>,
#     "reasoning": "<brief explanation focusing on smooth cornering and collision avoidance>"
# }}"""
#         return prompt
    
#     def _parse_llm_response(self, response_text):
#         """Parse LLM response to extract throttle and steering values."""
#         try:
#             # Try to extract JSON from response
#             response_text = response_text.strip()
#             if response_text.startswith('```json'):
#                 response_text = response_text[7:]
#             if response_text.startswith('```'):
#                 response_text = response_text[3:]
#             if response_text.endswith('```'):
#                 response_text = response_text[:-3]
#             response_text = response_text.strip()
            
#             decision = json.loads(response_text)
#             throttle = clamp(float(decision.get('throttle', 0.0)), -1.0, 1.0)
#             steer = clamp(float(decision.get('steer', 0.0)), -1.0, 1.0)
            
#             return {'throttle': throttle, 'steer': steer}
#         except (json.JSONDecodeError, ValueError, KeyError) as e:
#             print(f"Error parsing LLM response for {self.car.id}: {e}")
#             print(f"Response was: {response_text[:200]}")
#             return self.last_decision  # Use last known good decision
    
#     def step(self, track=None):
#         """Get decision from LLM or fallback AI."""
#         self.frame_count += 1
        
#         # Use LLM every N frames, otherwise use last decision
#         if self.use_llm and self.llm_client and self.frame_count % LLM_DECISION_INTERVAL == 0:
#             try:
#                 state = self._get_car_state()
#                 prompt = self._create_llm_prompt(state)
                
#                 # Groq API call (same structure as OpenAI)
#                 response = self.llm_client.chat.completions.create(
#                     model=LLM_MODEL,
#                     messages=[
#                         {"role": "system", "content": "You are an expert F1 racing AI. Provide decisions in JSON format only."},
#                         {"role": "user", "content": prompt}
#                     ],
#                     temperature=LLM_TEMPERATURE,
#                     max_tokens=200
#                 )
                
#                 decision_text = response.choices[0].message.content
#                 decision = self._parse_llm_response(decision_text)
#                 self.last_decision = decision
                
#                 # LOG LLM DECISION (both to file and console)
#                 llm_logger.info(f"[{self.car.id}] 🤖 LLM Decision - Throttle: {decision['throttle']:.2f}, Steer: {decision['steer']:.2f}, "
#                                f"Speed: {state['speed']:.1f} kph, Position: P{state['position']}, "
#                                f"Immediate Corner: {state['immediate_corner_sharpness']:.1f}°, "
#                                f"Collision Threats: {len(state['collision_threats'])}, "
#                                f"Straight Ahead: {state.get('straight_ahead', False)}, "
#                                f"Exiting Corner: {state.get('is_exiting_corner', False)}, "
#                                f"Reasoning: {decision.get('reasoning', 'N/A')[:100]}")
#                 print(f"[{self.car.id}] 🤖 LLM Decision: Throttle={decision['throttle']:.2f}, Steer={decision['steer']:.2f}, "
#                       f"Corner={state['immediate_corner_sharpness']:.1f}°, Straight={state.get('straight_ahead', False)}")
                
#                 return decision
#             except Exception as e:
#                 print(f"[{self.car.id}] ❌ LLM error: {e}. Using fallback AI.")
#                 llm_logger.error(f"[{self.car.id}] LLM error: {e}")
#                 # Fall through to fallback
#         elif self.use_llm and self.llm_client:
#             # Return cached decision if not time for new LLM call
#             # But improve cached decision with fallback AI logic for better cornering
#             state = self._get_car_state()
            
#             # If immediate corner is sharp, adjust cached decision
#             if state['immediate_corner_sharpness'] > 45:
#                 # Very sharp corner - override with aggressive braking
#                 adjusted_decision = {'throttle': -0.5 if self.car.speed > 40 else 0.3, 
#                                     'steer': self.last_decision['steer']}
#                 return adjusted_decision
#             elif state['immediate_corner_sharpness'] > 30:
#                 # Sharp corner - reduce throttle
#                 adjusted_decision = {'throttle': min(self.last_decision['throttle'], 0.5),
#                                     'steer': self.last_decision['steer']}
#                 return adjusted_decision
#             elif state.get('straight_ahead', False) or state.get('is_exiting_corner', False):
#                 # Straight section or exiting corner - maximize throttle
#                 adjusted_decision = {'throttle': 1.0,
#                                     'steer': self.last_decision['steer']}
#                 return adjusted_decision
#             elif state['immediate_corner_sharpness'] < 10:
#                 # Very gentle turn - full throttle
#                 adjusted_decision = {'throttle': 1.0,
#                                     'steer': self.last_decision['steer']}
#                 return adjusted_decision
            
#             return self.last_decision
        
#         # Fallback to traditional AI
#         if hasattr(self, 'fallback_ai'):
#             decision = self.fallback_ai.step(track)
#             # Log fallback decisions occasionally
#             if self.frame_count % 60 == 0:  # Log every 60 frames
#                 print(f"[{self.car.id}] 🔄 Using Fallback AI (LLM not available)")
#             return decision
#         else:
#             return self.last_decision


# ---------- Haas Driver Deviation Explainer (LLM for explainability only) ----------
class HaasDriverDeviationExplainer:
    """LLM-powered explainer that analyzes Haas car's decisions vs ideal. Does NOT control the car."""
    def __init__(self, haas_car, haas_controller, waypoints, track, all_cars=None):
        self.car = haas_car
        self.controller = haas_controller  # AIController for Haas
        self.waypoints = waypoints
        self.track = track
        self.all_cars = all_cars
        self.frame_count = 0
        self.last_strategy = "Analyzing driver decisions..."
        self.llm_client = None
        self.last_actual_decision = {'throttle': 0.0, 'steer': 0.0}
        self.decision_history = []  # Store recent decisions for trajectory analysis
        # Track LLM calls per lap (limit to 2 per lap to avoid API limits)
        self.current_lap = 0
        self.llm_calls_this_lap = 0
        self.last_llm_call_waypoint = -1  # Track where we last called LLM
        
        # Initialize Groq LLM client if available
        if LLM_AVAILABLE and USE_LLM:
            api_key = os.getenv('GROQ_API_KEY')
            if api_key:
                try:
                    self.llm_client = Groq(api_key=api_key)
                    print("Haas Driver Deviation Explainer: LLM client initialized")
                except Exception as e:
                    print(f"Warning: Failed to initialize Groq LLM client for Haas Driver Deviation Explainer: {e}")
                    self.llm_client = None
            else:
                print("Warning: GROQ_API_KEY not found. Haas Driver Deviation Explainer will use static analysis.")
                self.llm_client = None
    
    def _get_haas_state(self):
        """Get comprehensive state for Haas car."""
        perpendicular_dist, closest_point, closest_idx = self.track.get_distance_from_track_center(self.car.x, self.car.y)
        max_off_track = self.track.track_width / 2 * 0.85
        distance_from_center = abs(perpendicular_dist)
        
        # Get upcoming waypoints
        look_ahead_points = []
        for i in range(5, 50, 5):
            idx = (closest_idx + i) % len(self.waypoints)
            look_ahead_points.append(self.waypoints[idx])
        
        # Calculate corner sharpness
        max_angle_change = 0.0
        immediate_angle_change = 0.0
        if len(look_ahead_points) > 1:
            prev_angle = math.degrees(math.atan2(look_ahead_points[0][1] - self.car.y, 
                                                  look_ahead_points[0][0] - self.car.x))
            for i, wp in enumerate(look_ahead_points[1:], 1):
                angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
                angle_change = abs((angle - prev_angle + 540) % 360 - 180)
                max_angle_change = max(max_angle_change, angle_change)
                if i <= 3:
                    immediate_angle_change = max(immediate_angle_change, angle_change)
                prev_angle = angle
        
        # Get competitors
        nearest_car_ahead = None
        nearest_car_behind = None
        min_distance_ahead = float('inf')
        min_distance_behind = float('inf')
        
        if self.all_cars:
            for other_car in self.all_cars:
                if other_car != self.car:
                    dx = other_car.x - self.car.x
                    dy = other_car.y - self.car.y
                    distance = math.hypot(dx, dy)
                    
                    waypoint_diff = other_car.waypoint_index - self.car.waypoint_index
                    if abs(waypoint_diff) > len(self.waypoints) / 2:
                        waypoint_diff = waypoint_diff - len(self.waypoints) if waypoint_diff > 0 else waypoint_diff + len(self.waypoints)
                    
                    is_ahead = waypoint_diff > 0 or (waypoint_diff == 0 and other_car.lap > self.car.lap)
                    
                    if is_ahead and distance < min_distance_ahead:
                        min_distance_ahead = distance
                        nearest_car_ahead = {
                            'id': other_car.id,
                            'team': other_car.team_name,
                            'distance': distance,
                            'speed': other_car.speed * 3.6,
                            'position': other_car.position
                        }
                    elif not is_ahead and distance < min_distance_behind:
                        min_distance_behind = distance
                        nearest_car_behind = {
                            'id': other_car.id,
                            'team': other_car.team_name,
                            'distance': distance,
                            'speed': other_car.speed * 3.6,
                            'position': other_car.position
                        }
        
        return {
            'speed': self.car.speed * 3.6,
            'position': self.car.position,
            'lap': self.car.lap,
            'fuel': self.car.fuel,
            'tire_wear': self.car.tire_wear,
            'distance_from_track_center': distance_from_center,
            'immediate_corner_sharpness': immediate_angle_change,
            'upcoming_corner_sharpness': max_angle_change,
            'nearest_car_ahead': nearest_car_ahead,
            'nearest_car_behind': nearest_car_behind,
            'is_off_track': distance_from_center > max_off_track,
        }
    
    def _calculate_ideal_decision(self, state):
        """Calculate what the ideal decision should be based on track state."""
        immediate_corner = state['immediate_corner_sharpness']
        upcoming_corner = state['upcoming_corner_sharpness']
        speed = state['speed']
        is_off_track = state['is_off_track']
        
        # Ideal throttle decision
        if is_off_track:
            ideal_throttle = 0.3  # Slow down to return to track
        elif immediate_corner > 45:
            ideal_throttle = -0.5 if speed > 50 else 0.2  # Brake hard for sharp corner
        elif immediate_corner > 30:
            ideal_throttle = -0.3 if speed > 60 else 0.4  # Moderate braking
        elif immediate_corner > 15:
            ideal_throttle = 0.6  # Moderate speed
        elif upcoming_corner > 30:
            ideal_throttle = 0.7  # Prepare for corner
        else:
            ideal_throttle = 1.0  # Full throttle on straight
        
        # Ideal steering - aim for smooth racing line
        perpendicular_dist, closest_point, closest_idx = self.track.get_distance_from_track_center(self.car.x, self.car.y)
        look_ahead_idx = (closest_idx + 20) % len(self.waypoints)
        target_x, target_y = self.waypoints[look_ahead_idx]
        desired_angle = math.degrees(math.atan2(target_y - self.car.y, target_x - self.car.x))
        current_angle = self.car.angle
        angle_diff = (desired_angle - current_angle + 540) % 360 - 180
        ideal_steer = clamp(angle_diff / 25.0, -1.0, 1.0)
        
        return {'throttle': ideal_throttle, 'steer': ideal_steer}
    
    def _calculate_deltas(self, actual_decision, ideal_decision, state):
        """Calculate time and tire deltas between actual and ideal decisions."""
        # Time delta: difference in throttle affects speed, which affects lap time
        throttle_diff = abs(actual_decision['throttle'] - ideal_decision['throttle'])
        # If actual throttle is lower than ideal, we're slower (positive delta)
        if actual_decision['throttle'] < ideal_decision['throttle']:
            time_delta = throttle_diff * 0.15  # Rough estimate: 0.15s per 1.0 throttle difference
        else:
            time_delta = -throttle_diff * 0.1  # Gaining time (negative)
        
        # Tire delta: aggressive steering and braking increases wear
        steer_diff = abs(actual_decision['steer'] - ideal_decision['steer'])
        brake_penalty = 0.0
        if actual_decision['throttle'] < 0:  # Braking
            brake_penalty = abs(actual_decision['throttle']) * 0.1
        tire_delta = (steer_diff * 0.05 + brake_penalty) * 0.5  # Wear increase percentage
        
        # Risk level
        risk_level = "low"
        if state['is_off_track'] or abs(actual_decision['steer']) > 0.8:
            risk_level = "high"
        elif abs(actual_decision['steer']) > 0.5 or actual_decision['throttle'] < -0.3:
            risk_level = "medium"
        
        return time_delta, tire_delta, risk_level
    
    def update_strategy(self):
        """Track actual decisions and update deviation explanation. Calls LLM only 2 times per lap."""
        self.frame_count += 1
        
        # Check if lap has changed - reset LLM call counter
        if self.car.lap != self.current_lap:
            self.current_lap = self.car.lap
            self.llm_calls_this_lap = 0
            self.last_llm_call_waypoint = -1
        
        # Get current state
        state = self._get_haas_state()
        
        # Calculate ideal decision
        ideal_decision = self._calculate_ideal_decision(state)
        
        # Use stored actual decision (updated from controller)
        actual_decision = self.last_actual_decision
        
        # Calculate deltas
        time_delta, tire_delta, risk_level = self._calculate_deltas(actual_decision, ideal_decision, state)
        
        # Format decision descriptions
        throttle_desc = f"Throttle: {actual_decision['throttle']:.2f} ({'brake' if actual_decision['throttle'] < 0 else 'accelerate'})"
        steer_desc = f"Steer: {actual_decision['steer']:.2f} ({'left' if actual_decision['steer'] < 0 else 'right'})"
        driver_action_desc = f"{throttle_desc}, {steer_desc}"
        
        ideal_throttle_desc = f"Throttle: {ideal_decision['throttle']:.2f} ({'brake' if ideal_decision['throttle'] < 0 else 'accelerate'})"
        ideal_steer_desc = f"Steer: {ideal_decision['steer']:.2f} ({'left' if ideal_decision['steer'] < 0 else 'right'})"
        ideal_action_desc = f"{ideal_throttle_desc}, {ideal_steer_desc}"
        
        # Determine if we should call LLM (only 2 times per lap)
        should_call_llm = False
        if self.llm_client and self.llm_calls_this_lap < 2:
            # Get waypoint progress through current lap
            waypoint_progress = self.car.waypoint_index / len(self.waypoints) if hasattr(self.car, 'waypoint_index') else 0
            
            # Call LLM at 25% and 75% of the lap (distributed evenly)
            target_progress_1 = 0.25
            target_progress_2 = 0.75
            
            # Check if we've passed the target waypoint for the next LLM call
            if self.llm_calls_this_lap == 0:
                # First call at 25% of lap
                if waypoint_progress >= target_progress_1 and self.last_llm_call_waypoint < target_progress_1:
                    should_call_llm = True
            elif self.llm_calls_this_lap == 1:
                # Second call at 75% of lap
                if waypoint_progress >= target_progress_2 and self.last_llm_call_waypoint < target_progress_2:
                    should_call_llm = True
        
        # Use LLM for deviation explanation (only 2 times per lap)
        if should_call_llm:
            try:
                prompt = self._create_strategy_prompt(state, actual_decision, ideal_decision, time_delta, tire_delta, risk_level, driver_action_desc, ideal_action_desc)
                
                response = self.llm_client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "You are an F1 driver deviation explainer. Analyze how the driver's actions differ from ideal and explain the impact."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=LLM_TEMPERATURE,
                    max_tokens=150
                )
                
                strategy_text = response.choices[0].message.content
                self.last_strategy = strategy_text[:200]  # Limit length
                self.llm_calls_this_lap += 1
                waypoint_progress = self.car.waypoint_index / len(self.waypoints) if hasattr(self.car, 'waypoint_index') else 0
                self.last_llm_call_waypoint = waypoint_progress
            except Exception as e:
                print(f"Driver Deviation Explainer LLM error: {e}")
                # Fall back to static explanation
                if abs(time_delta) > 0.1:
                    self.last_strategy = f"Driver {'slower' if time_delta > 0 else 'faster'} than ideal by {abs(time_delta):.2f}s"
                else:
                    self.last_strategy = "Driver following ideal racing line."
        else:
            # Static explanation (updated every frame with current deltas)
            if abs(time_delta) > 0.1:
                self.last_strategy = f"Driver {'slower' if time_delta > 0 else 'faster'} than ideal by {abs(time_delta):.2f}s"
            else:
                self.last_strategy = "Driver following ideal racing line."
    
    def _create_strategy_prompt(self, state, actual_decision, ideal_decision, time_delta, tire_delta, risk_level, driver_action_desc, ideal_action_desc):
        """Create prompt for deviation explanation."""
        ahead_str = ""
        if state['nearest_car_ahead']:
            c = state['nearest_car_ahead']
            ahead_str = f"\n- Car ahead: {c['team']} at {c['distance']:.0f}m"
        
        behind_str = ""
        if state['nearest_car_behind']:
            c = state['nearest_car_behind']
            behind_str = f"\n- Car behind: {c['team']} at {c['distance']:.0f}m"
        
        return f"""You are an F1 driver deviation explainer for Haas.

Analyze how the DRIVER'S actual action differs from the IDEAL action and explain the impact.

Current state:
- Position: P{state['position']}/{len(self.all_cars) if self.all_cars else 7}
- Speed: {state['speed']:.0f} kph
- Fuel: {state['fuel']:.1f}%
- Tire wear: {state['tire_wear']:.1f}%
- Immediate corner: {state['immediate_corner_sharpness']:.1f}°
- Upcoming corner: {state['upcoming_corner_sharpness']:.1f}°{ahead_str}{behind_str}
- Off track: {state['is_off_track']}

Driver's actual decision:
- {driver_action_desc}

Ideal decision (optimal racing line):
- {ideal_action_desc}

Impact metrics:
- Time delta: {time_delta:+.2f} s (positive = driver slower than ideal)
- Tire delta: {tire_delta:+.1f}% (positive = more wear than ideal)
- Risk level: {risk_level}

Output requirements:
- 1 short sentence, maximum 140 characters.
- Do NOT repeat exact numbers.
- Focus ONLY on:
  1) what the driver did differently from ideal
  2) whether it mainly cost/gained time, tyre, or risk.

Example style:
- "Braked earlier than ideal into T4, losing some exit speed but keeping tyre wear under control."
"""



# ---------- LLM Agent Controller (DEPRECATED - kept for reference) ----------
class LLMAgentController:
    """LLM-powered agent that makes intelligent racing decisions for each car."""
    def __init__(self, car, waypoints, track, agent_id, all_cars=None):
        self.car = car
        self.waypoints = waypoints
        self.track = track
        self.agent_id = agent_id
        self.all_cars = all_cars  # Reference to all cars for collision detection and competitive behavior
        self.frame_count = 0
        self.last_decision = {'throttle': 1.0, 'steer': 0.0}

        # --- ADDED ---
        self.last_reasoning = "Waiting for first LLM decision..."
        # --- END OF ADDED ---
        
        # Initialize Groq LLM client if available
        self.use_llm = False
        if LLM_AVAILABLE and USE_LLM:
            api_key = os.getenv('GROQ_API_KEY')
            if api_key:
                try:
                    self.llm_client = Groq(api_key=api_key)
                    self.use_llm = True
                except Exception as e:
                    print(f"Warning: Failed to initialize Groq LLM client for Agent {agent_id}: {e}")
                    self.llm_client = None
            else:
                print(f"Warning: GROQ_API_KEY not found. Agent {agent_id} will use fallback AI.")
                print("Get your API key from: https://console.groq.com/")
                self.llm_client = None
        else:
            self.llm_client = None
        
        # Fallback to traditional AI if LLM not available
        if not self.llm_client:
            self.fallback_ai = AIController(car, waypoints)
        else:
             # ALSO create fallback AI for smoother steering between LLM calls
            self.fallback_ai = AIController(car, waypoints)
    
    def _get_car_state(self):
        """Get comprehensive car state including collision detection and competitive info."""
        perpendicular_dist, closest_point, closest_idx = self.track.get_distance_from_track_center(self.car.x, self.car.y)
        max_off_track = self.track.track_width / 2 * 0.85
        distance_from_center = abs(perpendicular_dist)
        
        # Get upcoming waypoints
        look_ahead_points = []
        for i in range(5, 50, 5):
            idx = (closest_idx + i) % len(self.waypoints)
            look_ahead_points.append(self.waypoints[idx])
        
        # Calculate upcoming corner sharpness (separate immediate vs upcoming)
        max_angle_change = 0.0
        immediate_angle_change = 0.0  # Next 3 waypoints (immediate corner)
        if len(look_ahead_points) > 1:
            prev_angle = math.degrees(math.atan2(look_ahead_points[0][1] - self.car.y, 
                                                  look_ahead_points[0][0] - self.car.x))
            for i, wp in enumerate(look_ahead_points[1:], 1):
                angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
                angle_change = abs((angle - prev_angle + 540) % 360 - 180)
                max_angle_change = max(max_angle_change, angle_change)
                if i <= 3:  # Immediate corner (first 15 waypoints)
                    immediate_angle_change = max(immediate_angle_change, angle_change)
                prev_angle = angle
        
        # Get desired angle
        if look_ahead_points:
            target_wp = look_ahead_points[min(2, len(look_ahead_points)-1)]
            desired_angle = math.degrees(math.atan2(target_wp[1] - self.car.y, target_wp[0] - self.car.x))
            angle_diff = (desired_angle - self.car.angle + 540) % 360 - 180
        else:
            angle_diff = 0
        
        # COLLISION DETECTION - Check for nearby cars
        collision_threats = []
        nearest_car_ahead = None
        nearest_car_behind = None
        min_distance_ahead = float('inf')
        min_distance_behind = float('inf')
        
        if self.all_cars:
            for other_car in self.all_cars:
                if other_car != self.car:
                    # Calculate distance
                    dx = other_car.x - self.car.x
                    dy = other_car.y - self.car.y
                    distance = math.hypot(dx, dy)
                    
                    # Determine if ahead or behind based on waypoint progress
                    waypoint_diff = other_car.waypoint_index - self.car.waypoint_index
                    # Handle wrap-around
                    if abs(waypoint_diff) > len(self.waypoints) / 2:
                        waypoint_diff = waypoint_diff - len(self.waypoints) if waypoint_diff > 0 else waypoint_diff + len(self.waypoints)
                    
                    is_ahead = waypoint_diff > 0 or (waypoint_diff == 0 and other_car.lap > self.car.lap)
                    
                    # Check for collision threat (within 80 pixels = ~4 meters)
                    if distance < 80:
                        collision_threats.append({
                            'id': other_car.id,
                            'team': other_car.team_name,
                            'distance': distance,
                            'is_ahead': is_ahead,
                            'relative_angle': math.degrees(math.atan2(dy, dx)),
                            'speed': other_car.speed
                        })
                    
                    # Track nearest cars for competitive behavior
                    if is_ahead and distance < min_distance_ahead:
                        min_distance_ahead = distance
                        nearest_car_ahead = {
                            'id': other_car.id,
                            'team': other_car.team_name,
                            'distance': distance,
                            'position': other_car.position,
                            'speed': other_car.speed,
                            'lap': other_car.lap
                        }
                    elif not is_ahead and distance < min_distance_behind:
                        min_distance_behind = distance
                        nearest_car_behind = {
                            'id': other_car.id,
                            'team': other_car.team_name,
                            'distance': distance,
                            'position': other_car.position,
                            'speed': other_car.speed,
                            'lap': other_car.lap
                        }
        
        # Detect straight section after corner (for aggressive acceleration)
        is_exiting_corner = False
        straight_ahead = False
        if len(look_ahead_points) > 6:
            # Check if angle changes decrease (corner is ending, straight ahead)
            recent_angles = []
            for i in range(min(5, len(look_ahead_points))):
                wp = look_ahead_points[i]
                angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
                recent_angles.append(angle)
            
            later_angles = []
            for i in range(min(5, len(look_ahead_points)-5), min(10, len(look_ahead_points))):
                wp = look_ahead_points[i]
                angle = math.degrees(math.atan2(wp[1] - self.car.y, wp[0] - self.car.x))
                later_angles.append(angle)
            
            if len(recent_angles) > 1 and len(later_angles) > 1:
                # Calculate angle variations
                recent_variation = sum(abs((recent_angles[i] - recent_angles[i-1] + 540) % 360 - 180) 
                                     for i in range(1, len(recent_angles))) / (len(recent_angles) - 1) if len(recent_angles) > 1 else 0
                later_variation = sum(abs((later_angles[i] - later_angles[i-1] + 540) % 360 - 180) 
                                    for i in range(1, len(later_angles))) / (len(later_angles) - 1) if len(later_angles) > 1 else 0
                
                if later_variation < recent_variation * 0.6 and recent_variation > 15:
                    is_exiting_corner = True
                if later_variation < 8:  # Very straight
                    straight_ahead = True
        
        # Competitive indicators
        is_behind = self.car.position > 1
        gap_to_leader = self.car.position - 1
        can_overtake = nearest_car_ahead is not None and nearest_car_ahead['distance'] < 120 and nearest_car_ahead['speed'] < self.car.speed * 1.15
        under_threat = nearest_car_behind is not None and nearest_car_behind['distance'] < 100 and nearest_car_behind['speed'] > self.car.speed * 0.9
        
        return {
            'speed': self.car.speed,
            'position': self.car.position,
            'lap': self.car.lap,
            'fuel': self.car.fuel,
            'tire_wear': self.car.tire_wear,
            'distance_from_track_center': distance_from_center,
            'max_off_track': max_off_track,
            'off_track_percentage': (distance_from_center / max_off_track * 100) if max_off_track > 0 else 0,
            'upcoming_corner_sharpness': max_angle_change,
            'immediate_corner_sharpness': immediate_angle_change,  # NEW: immediate corner detection
            'angle_to_next_waypoint': angle_diff,
            'current_angle': self.car.angle,
            'desired_angle': desired_angle if look_ahead_points else self.car.angle,
            'is_off_track': distance_from_center > max_off_track,
            'is_critically_off_track': distance_from_center > max_off_track * 1.3,
            'is_exiting_corner': is_exiting_corner,  # NEW: detecting when exiting corner
            'straight_ahead': straight_ahead,  # NEW: detecting straight sections
            # Collision detection
            'collision_threats': collision_threats,
            'has_collision_threat': len(collision_threats) > 0,
            'nearest_car_ahead': nearest_car_ahead,
            'nearest_car_behind': nearest_car_behind,
            # Competitive behavior
            'is_behind': is_behind,
            'gap_to_leader': gap_to_leader,
            'can_overtake': can_overtake,
            'under_threat': under_threat
        }
    
    def _create_llm_prompt(self, state):
        """Create a comprehensive prompt focusing on smooth cornering, collision avoidance, and competitive racing."""
        
        # Format collision threats
        collision_str = ""
        if state['has_collision_threat']:
            for threat in state['collision_threats']:
                direction = "ahead" if threat['is_ahead'] else "behind"
                collision_str += f"\n  - {threat['id']} ({threat['team']}): {threat['distance']:.1f} pixels {direction}, Speed {threat['speed']:.1f} kph"
        else:
            collision_str = "  - None (clear path)"
        
        # Format nearest cars
        ahead_str = ""
        if state['nearest_car_ahead']:
            c = state['nearest_car_ahead']
            ahead_str = f"\n- NEAREST AHEAD: {c['id']} ({c['team']}) - {c['distance']:.1f} pixels, Speed {c['speed']:.1f} kph, Position P{c['position']}"
        
        behind_str = ""
        if state['nearest_car_behind']:
            c = state['nearest_car_behind']
            behind_str = f"\n- NEAREST BEHIND: {c['id']} ({c['team']}) - {c['distance']:.1f} pixels, Speed {c['speed']:.1f} kph, Position P{c['position']}"
        
        # THIS IS THE REST OF THE _create_llm_prompt METHOD
        # (Your code snippet cut off in the middle of this)
        prompt = f"""You are an elite F1 driver controlling {self.car.id} ({self.car.team_name}). Your goal is to WIN with SMOOTH, PRECISE driving.

        ═══════════════════════════════════════════════════════════════════════════
        RACE STATUS
        ═══════════════════════════════════════════════════════════════════════════
        Position: P{state['position']}/{NUM_AI} | Lap: {state['lap']}/{LAPS_TO_FINISH} | Speed: {state['speed']:.1f} kph
        Fuel: {state['fuel']:.1f}% | Tire Wear: {state['tire_wear']:.1f}%
        {'⚠️ YOU ARE BEHIND - ACCELERATE TO CATCH UP!' if state['is_behind'] else '✅ You are leading or in good position'}

        ═══════════════════════════════════════════════════════════════════════════
        TRACK POSITION & CORNERS
        ═══════════════════════════════════════════════════════════════════════════
        Distance from Center: {state['distance_from_track_center']:.1f} pixels (max {state['max_off_track']:.1f})
        Status: {'🔴 CRITICALLY OFF TRACK - RETURN NOW!' if state['is_critically_off_track'] else '⚠️ OFF TRACK - CORRECT!' if state['is_off_track'] else '✅ ON TRACK'}

        IMMEDIATE CORNER (next 15 waypoints - ACT NOW):
        - Sharpness: {state['immediate_corner_sharpness']:.1f} degrees
        - Type: {'🔴 VERY SHARP (>45°) - BRAKE HARD NOW (0.2-0.4 throttle)' if state['immediate_corner_sharpness'] > 45 else '⚠️ SHARP (30-45°) - REDUCE SPEED (0.4-0.6 throttle)' if state['immediate_corner_sharpness'] > 30 else '🟡 MEDIUM (15-30°) - MODERATE (0.6-0.8 throttle)' if state['immediate_corner_sharpness'] > 15 else '✅ STRAIGHT - FULL THROTTLE'}

        UPCOMING CORNER (next 50 waypoints - PLAN AHEAD):
        - Max Sharpness: {state['upcoming_corner_sharpness']:.1f} degrees
        - Angle to Waypoint: {state['angle_to_next_waypoint']:.1f} degrees

        ACCELERATION OPPORTUNITIES:
        - Exiting Corner: {'✅ YES - ACCELERATE NOW!' if state.get('is_exiting_corner', False) else '❌ NO'}
        - Straight Ahead: {'✅ YES - FULL THROTTLE!' if state.get('straight_ahead', False) else '❌ NO'}

        ═══════════════════════════════════════════════════════════════════════════
        COLLISION DETECTION
        ═══════════════════════════════════════════════════════════════════════════
        Cars Nearby (collision risk):
        {collision_str}
        {'⚠️ COLLISION RISK - ADJUST SPEED AND POSITION!' if state['has_collision_threat'] else '✅ Clear path'}

        Competitor Positions:
        {ahead_str}{behind_str}

        ═══════════════════════════════════════════════════════════════════════════
        STRATEGIC SITUATION
        ═══════════════════════════════════════════════════════════════════════════
        - Can Overtake: {'✅ YES - Car ahead is close and slower' if state['can_overtake'] else '❌ NO'}
        - Under Threat: {'⚠️ YES - Car behind is catching up' if state['under_threat'] else '✅ NO'}
        - Gap to Leader: {state['gap_to_leader']} positions

        ═══════════════════════════════════════════════════════════════════════════
        YOUR DECISION - PRIORITY ORDER
        ═══════════════════════════════════════════════════════════════════════════

        1. 🔴 AVOID COLLISIONS (HIGHEST PRIORITY)
        - If collision_threats exist, REDUCE throttle (-0.3 to -0.5) and steer away
        - Maintain safe distance (at least 50 pixels from other cars)

        2. 🔴 STAY ON TRACK
        - If off-track > 70%: BRAKE HARD (-0.7 to -0.9) and steer aggressively toward centerline
        - If off-track 50-70%: Moderate brake (-0.4 to -0.6) and correct steering

        3. 🔴 SMOOTH CORNERING (CRITICAL FOR STABILITY)
        - IMMEDIATE corner > 45°: BRAKE EARLY (throttle 0.2-0.4) BEFORE entering corner
        - IMMEDIATE corner 30-45°: Reduce speed (throttle 0.4-0.6) BEFORE corner
        - IMMEDIATE corner 15-30°: Moderate speed (throttle 0.6-0.8)
        - IMMEDIATE corner < 15°: Near full throttle (0.85-1.0)
        - STEERING: Match angle_diff smoothly - avoid sudden jerky movements
        - For smooth turns: Use gradual steering (0.3-0.7) not full lock (1.0) unless very sharp

        4. 🏁 COMPETITIVE BEHAVIOR
        - If behind (position > 1): Use FULL THROTTLE (1.0) on straights to catch up
        - If can_overtake: Full throttle + precise steering to pass safely
        - If under_threat: Maintain speed and defend position

        5. 🟢 STRAIGHTS & ACCELERATION OPPORTUNITIES
        - ALWAYS full throttle (1.0) on straights - accelerate whenever possible!
        - When exiting corner: IMMEDIATELY go to full throttle (1.0) to maximize speed
        - When straight_ahead detected: FULL THROTTLE (1.0)
        - Small angle difference (<10°): FULL THROTTLE (1.0)
        - Default assumption: ACCELERATE unless there's a reason to brake

        STEERING GUIDELINES (for SMOOTH, NON-WOBBLY turns):
        - Angle diff > 45°: Strong steering (0.6-0.9) - but SMOOTH, not jerky
        - Angle diff 25-45°: Moderate steering (0.4-0.7) - GRADUAL
        - Angle diff 10-25°: Gentle steering (0.2-0.5) - SMOOTH
        - Angle diff < 10°: Minimal steering (0.0-0.3)
        - AVOID: Sudden changes, full lock (1.0) unless absolutely necessary
        - PREFER: Gradual, smooth steering adjustments

        THROTTLE GUIDELINES (ACCELERATE AGGRESSIVELY):
        - Very Sharp Immediate Corner (>45°): 0.2-0.4 (brake hard BEFORE corner only)
        - Sharp Immediate Corner (30-45°): 0.4-0.6 (brake moderately BEFORE corner only)
        - Medium Immediate Corner (15-30°): 0.6-0.8
        - Exiting Corner: IMMEDIATELY 1.0 (full throttle to accelerate out)
        - Straight Section: ALWAYS 1.0 (full throttle)
        - Gentle Turn (<15°): 0.95-1.0 (near full throttle)
        - Small Angle (<8°): 1.0 (full throttle)
        - Collision threat: -0.3 to -0.5 (brake to avoid)
        - Off-track: -0.5 to -0.9 (brake to return)
        - Behind others: 1.0 (FULL throttle on straights to catch up)
        - DEFAULT: Use 1.0 (full throttle) unless there's a corner or obstacle

        Respond with ONLY valid JSON (no markdown):
        {{
            "throttle": <float -1.0 to 1.0>,
            "steer": <float -1.0 to 1.0>,
            "reasoning": "<brief explanation focusing on smooth cornering and collision avoidance>"
        }}"""
        return prompt
    
    def _parse_llm_response(self, response_text):
        """Parse LLM response to extract throttle and steering values."""
        try:
            # Try to extract JSON from response
            response_text = response_text.strip()
            if response_text.startswith('```json'):
                response_text = response_text[7:]
            if response_text.startswith('```'):
                response_text = response_text[3:]
            if response_text.endswith('```'):
                response_text = response_text[:-3]
            response_text = response_text.strip()
            
            decision = json.loads(response_text)
            throttle = clamp(float(decision.get('throttle', 0.0)), -1.0, 1.0)
            steer = clamp(float(decision.get('steer', 0.0)), -1.0, 1.0)
            
            # --- MODIFIED ---
            reasoning = decision.get('reasoning', 'No reasoning provided.')
            self.last_reasoning = reasoning # Store the reasoning
            return {'throttle': throttle, 'steer': steer, 'reasoning': reasoning}
            # --- END OF MODIFIED ---

        except (json.JSONDecodeError, ValueError, KeyError) as e:
            print(f"Error parsing LLM response for {self.car.id}: {e}")
            print(f"Response was: {response_text[:200]}")
            # --- MODIFIED ---
            self.last_reasoning = f"Error parsing response: {e}"
            return self.last_decision  # Use last known good decision
            # --- END OF MODIFIED ---
    
    def step(self, track=None):
        """Get decision from LLM or fallback AI."""
        self.frame_count += 1
        
        # Use LLM every N frames, otherwise use last decision
        if self.use_llm and self.llm_client and self.frame_count % LLM_DECISION_INTERVAL == 0:
            try:
                state = self._get_car_state()
                prompt = self._create_llm_prompt(state)
                
                # Groq API call (same structure as OpenAI)
                response = self.llm_client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=[
                        {"role": "system", "content": "You are an expert F1 racing AI. Provide decisions in JSON format only."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=LLM_TEMPERATURE,
                    max_tokens=200
                )
                
                decision_text = response.choices[0].message.content
                decision = self._parse_llm_response(decision_text)
                
                # --- MODIFIED ---
                # self.last_reasoning is now set inside _parse_llm_response
                self.last_decision = {'throttle': decision['throttle'], 'steer': decision['steer']}
                # --- END OF MODIFIED ---
                
                # LOG LLM DECISION (both to file and console)
                llm_logger.info(f"[{self.car.id}] 🤖 LLM Decision - Throttle: {decision['throttle']:.2f}, Steer: {decision['steer']:.2f}, "
                               f"Speed: {state['speed']:.1f} kph, Position: P{state['position']}, "
                               f"Immediate Corner: {state['immediate_corner_sharpness']:.1f}°, "
                               f"Collision Threats: {len(state['collision_threats'])}, "
                               f"Straight Ahead: {state.get('straight_ahead', False)}, "
                               f"Exiting Corner: {state.get('is_exiting_corner', False)}, "
                               f"Reasoning: {decision.get('reasoning', 'N/A')[:100]}")
                print(f"[{self.car.id}] 🤖 LLM Decision: Throttle={decision['throttle']:.2f}, Steer={decision['steer']:.2f}, "
                      f"Corner={state['immediate_corner_sharpness']:.1f}°, Straight={state.get('straight_ahead', False)}")
                
                # --- MODIFIED ---
                return self.last_decision
                # --- END OF MODIFIED ---
            except Exception as e:
                print(f"[{self.car.id}] ❌ LLM error: {e}. Using fallback AI.")
                llm_logger.error(f"[{self.car.id}] LLM error: {e}")
                self.last_reasoning = f"LLM API Error: {e}"
                # Fall through to fallback
        
        # --- THIS IS THE CACHED FRAME LOGIC (BETWEEN LLM CALLS) ---
        elif self.use_llm and self.llm_client:
            
            # --- START OF BUG FIX / SMOOTHING ---
            # Use the reliable fallback AI for smooth steering
            # between LLM updates.
            state = self._get_car_state()
            fallback_decision = self.fallback_ai.step(track) # Get fresh steering
            
            # Start with last LLM throttle, but override if needed
            adjusted_throttle = self.last_decision['throttle']

            if state['immediate_corner_sharpness'] > 45:
                adjusted_throttle = -0.5 if self.car.speed > 40 else 0.3
            elif state['immediate_corner_sharpness'] > 30:
                adjusted_throttle = min(self.last_decision['throttle'], 0.5)
            elif state.get('straight_ahead', False) or state.get('is_exiting_corner', False):
                adjusted_throttle = 1.0
            elif state['immediate_corner_sharpness'] < 10:
                adjusted_throttle = 1.0
            
            # We don't update self.last_reasoning here, we just show the last one.
            self.last_decision = {'throttle': adjusted_throttle, 'steer': fallback_decision['steer']}
            return self.last_decision
            # --- END OF BUG FIX / SMOOTHING ---
        
        # Fallback to traditional AI
        if hasattr(self, 'fallback_ai'):
            decision = self.fallback_ai.step(track)
            # Log fallback decisions occasionally
            if self.frame_count % 60 == 0:  # Log every 60 frames
                self.last_reasoning = "Using fallback AI (LLM not available)."
                print(f"[{self.car.id}] 🔄 Using Fallback AI (LLM not available)")
            return decision
        else:
            return self.last_decision



# ---------- AI Controller (Fallback) ----------
class AIController:
    def __init__(self, car, waypoints):
        self.car, self.waypoints = car, waypoints
        # Find the closest waypoint to start from
        self.idx = self._find_closest_waypoint()
        # Look ahead distance for waypoint switching
        self.look_ahead_distance = 70
        # Store last decision for explainer
        self.last_decision = {'throttle': 0.0, 'steer': 0.0}
        
    def _find_closest_waypoint(self):
        """Find the closest waypoint ahead of the car."""
        min_dist = float('inf')
        closest_idx = 0
        car_x, car_y = self.car.x, self.car.y
        
        for i, (wx, wy) in enumerate(self.waypoints):
            dist = math.hypot(wx - car_x, wy - car_y)
            if dist < min_dist:
                min_dist = dist
                closest_idx = i
        
        # Look ahead a bit from the closest waypoint
        return (closest_idx + 10) % len(self.waypoints)

    def _detect_upcoming_corner(self):
        """Analyze waypoints ahead to detect corner sharpness and straight sections."""
        car_x, car_y = self.car.x, self.car.y
        current_angle = self.car.angle
        
        # Sample multiple waypoints ahead to detect curve
        max_lookahead = 80  # Look further ahead
        corner_sharpness = 0.0
        max_angle_change = 0.0
        immediate_angle_change = 0.0  # Next 15 waypoints
        
        # Track corner progression to detect when exiting corner
        angle_changes = []
        prev_angle = None
        
        for i in range(3, max_lookahead, 3):  # Sample more frequently
            idx = (self.idx + i) % len(self.waypoints)
            wx, wy = self.waypoints[idx]
            angle = math.degrees(math.atan2(wy - car_y, wx - car_x))
            
            if prev_angle is not None:
                angle_change = abs((angle - prev_angle + 540) % 360 - 180)
                max_angle_change = max(max_angle_change, angle_change)
                angle_changes.append(angle_change)
                
                # Immediate corner (first 15 waypoints)
                if i <= 15:
                    immediate_angle_change = max(immediate_angle_change, angle_change)
                
                # Accumulate sharpness (more weight to closer corners)
                corner_sharpness += angle_change * (1.0 - (i / max_lookahead))
            
            prev_angle = angle
        
        # Detect straight section after corner (when angle changes decrease)
        is_exiting_corner = False
        straight_ahead = False
        if len(angle_changes) > 10:
            recent_changes = angle_changes[:10]  # Last 30 waypoints
            later_changes = angle_changes[10:20] if len(angle_changes) > 20 else []
            if later_changes:
                avg_recent = sum(recent_changes) / len(recent_changes)
                avg_later = sum(later_changes) / len(later_changes)
                # If corner is getting straighter ahead
                if avg_later < avg_recent * 0.6:
                    is_exiting_corner = True
                if avg_later < 10:  # Very straight ahead
                    straight_ahead = True
        
        return max_angle_change, corner_sharpness / 10.0, immediate_angle_change, is_exiting_corner, straight_ahead

    def step(self, track=None):
        # Get current waypoint (track centerline)
        tx, ty = self.waypoints[self.idx]
        dist_to_waypoint = math.hypot(tx - self.car.x, ty - self.car.y)
        
        # Move to next waypoint when close enough
        if dist_to_waypoint < self.look_ahead_distance:
            self.idx = (self.idx + 1) % len(self.waypoints)
            tx, ty = self.waypoints[self.idx]
        
        # If we have track reference, check if car is off centerline and adjust target
        if track is not None:
            perpendicular_dist, closest_point, closest_idx = track.get_distance_from_track_center(self.car.x, self.car.y)
            max_off_track = track.track_width / 2 * 0.85
            
            # If significantly off centerline, target the closest point on track instead
            if abs(perpendicular_dist) > max_off_track * 0.7:
                # Use the closest point on track as target
                tx, ty = closest_point
                # Update waypoint index to closest
                if abs(closest_idx - self.idx) > len(self.waypoints) / 2:
                    # Wrap around case
                    if closest_idx < self.idx:
                        self.idx = (closest_idx + 10) % len(self.waypoints)
                    else:
                        self.idx = (closest_idx - 10) % len(self.waypoints)
                else:
                    self.idx = (closest_idx + 10) % len(self.waypoints)
                tx, ty = self.waypoints[self.idx]
        
        # Enhanced corner detection with early braking and straight detection
        max_angle_change, corner_sharpness, immediate_angle_change, is_exiting_corner, straight_ahead = self._detect_upcoming_corner()
        
        # Dynamic look-ahead: closer for tight corners, further for straights
        if max_angle_change > 30:
            look_ahead_steps = 6   # Very short for tight corners
        elif max_angle_change > 15:
            look_ahead_steps = 10  # Short for medium corners
        else:
            look_ahead_steps = 20  # Long for straights
        
        look_ahead_idx = (self.idx + look_ahead_steps) % len(self.waypoints)
        ahead_x, ahead_y = self.waypoints[look_ahead_idx]
        
        self.car.waypoint_index = self.idx
        
        # Calculate desired angle to look-ahead waypoint
        desired_angle = math.degrees(math.atan2(ahead_y - self.car.y, ahead_x - self.car.x))
        current_angle = self.car.angle
        
        # Normalize angle difference to [-180, 180]
        angle_diff = (desired_angle - current_angle + 540) % 360 - 180
        
        # Prevent going backwards
        if abs(angle_diff) > 90:
            next_idx = (self.idx + 1) % len(self.waypoints)
            next_x, next_y = self.waypoints[next_idx]
            next_angle = math.degrees(math.atan2(next_y - self.car.y, next_x - self.car.x))
            next_diff = (next_angle - current_angle + 540) % 360 - 180
            if abs(next_diff) < abs(angle_diff):
                desired_angle = next_angle
                angle_diff = next_diff
        
        # Improved steering: smooth and responsive
        abs_angle_diff = abs(angle_diff)
        
        # Adaptive steering sensitivity for smoother turns
        if abs_angle_diff > 45:
            steer_sensitivity = 20.0  # Strong but not full lock
        elif abs_angle_diff > 25:
            steer_sensitivity = 25.0  # Moderate
        else:
            steer_sensitivity = 30.0  # Gentle
        
        steer_amount = clamp(angle_diff / steer_sensitivity, -1.0, 1.0)
        
        # ENHANCED SPEED MANAGEMENT with early braking and aggressive acceleration
        speed = self.car.speed
        
        # Priority 1: Collision avoidance (check if any cars very close)
        has_collision_risk = False
        if track and hasattr(self.car, 'x'):
            # Simple distance check to other cars (if available)
            pass  # Will be handled by track constraints
        
        # Priority 2: Early braking for IMMEDIATE corners (next 15 waypoints)
        if immediate_angle_change > 45:
            # Very sharp immediate corner - BRAKE HARD EARLY
            if speed > 40:
                throttle = -0.6  # Brake hard
            else:
                throttle = 0.25  # Very slow for sharp corner
        elif immediate_angle_change > 30:
            # Sharp immediate corner - BRAKE EARLY
            if speed > 55:
                throttle = -0.4  # Brake moderately
            else:
                throttle = 0.4  # Slow down
        elif immediate_angle_change > 15:
            # Medium immediate corner - reduce speed
            if speed > 65:
                throttle = -0.2  # Light braking
            else:
                throttle = 0.6  # Moderate speed
        elif straight_ahead or is_exiting_corner:
            # STRAIGHT SECTION or EXITING CORNER - FULL THROTTLE
            throttle = 1.0
        elif max_angle_change > 45:
            # Very sharp corner ahead (not immediate) - prepare to brake
            throttle = 0.5 if speed > 50 else 0.7
        elif max_angle_change > 30:
            # Sharp corner ahead - moderate speed
            throttle = 0.7 if speed > 60 else 0.85
        elif max_angle_change > 15:
            # Medium corner ahead
            throttle = 0.85
        else:
            # Straight or gentle curve - FULL THROTTLE
            throttle = 1.0
        
        # Additional speed reduction for current turning angle (during corner)
        if abs_angle_diff > 40:
            throttle *= 0.65  # Reduce more during tight turn
        elif abs_angle_diff > 25:
            throttle *= 0.8
        elif abs_angle_diff > 10:
            throttle *= 0.92
        # If turning very little (<10°), maintain or increase throttle
        
        # ACCELERATE AGGRESSIVELY when:
        # 1. Exiting corner
        if is_exiting_corner:
            throttle = max(throttle, 0.95)
        
        # 2. Straight section ahead
        if straight_ahead:
            throttle = 1.0
        
        # 3. Behind others - full throttle on straights
        if self.car.position > 1 and abs_angle_diff < 15:
            throttle = 1.0
        
        # 4. Small angle difference (nearly straight)
        if abs_angle_diff < 8:
            throttle = 1.0
        
        # Clamp throttle
        throttle = clamp(throttle, -1.0, 1.0)
        
        # Store decision for explainer
        decision = {'throttle': throttle, 'steer': steer_amount}
        self.last_decision = decision.copy()
        
        return decision



# # ---------- Simulation ----------
# class SimulationManager:
#     def __init__(self):
#         self.world = world(gravity=(0, 0))
#         self.track = Track()

#         # Only 4 teams for LLM agents
#         teams = [
#             ("Red Bull", (30, 65, 174)),
#             ("Ferrari", (220, 0, 0)),
#             ("Mercedes", (0, 210, 190)),
#             ("Haas", (200, 200, 200))  # CHANGED: Replaced McLaren with Haas
#         ]

#         self.cars = []
#         sx, sy = self.track.start_line

#         # Calculate initial angle - cars should face the direction of the track
#         # Find the first waypoint ahead on the track (looking from start line)
#         # The track goes from (1000, 1800) to (1800, 1800) on main straight
#         # So cars should face east (0 degrees = right)
#         initial_angle_rad = math.atan2(self.track.waypoints[50][1] - sy, self.track.waypoints[50][0] - sx)

#         # Create only AI cars now
#         for i in range(len(teams)):
#             team_name, color = teams[i]
#             offset_x, offset_y = -(i // 2) * 60, ((i % 2) - 0.5) * 45
#             car_id = f"AI{i+1}"
#             car = Car(self.world, car_id, sx + offset_x, sy + offset_y, color, team_name, initial_angle_rad)
#             self.cars.append(car)

#         # Default focus = first car (Red Bull)
#         self.focused_car = self.cars[0]

#         # Create LLM agents or fallback AI controllers for all cars
#         if USE_LLM and LLM_AVAILABLE:
#             print("Initializing LLM agents for each car...")
#             self.ai_ctrl = [LLMAgentController(c, self.track.waypoints, self.track, i, self.cars) 
#                           for i, c in enumerate(self.cars)]
#             print(f"Created {len(self.ai_ctrl)} LLM agents with collision detection and competitive behavior")
#         else:
#             print("Using traditional AI controllers (LLM not available or disabled)")
#             self.ai_ctrl = [AIController(c, self.track.waypoints) for c in self.cars]

#         self.time, self.race_started, self.start_countdown = 0.0, False, 5.0

#     def set_focus_car(self, car):
#         """Set which car the camera should follow."""
#         if car in self.cars:
#             self.focused_car = car
    
#     def step(self, dt, player_action):
#         if not self.race_started:
#             self.start_countdown -= dt
#             if self.start_countdown <= 0: self.race_started = True
#             else: return

#         # Update physics based on actions
#         # Update all AI cars
#         for ctrl in self.ai_ctrl:
#             ctrl.car.update_physics(ctrl.step(self.track))
            
#         # Apply track boundary constraints to all cars
#         for car in self.cars:
#             car.apply_track_constraints(self.track)
            
#         # Step the physics world
#         self.world.Step(TIME_STEP, 10, 8)
        
#         # Sync game objects with physics bodies
#         for car in self.cars:
#             car.sync_with_physics()
#             car.total_time += dt
#             car.current_lap_time += dt

#         # Lap detection and positioning
#         self.update_race_progress()
#         self.time += dt
#     def update_race_progress(self):
#         for car in self.cars:
#             if car.finished:
#                 continue

#             sx, sy = self.track.start_line
#             # detect crossing start line
#             if math.hypot(car.x - sx, car.y - sy) < 100 and (
#                 car._last_pass is None or self.time - car._last_pass > 10.0
#             ):
#                 car._last_pass = self.time
#                 if car.lap > 0:
#                     car.last_lap_time = car.current_lap_time
#                     if car.best_lap is None or car.current_lap_time < car.best_lap:
#                         car.best_lap = car.current_lap_time
#                     car.current_lap_time = 0.0
#                 car.lap += 1

#                 if car.lap > LAPS_TO_FINISH:
#                     car.finished = True
#                     car.body.linearVelocity = (0, 0)
#                     car.body.angularVelocity = 0

#         # Sort leaderboard
#         leaderboard = self.get_leaderboard()
#         for i, car in enumerate(leaderboard):
#             car.position = i + 1

#         # Stop all cars when everyone finishes
#         if all(c.finished for c in self.cars):
#             for c in self.cars:
#                 c.body.linearVelocity = (0, 0)
#                 c.body.angularVelocity = 0


#     def get_leaderboard(self):
#         def race_key(c): return (-c.lap, -(c.waypoint_index / len(self.track.waypoints)))
#         racing = sorted([c for c in self.cars if not c.finished], key=race_key)
#         finished = sorted([c for c in self.cars if c.finished], key=lambda c: c.total_time)
#         return finished + racing

#     def draw(self, surf, cam_offset):
#         self.track.draw(surf, cam_offset)
#         for car in sorted(self.cars, key=lambda c: c.y):
#             car.draw(surf, cam_offset)


# ---------- Simulation ----------
class SimulationManager:
    def __init__(self):
        self.world = world(gravity=(0, 0))
        self.track = Track()

        # 7 F1 teams for RRS
        teams = [
            ("Red Bull", (30, 65, 174)),      # Blue
            ("Ferrari", (220, 0, 0)),          # Red
            ("Mercedes", (0, 210, 190)),        # Teal
            ("Haas", (200, 200, 200)),          # White/Gray
            ("McLaren", (255, 135, 0)),        # Orange
            ("Alpine", (0, 150, 255)),          # Blue/Pink
            ("Aston Martin", (0, 150, 100))    # Green
        ]

        self.cars = []
        sx, sy = self.track.start_line

        # Calculate initial angle - cars should face the direction of the track
        # Find the first waypoint ahead on the track (looking from start line)
        # The track goes from (1000, 1800) to (1800, 1800) on main straight
        # So cars should face east (0 degrees = right)
        initial_angle_rad = math.atan2(self.track.waypoints[50][1] - sy, self.track.waypoints[50][0] - sx)

        # Create only AI cars now
        for i in range(len(teams)):
            team_name, color = teams[i]
            offset_x, offset_y = -(i // 2) * 60, ((i % 2) - 0.5) * 45
            car_id = f"AI{i+1}"
            car = Car(self.world, car_id, sx + offset_x, sy + offset_y, color, team_name, initial_angle_rad)
            
            # --- ADDED ---
            car.waypoints = self.track.waypoints # Give car access to waypoints
            # --- END OF ADDED ---
            
            self.cars.append(car)

        # Default focus = first car (Red Bull)
        self.focused_car = self.cars[0]

        # Always use AIController for car control (no LLM control)
        print("Initializing AI controllers for all cars...")
        self.ai_ctrl = [AIController(c, self.track.waypoints) for c in self.cars]
        print(f"Created {len(self.ai_ctrl)} AI controllers")
        
        # Create LLM explainer for Haas driver deviation analysis (not control)
        self.haas_llm_explainer = None
        haas_car = next((c for c in self.cars if c.team_name == "Haas"), None)
        haas_controller = next((ctrl for ctrl, c in zip(self.ai_ctrl, self.cars) if c.team_name == "Haas"), None)
        if haas_car and haas_controller and USE_LLM and LLM_AVAILABLE:
            print("Initializing LLM explainer for Haas driver deviation analysis...")
            self.haas_llm_explainer = HaasDriverDeviationExplainer(haas_car, haas_controller, self.track.waypoints, self.track, self.cars)
        # Create Decision Analysis System (XAI)
        self.decision_analysis = DecisionAnalysisSystem()
        self.time, self.race_started, self.start_countdown = 0.0, False, 5.0

    def set_focus_car(self, car):
        """Set which car the camera should follow."""
        if car in self.cars:
            self.focused_car = car
    
    def step(self, dt, player_action):
        if not self.race_started:
            self.start_countdown -= dt
            if self.start_countdown <= 0: self.race_started = True
            else: return

        # Update physics based on actions
        # Update all AI cars (using AIController only)
        for ctrl in self.ai_ctrl:
            ctrl.car.update_physics(ctrl.step(self.track))
            
        # Apply track boundary constraints to all cars
        for car in self.cars:
            car.apply_track_constraints(self.track)
            
        # Step the physics world
        self.world.Step(TIME_STEP, 10, 8)
        
        # Sync game objects with physics bodies
        for car in self.cars:
            car.sync_with_physics()
            car.total_time += dt
            car.current_lap_time += dt
        
        # Track Haas actual decision and update deviation explainer
        haas_controller = next((ctrl for ctrl, c in zip(self.ai_ctrl, self.cars) if c.team_name == "Haas"), None)
        if haas_controller and hasattr(haas_controller, 'last_decision'):
            # Store actual decision for explainer
            if self.haas_llm_explainer:
                self.haas_llm_explainer.last_actual_decision = haas_controller.last_decision.copy()
        
        # Update Haas driver deviation explainer
        if self.haas_llm_explainer:
            self.haas_llm_explainer.update_strategy()

        # Lap detection and positioning
        self.update_race_progress()
        self.time += dt
        
    def update_race_progress(self):
        for car in self.cars:
            if car.finished:
                # Move finished cars to start line and keep them stopped
                sx, sy = self.track.start_line
                target_x, target_y = sx / PPM, sy / PPM
                current_x, current_y = car.body.position.x, car.body.position.y
                
                # Move towards start line if not there
                dist_to_start = math.hypot(current_x - target_x, current_y - target_y)
                if dist_to_start > 0.5:  # If more than 0.5 units away
                    dx = target_x - current_x
                    dy = target_y - current_y
                    move_speed = min(2.0, dist_to_start * 2.0)  # Slow approach
                    car.body.linearVelocity = (dx / dist_to_start * move_speed, dy / dist_to_start * move_speed)
                else:
                    # At start line - stop completely
                    car.body.position = (target_x, target_y)
                    car.body.linearVelocity = (0, 0)
                    car.body.angularVelocity = 0
                    car.speed = 0
                continue

            sx, sy = self.track.start_line
            # detect crossing start line
            if math.hypot(car.x - sx, car.y - sy) < 100 and (
                car._last_pass is None or self.time - car._last_pass > 10.0
            ):
                car._last_pass = self.time
                if car.lap > 0:
                    car.last_lap_time = car.current_lap_time
                    if car.best_lap is None or car.current_lap_time < car.best_lap:
                        car.best_lap = car.current_lap_time
                    car.current_lap_time = 0.0
                car.lap += 1

                if car.lap > LAPS_TO_FINISH:
                    car.finished = True
                    # Will be moved to start line in next frame


    def get_leaderboard(self):
        def race_key(c): return (-c.lap, -(c.waypoint_index / len(self.track.waypoints)))
        racing = sorted([c for c in self.cars if not c.finished], key=race_key)
        finished = sorted([c for c in self.cars if c.finished], key=lambda c: c.total_time)
        return finished + racing

    def draw(self, surf, cam_offset):
        self.track.draw(surf, cam_offset)
        for car in sorted(self.cars, key=lambda c: c.y):
            car.draw(surf, cam_offset)


# ========== UI DRAWING FUNCTIONS (IMPROVED) ==========
def draw_panel(surf, rect, title):
    # Red & black theme panel
    pygame.draw.rect(surf, PANEL_BG, rect, border_radius=8)
    pygame.draw.rect(surf, RED, rect, width=2, border_radius=8)
    
    header_rect = pygame.Rect(rect.x, rect.y, rect.width, scale_y(42))
    pygame.draw.rect(surf, HEADER_BG, header_rect, border_top_left_radius=8, border_top_right_radius=8)
    pygame.draw.line(surf, RED, (rect.x, rect.y + scale_y(42)), (rect.x + rect.width, rect.y + scale_y(42)), 2)
    
    # Title with red accent
    title_surf = font_lg.render(title, True, RED)
    surf.blit(title_surf, (rect.x + 15, rect.y + 10))

def draw_header(surf, sim):
    header_rect = pygame.Rect(0, 0, SCREEN_W, scale_y(75))
    pygame.draw.rect(surf, HEADER_BG, header_rect)
    pygame.draw.rect(surf, RED, (0, 0, SCREEN_W, 3))  # Top red accent line
    pygame.draw.line(surf, RED, (0, header_rect.h - 2), (SCREEN_W, header_rect.h - 2), 2)
    
    # RRS Branding - Red theme
    rrs_title = font_xxl.render("RRS", True, RED)
    subtitle = font_sm.render("Reinforcement Racing System", True, LIGHT_GRAY)
    surf.blit(rrs_title, (scale_x(20), scale_y(12)))
    surf.blit(subtitle, (scale_x(20), scale_y(42)))
    
    # Race info
    info_text = f"Race Time: {sim.time:.1f}s  |  Laps: {LAPS_TO_FINISH}  |  Weather: Clear  |  Track: 35.0°C"
    info_surf = font_md.render(info_text, True, LIGHT_GRAY)
    surf.blit(info_surf, (scale_x(450), scale_y(28)))
    
    if not sim.race_started:
        countdown_text = f"RACE STARTS IN: {max(0, sim.start_countdown):.1f}"
        text = font_xl.render(countdown_text, True, RED)
        countdown_bg = pygame.Rect(SCREEN_W - text.get_width() - scale_x(40), scale_y(18), 
                                   text.get_width() + scale_x(20), text.get_height() + scale_y(8))
        pygame.draw.rect(surf, (30, 0, 0), countdown_bg, border_radius=5)
        pygame.draw.rect(surf, RED, countdown_bg, 2, border_radius=5)
        surf.blit(text, (SCREEN_W - text.get_width() - scale_x(30), scale_y(20)))


def draw_xai_panel(surf, sim):
    """Draw XAI decision analysis panel below Live Standings."""
    # Position below Live Standings (right side)
    leaderboard_rect = pygame.Rect(scale_x(10), scale_y(170), scale_x(380), SCREEN_H - scale_y(175))
    panel_height = scale_y(250)  # Fixed height for XAI panel
    panel_y = leaderboard_rect.bottom - panel_height  # Position at bottom of leaderboard area
    
    rect = pygame.Rect(leaderboard_rect.right + scale_x(10), panel_y, scale_x(380), panel_height)
    
    # Red & black theme styling
    pygame.draw.rect(surf, PANEL_BG, rect, border_radius=8)
    pygame.draw.rect(surf, RED, rect, width=2, border_radius=8)
    
    # Header
    header_rect = pygame.Rect(rect.x, rect.y, rect.width, scale_y(40))
    pygame.draw.rect(surf, HEADER_BG, header_rect, border_top_left_radius=8, border_top_right_radius=8)
    pygame.draw.line(surf, RED, (rect.x, rect.y + scale_y(40)), (rect.x + rect.width, rect.y + scale_y(40)), 2)
    
    # Title
    title_text = "DECISION ANALYSIS (XAI)"
    title_surf = font_lg.render(title_text, True, RED)
    surf.blit(title_surf, (rect.x + 15, rect.y + 10))
    
    # Get Haas car
    haas_car = next((c for c in sim.cars if c.team_name == "Haas"), None)
    if not haas_car:
        return
    
    # Get current decision
    current_decision = sim.decision_analysis.get_current_decision(haas_car, sim.cars, sim.track)
    if not current_decision:
        return
    
    # Get deviation analysis
    deviation = sim.decision_analysis.get_deviation_analysis(haas_car, current_decision)
    
    y_pos = rect.y + scale_y(50)
    line_spacing = font_md.get_linesize() + 3
    max_width = rect.width - 30
    
    # Decision text (bold)
    decision_text = f"DECISION: {current_decision['decision']}"
    decision_surf = font_md.render(decision_text, True, RED)
    surf.blit(decision_surf, (rect.x + 15, y_pos))
    y_pos += line_spacing + 5
    
    # Deviation analysis
    if deviation:
        deviation_surf = font_sm.render(deviation, True, YELLOW)
        surf.blit(deviation_surf, (rect.x + 15, y_pos))
        y_pos += line_spacing + 10
    
    # XAI Explanation
    xai = current_decision.get('xai_explanation', {})
    reasoning = xai.get('reasoning', '')
    expected_outcome = xai.get('expected_outcome', '')
    risk = xai.get('risk', 'Unknown')
    
    # Risk indicator
    risk_color = GREEN if risk == "Low" else YELLOW if risk == "Medium" else RED
    risk_text = f"Risk: {risk}"
    risk_surf = font_sm.render(risk_text, True, risk_color)
    surf.blit(risk_surf, (rect.x + rect.width - risk_surf.get_width() - 15, rect.y + 10))
    
    # Reasoning (wrapped text)
    y_pos += 5
    words = reasoning.split(' ')
    current_line = ""
    max_lines = 8  # Limit lines to fit panel
    
    for word in words:
        test_line = current_line + word + " "
        if font_sm.size(test_line)[0] < max_width:
            current_line = test_line
        else:
            if current_line and y_pos < rect.bottom - scale_y(40):
                line_surf = font_sm.render(current_line.strip(), True, LIGHT_GRAY)
                surf.blit(line_surf, (rect.x + 15, y_pos))
                y_pos += line_spacing - 2
                max_lines -= 1
                if max_lines <= 0:
                    break
            current_line = word + " "
    
    # Draw remaining line
    if current_line and y_pos < rect.bottom - scale_y(40) and max_lines > 0:
        line_surf = font_sm.render(current_line.strip(), True, LIGHT_GRAY)
        surf.blit(line_surf, (rect.x + 15, y_pos))
        y_pos += line_spacing
    
    # Expected outcome
    if expected_outcome and y_pos < rect.bottom - scale_y(20):
        outcome_text = f"Expected: {expected_outcome}"
        outcome_surf = font_sm.render(outcome_text, True, GREEN)
        surf.blit(outcome_surf, (rect.x + 15, y_pos))


def draw_leaderboard(surf, sim):
    # Position below AI panel
    rect = pygame.Rect(scale_x(10), scale_y(170), scale_x(380), SCREEN_H - scale_y(175))
    draw_panel(surf, rect, "LIVE STANDINGS")
    
    # Create a clipping rectangle to prevent overflow
    clip_rect = pygame.Rect(rect.x, rect.y + scale_y(50), rect.width, rect.height - scale_y(50))
    original_clip = surf.get_clip()
    surf.set_clip(clip_rect)
    
    mouse_pos = pygame.mouse.get_pos()
    mouse_clicked = pygame.mouse.get_pressed()[0]
    y_pos = rect.y + scale_y(55)
    clicked_car = None

    for i, car in enumerate(sim.get_leaderboard()):
        # Check if we've reached the bottom of the visible area
        if y_pos > clip_rect.bottom - scale_y(5):
            break

        row_rect = pygame.Rect(rect.x + 10, y_pos, rect.width - 20, scale_y(35))
        is_hovered = row_rect.collidepoint(mouse_pos)
        is_focused = (car == sim.focused_car)

        # Background highlight (hover or selected) - red/black theme
        if is_focused:
            pygame.draw.rect(surf, (40, 20, 20), row_rect, border_radius=6)
            pygame.draw.rect(surf, RED, row_rect, width=1, border_radius=6)
        elif is_hovered:
            pygame.draw.rect(surf, (30, 20, 20), row_rect, border_radius=6)

        # Position badge - red/black theme
        pos_color = RED if i == 0 else (150, 50, 50) if i == 1 else (100, 50, 50) if i == 2 else DARK_GRAY
        pygame.draw.rect(surf, pos_color, (rect.x + 15, y_pos + scale_y(5), scale_x(25), scale_y(25)), border_radius=4)
        pos_text = font_md.render(str(i + 1), True, WHITE if i < 3 else LIGHT_GRAY)
        surf.blit(pos_text, pos_text.get_rect(center=(rect.x + 28, y_pos + scale_y(17))))

        # Team color stripe
        pygame.draw.rect(surf, car.color, (rect.x + 50, y_pos + scale_y(5), 5, scale_y(25)))

        # Car & team text
        car_text = font_md.render(f"{car.id} - {car.team_name}", True, LIGHT_GRAY)
        # Truncate text if too long
        if car_text.get_width() > rect.width - scale_x(120):
            car_text = font_sm.render(f"{car.id} - {car.team_name}", True, LIGHT_GRAY)
        surf.blit(car_text, (rect.x + 65, y_pos + scale_y(8)))

        # Status text - red/black theme
        status_text, status_color = (
            ("PIT", RED) if car.in_pit
            else (("FIN", RED) if car.finished else (f"Lap {car.lap}/{LAPS_TO_FINISH}", GRAY))
        )
        status_surf = font_sm.render(status_text, True, status_color)
        surf.blit(status_surf, (rect.right - status_surf.get_width() - scale_x(15), y_pos + scale_y(10)))

        # Detect click
        if is_hovered and mouse_clicked:
            clicked_car = car

        y_pos += scale_y(38)

    # Restore original clipping
    surf.set_clip(original_clip)
    
    # Update camera focus if a new car was clicked
    if clicked_car:
        sim.set_focus_car(clicked_car)
        
        
def draw_telemetry(surf, sim, scroll_offset=0):
    # Position below AI panel
    rect = pygame.Rect(SCREEN_W - scale_x(430), scale_y(170), scale_x(420), SCREEN_H - scale_y(175))
    draw_panel(surf, rect, "CAR TELEMETRY")

    car = sim.focused_car if sim.focused_car else None
    if not car:
        return

    # Create a clipping rectangle to prevent overflow
    clip_rect = pygame.Rect(rect.x, rect.y + scale_y(50), rect.width, rect.height - scale_y(50))
    original_clip = surf.get_clip()
    surf.set_clip(clip_rect)

    y_pos = rect.y + scale_y(55) - scroll_offset

    def draw_section_header(text):
        nonlocal y_pos
        y_pos += scale_y(10)
        # Section header with red accent line
        header_surf = font_sm.render(text, True, RED)
        surf.blit(header_surf, (rect.x + 15, y_pos))
        # Draw accent line under header
        line_y = y_pos + font_sm.get_height() + 2
        pygame.draw.line(surf, RED, (rect.x + 15, line_y), (rect.x + 100, line_y), 2)
        y_pos += scale_y(28)

    def draw_row(label, value, color=TELEMETRY_TEXT, bold=False):
        nonlocal y_pos
        label_color = TELEMETRY_TEXT if bold else GRAY
        font_to_use = font_md if bold else font_md
        surf.blit(font_to_use.render(f"{label}:", True, label_color), (rect.x + 15, y_pos))
        value_surf = font_md.render(str(value), True, color)
        surf.blit(value_surf, (rect.x + rect.width - value_surf.get_width() - 15, y_pos))
        y_pos += scale_y(32)
    
    def draw_mini_chart(surf, x, y, w, h, data, color, label, max_val=None):
        """Draw a mini line chart for telemetry data."""
        if len(data) < 2:
            return
        
        # Chart background
        chart_rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(surf, TELEMETRY_BG, chart_rect, border_radius=4)
        pygame.draw.rect(surf, DARK_GRAY, chart_rect, width=1, border_radius=4)
        
        # Label
        label_surf = font_xs.render(label, True, GRAY)
        surf.blit(label_surf, (x + 5, y + 3))
        
        # Calculate chart area (leave space for label)
        chart_x, chart_y = x + 5, y + font_xs.get_height() + 5
        chart_w, chart_h = w - 10, h - font_xs.get_height() - 8
        
        if max_val is None:
            max_val = max(data) if data else 1
        min_val = min(data) if data else 0
        val_range = max_val - min_val if max_val > min_val else 1
        
        # Draw grid lines
        for i in range(3):
            grid_y = chart_y + (chart_h * i / 2)
            pygame.draw.line(surf, DARK_GRAY, (chart_x, grid_y), (chart_x + chart_w, grid_y), 1)
        
        # Draw line chart
        if len(data) > 1:
            points = []
            for i, val in enumerate(data):
                px = chart_x + (i / (len(data) - 1)) * chart_w
                normalized = (val - min_val) / val_range
                py = chart_y + chart_h - (normalized * chart_h)
                points.append((px, py))
            
            # Draw line
            for i in range(len(points) - 1):
                pygame.draw.line(surf, color, points[i], points[i + 1], 2)
            
            # Draw points
            for px, py in points[-10:]:  # Only draw last 10 points for performance
                pygame.draw.circle(surf, color, (int(px), int(py)), 2)

    def draw_bar(label, val, max_val, color, unit=""):
        nonlocal y_pos
        progress = clamp(val / max_val, 0, 1)
        bar_w, bar_h = rect.width - 30, scale_y(38)  # Increased from 22 to 38 for better visibility
        
        # Draw outer border - muted professional colors
        border_rect = pygame.Rect(rect.x + 15, y_pos, bar_w, bar_h)
        pygame.draw.rect(surf, TELEMETRY_BAR_BG, border_rect, border_radius=6)
        pygame.draw.rect(surf, DARK_GRAY, border_rect, width=1, border_radius=6)
        
        # Draw filled bar with gradient effect (simulated with lighter top edge)
        fill_width = int(bar_w * progress)
        if fill_width > 0:
            fill_rect = pygame.Rect(rect.x + 15, y_pos, fill_width, bar_h)
            pygame.draw.rect(surf, color, fill_rect, border_radius=6)
            # Simple highlight for depth
            pygame.draw.line(surf, tuple(min(255, c + 30) for c in color), 
                           (rect.x + 15, y_pos), 
                           (rect.x + 15 + fill_width, y_pos), 1)
        
        # Draw label and value text
        label_text = f"{label}"
        label_surf = font_sm.render(label_text, True, TELEMETRY_TEXT)
        surf.blit(label_surf, (rect.x + 20, y_pos + 8))
        
        # Format value text
        if unit == "%":
            val_text = f"{val:.1f}{unit}"
        elif unit == "°C":
            val_text = f"{val:.1f}{unit}"
        elif unit == "KPH":
            val_text = f"{val:.1f} {unit}"
        else:
            val_text = f"{val:.1f}" if isinstance(val, float) else f"{int(val)}"
        
        # Draw value on the right side of the bar
        value_surf = font_md.render(val_text, True, TELEMETRY_TEXT)
        value_x = rect.x + rect.width - value_surf.get_width() - 15
        # Add background for value text
        value_bg = pygame.Rect(value_x - 4, y_pos + 6, value_surf.get_width() + 8, value_surf.get_height() + 4)
        pygame.draw.rect(surf, TELEMETRY_BG, value_bg, border_radius=3)
        pygame.draw.rect(surf, DARK_GRAY, value_bg, width=1, border_radius=3)
        surf.blit(value_surf, (value_x, y_pos + 8))
        
        # Draw percentage indicator on the right
        pct_text = f"{progress*100:.0f}%"
        pct_surf = font_xs.render(pct_text, True, GRAY)
        surf.blit(pct_surf, (rect.x + rect.width - pct_surf.get_width() - 15, y_pos + bar_h - 18))
        
        y_pos += scale_y(48)  # Increased spacing

    # ─── CORE INFO ───────────────────────────────
    draw_row("Car", f"{car.id} - {car.team_name}", car.color, bold=True)
    draw_row("Position", f"{car.position} / {len(sim.cars)}", TELEMETRY_TEXT)
    draw_row("Lap", f"{car.lap}/{LAPS_TO_FINISH}", TELEMETRY_TEXT)
    y_pos += scale_y(5)

    # ─── SPEED / THROTTLE ────────────────────────
    draw_section_header("PERFORMANCE")
    speed_kph = car.speed * 3.6
    # Muted red/gray for speed
    speed_color = RED if speed_kph > 200 else (180, 80, 80)
    draw_bar("Speed", speed_kph, 350, speed_color, "KPH")
    
    throttle_val = abs(getattr(car, 'throttle_input', 0)) * 100
    # Muted red for throttle
    throttle_color = RED if throttle_val > 50 else (150, 50, 50)
    draw_bar("Throttle", throttle_val, 100, throttle_color, "%")
    
    # Speed chart
    if not hasattr(car, 'speed_history'):
        car.speed_history = deque(maxlen=50)
    car.speed_history.append(speed_kph)
    draw_mini_chart(surf, rect.x + 15, y_pos, rect.width - 30, scale_y(40), 
                    list(car.speed_history), RED, "Speed (KPH)")
    y_pos += scale_y(50)
    y_pos += scale_y(5)

    # ─── TIRES ───────────────────────────────────
    draw_section_header("TYRES")
    draw_row("Compound", car.tire_compound.upper(), LIGHT_GRAY)
    
    tire_wear = getattr(car, "tire_wear", 0.0)
    # Muted colors - gray to red based on wear
    wear_color = GRAY if tire_wear < 50 else (150, 100, 50) if tire_wear < 75 else RED
    draw_bar("Wear", tire_wear, 100, wear_color, "%")
    
    tire_temp = getattr(car, "tire_temp", 45.0)
    # Muted red gradient for temperature
    temp_color = (120, 80, 80) if tire_temp < 80 else (180, 100, 50) if tire_temp < 100 else RED
    draw_bar("Temperature", tire_temp, 130, temp_color, "°C")
    y_pos += scale_y(5)

    # ─── FUEL & POWER ────────────────────────────
    draw_section_header("POWER UNIT")
    fuel_val = getattr(car, "fuel", 100.0)
    # Muted red/gray for fuel
    fuel_color = (120, 80, 80) if fuel_val > 30 else (150, 100, 50) if fuel_val > 10 else RED
    draw_bar("Fuel", fuel_val, 100, fuel_color, "%")
    
    draw_row("Engine Mode", car.engine_mode.upper(), TELEMETRY_TEXT)
    
    ers_val = getattr(car, "ers", 100.0)
    # Muted red for ERS
    ers_color = (120, 80, 80) if ers_val > 50 else (150, 100, 50) if ers_val > 20 else RED
    draw_bar("ERS", ers_val, 100, ers_color, "%")
    y_pos += scale_y(5)

    # ─── TEMPERATURES ────────────────────────────
    draw_section_header("TEMPERATURES")
    brake_temp = getattr(car, "brake_temp", 40.0)
    # Muted red gradient
    brake_color = (120, 80, 80) if brake_temp < 500 else (180, 80, 50) if brake_temp < 800 else RED
    draw_bar("Brakes", brake_temp, 1000, brake_color, "°C")
    
    engine_temp = getattr(car, "engine_temp", 85.0)
    # Muted red gradient
    engine_color = (120, 80, 80) if engine_temp < 100 else (180, 80, 50) if engine_temp < 115 else RED
    draw_bar("Engine", engine_temp, 130, engine_color, "°C")
    
    # Temperature chart
    if not hasattr(car, 'temp_history'):
        car.temp_history = deque(maxlen=50)
    car.temp_history.append(engine_temp)
    draw_mini_chart(surf, rect.x + 15, y_pos, rect.width - 30, scale_y(40),
                    list(car.temp_history), RED, "Engine Temp (°C)", max_val=130)
    y_pos += scale_y(50)
    y_pos += scale_y(5)

    # ─── LAP TIMES ───────────────────────────────
    draw_section_header("TIMING")
    draw_row("Current Lap", f"{car.current_lap_time:.2f}s", LIGHT_GRAY)
    draw_row("Total Time", f"{car.total_time:.2f}s", LIGHT_GRAY)
    y_pos += scale_y(5)

    # ─── AERODYNAMICS ────────────────────────────
    draw_section_header("AERODYNAMICS")
    drs_status = getattr(car, "drs_enabled", False)
    drs_color = RED if drs_status else GRAY
    draw_row("DRS", "ENABLED" if drs_status else "DISABLED", drs_color)
    draw_row("Downforce", f"{getattr(car, 'downforce_level', 5)}/10", LIGHT_GRAY)
    draw_row("Pit Stops", getattr(car, "pit_stops", 0), LIGHT_GRAY)
    
    # Restore original clipping
    surf.set_clip(original_clip)

def draw_haas_strategy(surf, sim):
    """Draws the driver deviation explainer panel above canvas - matches canvas width, red/black theme."""
    # Canvas position and width (from main loop)
    canvas_x = scale_x(400)
    canvas_y = scale_y(195)
    canvas_w = SCREEN_W - scale_x(850)
    
    # Panel above canvas, same width
    panel_h = scale_y(85)
    panel_y = scale_y(80)  # Below header
    rect = pygame.Rect(canvas_x, panel_y, canvas_w, panel_h)
    
    # Red & black theme styling
    pygame.draw.rect(surf, PANEL_BG, rect, border_radius=8)
    pygame.draw.rect(surf, RED, rect, width=2, border_radius=8)
    
    # Header
    header_rect = pygame.Rect(rect.x, rect.y, rect.width, scale_y(40))
    pygame.draw.rect(surf, HEADER_BG, header_rect, border_top_left_radius=8, border_top_right_radius=8)
    pygame.draw.line(surf, RED, (rect.x, rect.y + scale_y(40)), (rect.x + rect.width, rect.y + scale_y(40)), 2)
    
    # Title
    title_text = "DRIVER DEVIATION ANALYSIS - HAAS"
    title_surf = font_lg.render(title_text, True, RED)
    surf.blit(title_surf, (rect.x + 15, rect.y + 10))
    
    # Get Haas deviation explanation
    strategy_text = "Analyzing driver decisions..."
    if sim.haas_llm_explainer:
        strategy_text = sim.haas_llm_explainer.last_strategy
    else:
        haas_car = next((c for c in sim.cars if c.team_name == "Haas"), None)
        if haas_car:
            strategy_text = f"Position P{haas_car.position}/7 | Speed {haas_car.speed * 3.6:.0f} kph | Fuel {haas_car.fuel:.1f}% | Tire Wear {haas_car.tire_wear:.1f}%"

    # Text wrapping - simple and clean
    y_pos = rect.y + scale_y(50)
    line_spacing = font_md.get_linesize() + 3
    max_width = rect.width - 30
    
    words = strategy_text.split(' ')
    lines = []
    current_line = ""
    
    for word in words:
        test_line = current_line + word + " "
        if font_md.size(test_line)[0] < max_width:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word + " "
    if current_line:
        lines.append(current_line)
    
    # Draw lines with clean styling
    for i, line in enumerate(lines):
        if y_pos + line_spacing > rect.bottom - 8:
            break
        text_color = LIGHT_GRAY if i == 0 else GRAY
        surf.blit(font_md.render(line, True, text_color), (rect.x + 15, y_pos))
        y_pos += line_spacing


def draw_bottom_panels(surf, sim):
    stats_w, map_w = scale_x(500), scale_x(320)
    panel_h = scale_y(120)
    panel_y = SCREEN_H - panel_h - scale_y(10)
    
    # Race Stats
    stats_rect = pygame.Rect((SCREEN_W - stats_w - map_w - scale_x(10)) / 2, panel_y, stats_w, panel_h)
    draw_panel(surf, stats_rect, "RACE STATISTICS")
    
    # Minimap
    map_rect = pygame.Rect(stats_rect.right + scale_x(10), panel_y, map_w, panel_h)
    draw_panel(surf, map_rect, "TRACK MAP")
    
    # *** CHANGED: Use a dynamic scale based on track bounds ***
    min_x = min(p[0] for p in sim.track.waypoints)
    max_x = max(p[0] for p in sim.track.waypoints)
    min_y = min(p[1] for p in sim.track.waypoints)
    max_y = max(p[1] for p in sim.track.waypoints)
    track_world_w = max_x - min_x
    track_world_h = max_y - min_y
    track_center_x = (min_x + max_x) / 2
    track_center_y = (min_y + max_y) / 2
    
    scale = min((map_rect.w - 40) / track_world_w, (map_rect.h - 60) / track_world_h)
    offset_x, offset_y = map_rect.centerx, map_rect.centery + scale_y(10)
    
    map_points = [(((p[0] - track_center_x) * scale + offset_x), 
                   ((p[1] - track_center_y) * scale + offset_y)) 
                  for p in sim.track.waypoints]
    
    pygame.draw.lines(surf, GRAY, True, map_points, 3)
    
    for car in sim.cars:
        cx, cy = (car.x - track_center_x) * scale + offset_x, (car.y - track_center_y) * scale + offset_y
        pygame.draw.circle(surf, car.color, (cx, cy), 4)

# *** CHANGED: Modified function to smooth steering ***
def get_player_action(keys, old_steer):
    """
    Gets player input and returns a smoothed steering value.
    Returns: (action_dict, new_steer_value)
    """
    throttle = 1.0 if keys[pygame.K_w] else -1.0 if keys[pygame.K_s] else 0.0
    
    # Get target steer (full left, full right, or center)
    target_steer = -1.0 if keys[pygame.K_a] else 1.0 if keys[pygame.K_d] else 0.0
    
    # Smoothly move from the old steer value to the target
    # A lerp factor of 0.15 gives a responsive but smooth feel
    new_steer = lerp(old_steer, target_steer, 0.15)
    
    action = {
        'throttle': throttle,
        'steer': new_steer,
    }
    return action, new_steer


def main():
    sim = SimulationManager()
    running, paused = True, False
    cam_x, cam_y = sim.focused_car.x - (SCREEN_W / 2), sim.focused_car.y - (SCREEN_H / 2)

    
    # *** CHANGED: Added current_steer variable ***
    current_steer = 0.0
    telemetry_scroll = 0  # Scroll offset for telemetry panel
    
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE): running = False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_p: paused = not paused
            # Handle mouse wheel scrolling for telemetry
            if event.type == pygame.MOUSEWHEEL:
                # Check if mouse is over telemetry panel
                mouse_x, mouse_y = pygame.mouse.get_pos()
                telemetry_rect = pygame.Rect(SCREEN_W - scale_x(430), scale_y(170), scale_x(420), SCREEN_H - scale_y(175))
                if telemetry_rect.collidepoint(mouse_x, mouse_y):
                    telemetry_scroll = max(0, telemetry_scroll - event.y * scale_y(20))  # Scroll 20px per wheel tick
        
        if not paused:
            # *** CHANGED: Update steering and get action dict ***
            player_action, current_steer = get_player_action(pygame.key.get_pressed(), current_steer)
            sim.step(TIME_STEP, player_action)
        
        # Viewport and Camera
        # Canvas starts below AI explainability panel
        vp_x, vp_y = scale_x(400), scale_y(170)  # Below AI panel (80 + 85 = 165, add 5px gap)
        # Viewport width matches canvas width (between side panels)
        vp_w, vp_h = SCREEN_W - scale_x(850), SCREEN_H - scale_y(175) 
        # --- END MODIFIED ---
        focus = sim.focused_car if sim.focused_car else sim.cars[0]
        target_cam_x, target_cam_y = focus.x - (vp_w / 2), focus.y - (vp_h / 2)
        cam_x, cam_y = lerp(cam_x, target_cam_x, 0.1), lerp(cam_y, target_cam_y, 0.1)

        
        # Drawing
        screen.fill(DARK_BG)
        track_surface = pygame.Surface((vp_w + 400, vp_h + 400))  # extra margin
        sim.draw(track_surface, (cam_x, cam_y))
        
        # Clip the track surface to the viewport to prevent overflow
        vp_clip = pygame.Rect(vp_x, vp_y, vp_w, vp_h)
        original_clip = screen.get_clip()
        screen.set_clip(vp_clip)
        screen.blit(track_surface, (vp_x, vp_y))
        screen.set_clip(original_clip)
        
        pygame.draw.rect(screen, UI_BORDER, (vp_x, vp_y, vp_w, vp_h), 2)
        
        # Draw UI elements
        draw_header(screen, sim)
        draw_haas_strategy(screen, sim)  # AI explainability panel above canvas
        draw_leaderboard(screen, sim)
        draw_xai_panel(screen, sim)  # XAI decision analysis panel below Live Standings
        draw_telemetry(screen, sim, telemetry_scroll)
        
        pygame.display.flip()
        clock.tick(FPS)
    
    pygame.quit()



if __name__ == "__main__":
    main()