import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
import math

class DoublePendulumEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, reward_type='shaped'):
        super().__init__()
        self.reward_type = reward_type
        self.render_mode = "human"

        # Pygame setup
        self.screen_width = 800
        self.screen_height = 600
        self.window = None
        self.clock = None

        # Pymunk setup
        self.fps = 60
        self.dt = 1.0 / self.fps

        # Action space: continuous horizontal force [-1.0, 1.0]
        # We will scale this force up when applying it to the cart
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation space: 
        # [x, vx, theta1, omega1, theta2, omega2]
        high = np.array([
            self.screen_width,    # x
            np.finfo(np.float32).max, # vx
            np.pi * 2,            # theta1
            np.finfo(np.float32).max, # omega1
            np.pi * 2,            # theta2
            np.finfo(np.float32).max  # omega2
        ], dtype=np.float32)
        
        self.observation_space = spaces.Box(low=-high, high=high, dtype=np.float32)

        self.force_scale = 1000.0  # Multiplier for action

    def _setup_physics(self):
        self.space = pymunk.Space()
        self.space.gravity = (0, -900)  # Gravity points down

        # Track
        track_body = self.space.static_body
        track_body.position = (self.screen_width // 2, self.screen_height // 2)
        track_shape = pymunk.Segment(track_body, (-self.screen_width, 0), (self.screen_width, 0), 2)
        track_shape.friction = 0.1
        self.space.add(track_shape)

        # Cart
        cart_mass = 1.0
        cart_size = (50, 30)
        cart_moment = pymunk.moment_for_box(cart_mass, cart_size)
        self.cart_body = pymunk.Body(cart_mass, cart_moment)
        self.cart_body.position = (self.screen_width // 2, self.screen_height // 2)
        self.cart_shape = pymunk.Poly.create_box(self.cart_body, cart_size)
        self.cart_shape.friction = 0.1
        self.space.add(self.cart_body, self.cart_shape)

        # GrooveJoint to keep cart on the horizontal track
        self.cart_joint = pymunk.GrooveJoint(track_body, self.cart_body, (-self.screen_width, 0), (self.screen_width, 0), (0, 0))
        self.space.add(self.cart_joint)

        # Pole 1
        pole1_mass = 0.5
        pole_size = (10, 100)
        pole1_moment = pymunk.moment_for_box(pole1_mass, pole_size)
        self.pole1_body = pymunk.Body(pole1_mass, pole1_moment)
        # Position slightly above the cart
        self.pole1_body.position = (self.screen_width // 2, self.screen_height // 2 + 50)
        self.pole1_shape = pymunk.Poly.create_box(self.pole1_body, pole_size)
        self.pole1_shape.filter = pymunk.ShapeFilter(group=1) # Prevent collision with cart
        self.cart_shape.filter = pymunk.ShapeFilter(group=1)
        self.space.add(self.pole1_body, self.pole1_shape)

        # Joint: Cart -> Pole 1
        self.joint1 = pymunk.PivotJoint(self.cart_body, self.pole1_body, self.cart_body.position)
        self.space.add(self.joint1)

        # Pole 2
        pole2_mass = 0.5
        pole2_moment = pymunk.moment_for_box(pole2_mass, pole_size)
        self.pole2_body = pymunk.Body(pole2_mass, pole2_moment)
        self.pole2_body.position = (self.screen_width // 2, self.screen_height // 2 + 150)
        self.pole2_shape = pymunk.Poly.create_box(self.pole2_body, pole_size)
        self.pole2_shape.filter = pymunk.ShapeFilter(group=1) # Prevent collision
        self.space.add(self.pole2_body, self.pole2_shape)

        # Joint: Pole 1 -> Pole 2
        joint_pos = (self.pole1_body.position.x, self.pole1_body.position.y + 50)
        self.joint2 = pymunk.PivotJoint(self.pole1_body, self.pole2_body, joint_pos)
        self.space.add(self.joint2)

        # Introduce small random perturbation to initial states
        self.pole1_body.angle = np.random.uniform(-0.05, 0.05)
        self.pole2_body.angle = np.random.uniform(-0.05, 0.05)

    def _get_obs(self):
        # x position relative to center
        x = self.cart_body.position.x - self.screen_width // 2
        vx = self.cart_body.velocity.x
        
        # Pymunk angles are in radians. 
        # Upright is pi/2 in standard mathematics, but let's normalize such that 0 is upright relative to the y-axis
        # Actually pymunk 0 angle means pointing in x-direction (right).
        # We created box with size (10, 100), meaning it's vertical when angle=0. Wait, width=10, height=100.
        # Let's just use the body's angle directly, and map upright to 0.
        # For a vertical box, angle 0 means vertical.
        theta1 = self.pole1_body.angle
        omega1 = self.pole1_body.angular_velocity
        theta2 = self.pole2_body.angle
        omega2 = self.pole2_body.angular_velocity

        return np.array([x, vx, theta1, omega1, theta2, omega2], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self._setup_physics()
        obs = self._get_obs()
        return obs, {}

    def step(self, action):
        force = action[0] * self.force_scale
        
        # Apply force to cart
        # apply_force_at_local_point(force, point)
        self.cart_body.apply_force_at_local_point((force, 0), (0, 0))

        # Advance physics
        self.space.step(self.dt)

        obs = self._get_obs()
        x, vx, theta1, omega1, theta2, omega2 = obs

        # Reward Calculation
        # Cosine of angles: 0 means upright (cos(0) = 1)
        upright_bonus = math.cos(theta1) + math.cos(theta2)

        if self.reward_type == 'baseline':
            reward = upright_bonus
        elif self.reward_type == 'shaped':
            center_penalty = -0.1 * abs(x) / (self.screen_width / 2) # normalize x penalty
            # Using requested exact formula: -0.1 * abs(x)
            # To be strict to requirements: "2. Center penalty: -0.1 * abs(x)"
            center_penalty = -0.1 * abs(x)
            angular_velocity_penalty = -0.01 * (abs(omega1) + abs(omega2))
            action_magnitude_penalty = -0.001 * (action[0]**2)
            
            reward = upright_bonus + center_penalty + angular_velocity_penalty + action_magnitude_penalty
        else:
            reward = 0.0

        # Termination condition
        # If cart leaves screen
        done = bool(
            x < -self.screen_width // 2 + 50 or
            x > self.screen_width // 2 - 50 or
            abs(theta1) > math.pi / 2 or  # Falls over more than 90 degrees
            abs(theta2) > math.pi / 2
        )

        # Truncation is handled by TimeLimit wrapper in stable-baselines3 generally, 
        # we return False for truncated.
        truncated = False

        return obs, reward, done, truncated, {}

    def render(self, mode='human'):
        if self.window is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.screen_width, self.screen_height))
        if self.clock is None and mode == "human":
            self.clock = pygame.time.Clock()

        if mode == "human":
            self.window.fill((255, 255, 255))

            # Helper to convert pymunk coords to pygame coords (flip y-axis)
            def to_pygame(p):
                return int(p[0]), int(self.screen_height - p[1])

            # Draw track
            pygame.draw.line(self.window, (0, 0, 0), to_pygame((0, self.screen_height//2)), to_pygame((self.screen_width, self.screen_height//2)), 2)

            # Draw shapes
            for shape in self.space.shapes:
                if isinstance(shape, pymunk.Poly):
                    points = [to_pygame(shape.body.local_to_world(v)) for v in shape.get_vertices()]
                    color = (0, 0, 255) if shape == self.cart_shape else (255, 0, 0)
                    pygame.draw.polygon(self.window, color, points)

            pygame.display.flip()
            self.clock.tick(self.fps)
            return None
        elif mode == "rgb_array":
            # For saving gifs, create a temporary surface
            surface = pygame.Surface((self.screen_width, self.screen_height))
            surface.fill((255, 255, 255))
            
            def to_pygame_surf(p):
                return int(p[0]), int(self.screen_height - p[1])
                
            pygame.draw.line(surface, (0, 0, 0), to_pygame_surf((0, self.screen_height//2)), to_pygame_surf((self.screen_width, self.screen_height//2)), 2)

            for shape in self.space.shapes:
                if isinstance(shape, pymunk.Poly):
                    points = [to_pygame_surf(shape.body.local_to_world(v)) for v in shape.get_vertices()]
                    color = (0, 0, 255) if shape == self.cart_shape else (255, 0, 0)
                    pygame.draw.polygon(surface, color, points)

            # Return rgb array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(surface)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
