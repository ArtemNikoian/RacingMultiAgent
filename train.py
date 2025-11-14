import os
import pickle
from datetime import datetime
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend to avoid blocking
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from env import DriftingEnv

TRACKS_FILE = "tracks/track_cache.pkl"

def load_cached_tracks():
    """Load pre-generated tracks"""
    with open(TRACKS_FILE, 'rb') as f:
        tracks = pickle.load(f)
    return tracks

MODEL_DIR = "models"
POPULATION_SIZE = 100
TOURNAMENT_SIZE = 3
ELITE_PERCENTAGE = 0.15
CROSSOVER_PROBABILITY = 1.0
MUTATION_RATE = 0.15
MUTATION_SCALE = 0.5
MUTATION_PROBABILITY = 0.8
NUM_WORKERS = 8  # Number of parallel workers for M1 Pro
GENERATIONS = 500
EVALUATION_EPISODES = 3
MAPS_TESTED = 1  # Number of different tracks to use for training

INPUT_SIZE = 27  # Changed from 12 to accommodate 3 opponents (15 features) + original 12
HIDDEN_SIZE = 16
OUTPUT_SIZE = 2
# Multiagent configuration (set to 1 for single-agent testing, 2+ for multiagent)
AGENTS_PER_RACE = 1

# ============================================================================
# NEURAL NETWORK
# ============================================================================

class NeuralNetwork:
    def __init__(self, input_size, hidden_size, output_size):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Initialize weights randomly
        self.w1 = np.random.randn(input_size, hidden_size) * 0.5
        self.b1 = np.random.randn(hidden_size) * 0.5
        self.w2 = np.random.randn(hidden_size, output_size) * 0.5
        self.b2 = np.random.randn(output_size) * 0.5
    
    def forward(self, x):
        """Forward pass through network"""
        h = np.tanh(np.dot(x, self.w1) + self.b1)
        output = np.tanh(np.dot(h, self.w2) + self.b2)
        return output
    
    def get_weights(self):
        """Get all weights as a flat array for GA operations"""
        return np.concatenate([
            self.w1.flatten(),
            self.b1.flatten(),
            self.w2.flatten(),
            self.b2.flatten()
        ])
    
    def set_weights(self, weights):
        """Set weights from a flat array"""
        idx = 0
        
        w1_size = self.input_size * self.hidden_size
        self.w1 = weights[idx:idx+w1_size].reshape(self.input_size, self.hidden_size)
        idx += w1_size
        
        self.b1 = weights[idx:idx+self.hidden_size]
        idx += self.hidden_size
        
        w2_size = self.hidden_size * self.output_size
        self.w2 = weights[idx:idx+w2_size].reshape(self.hidden_size, self.output_size)
        idx += w2_size
        
        self.b2 = weights[idx:idx+self.output_size]

def evaluate_race_parallel(args):
    """Global function for parallel race evaluation - needed for pickling"""
    networks, track, generation = args
    
    # Create multi-agent environment (collisions disabled by default)
    env = DriftingEnv(render_mode=None, track_data=track, num_agents=AGENTS_PER_RACE)
    observations = env.reset()
    
    # Track cumulative rewards for each agent
    total_rewards = np.zeros(AGENTS_PER_RACE)
    done_flags = [False] * AGENTS_PER_RACE
    
    while True:
        # Get actions from all networks
        actions = []
        for i in range(AGENTS_PER_RACE):
            if done_flags[i]:
                actions.append([0, 0])  # Dummy action for crashed agents
            else:
                action = networks[i].forward(observations[i])
                actions.append(action)
        
        # Step environment
        observations, rewards, terminateds, truncateds, _ = env.step(actions)
        
        # Accumulate rewards and track done status
        for i in range(AGENTS_PER_RACE):
            total_rewards[i] += rewards[i]
            if terminateds[i] or truncateds[i]:
                done_flags[i] = True
        
        # Episode ends when all crashed or time limit reached
        if all(done_flags) or all(truncateds):
            break
    
    return total_rewards

def evaluate_race_parallel_with_indices(args):
    """Wrapper that includes agent indices for result mapping"""
    networks, track, generation, agent_indices = args
    race_fitnesses = evaluate_race_parallel((networks, track, generation))
    return race_fitnesses

# ============================================================================
# GENETIC ALGORITHM
# ============================================================================

class GeneticAlgorithm:
    def __init__(self):
        self.population_size = POPULATION_SIZE
        os.makedirs(MODEL_DIR, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        run_dir = os.path.join(MODEL_DIR, timestamp)
        suffix = 1
        while os.path.exists(run_dir):
            run_dir = os.path.join(MODEL_DIR, f"{timestamp}_{suffix:02d}")
            suffix += 1
        os.makedirs(run_dir, exist_ok=True)
        self.run_dir = run_dir
        
        # Initialize population
        self.population = [
            NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
            for _ in range(self.population_size)
        ]
        
        self.fitness_scores = np.zeros(self.population_size)
        self.best_fitness_history = []
        self.avg_fitness_history = []
    
    def evaluate_individual(self, network, tracks, render=False, num_episodes=EVALUATION_EPISODES):
        """Evaluate fitness of a single neural network in races against random opponents"""
        total_fitness = 0
        
        # Limit episodes to number of available tracks
        actual_episodes = min(num_episodes, len(tracks))
        
        for episode in range(actual_episodes):
            # Create 4 random opponent networks for this race
            opponents = [
                NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
                for _ in range(AGENTS_PER_RACE - 1)
            ]
            
            # Our network is agent 0
            all_networks = [network] + opponents
            
            # Create environment
            track_idx = episode
            env = DriftingEnv(
                render_mode="human" if render else None,
                track_data=tracks[track_idx],
                num_agents=AGENTS_PER_RACE
            )
            observations = env.reset()
            
            total_rewards = np.zeros(AGENTS_PER_RACE)
            done_flags = [False] * AGENTS_PER_RACE
            
            while True:
                # Get actions from all networks
                actions = []
                for i in range(AGENTS_PER_RACE):
                    if done_flags[i]:
                        actions.append([0, 0])
                    else:
                        action = all_networks[i].forward(observations[i])
                        actions.append(action)
                
                # Step environment
                observations, rewards, terminateds, truncateds, _ = env.step(actions)
                
                # Accumulate rewards
                for i in range(AGENTS_PER_RACE):
                    total_rewards[i] += rewards[i]
                    if terminateds[i] or truncateds[i]:
                        done_flags[i] = True
                
                if render:
                    env.render()
                
                # Episode ends when all crashed or time limit
                if all(done_flags) or all(truncateds):
                    break
            
            # Only care about our network's (agent 0) fitness
            fitness = total_rewards[0]
            total_fitness += fitness
        
        return total_fitness / actual_episodes
    
    def evaluate_population(self, tracks, gen):
        """Evaluate fitness of entire population through racing"""
        # Initialize fitness array
        fitness_totals = np.zeros(self.population_size)
        race_counts = np.zeros(self.population_size)
        
        # Run 3 rounds of races (one per evaluation track)
        for round_idx in range(min(EVALUATION_EPISODES, len(tracks))):
            # Shuffle agents for this round
            shuffled_indices = np.random.permutation(self.population_size)
            
            # Create races of 5 agents each
            num_races = self.population_size // AGENTS_PER_RACE
            race_args = []
            
            for race_idx in range(num_races):
                # Get 5 agent indices for this race
                start_idx = race_idx * AGENTS_PER_RACE
                end_idx = start_idx + AGENTS_PER_RACE
                agent_indices = shuffled_indices[start_idx:end_idx]
                
                # Get their networks
                race_networks = [self.population[idx] for idx in agent_indices]
                
                # Prepare args for parallel execution
                race_args.append((race_networks, tracks[round_idx], gen, agent_indices))
            
            # Run all races in parallel
            with Pool(processes=NUM_WORKERS) as pool:
                race_results = pool.map(evaluate_race_parallel_with_indices, race_args)
            
            # Accumulate fitness scores
            for (race_networks, track, generation, agent_indices), race_fitnesses in zip(race_args, race_results):
                for i, agent_idx in enumerate(agent_indices):
                    fitness_totals[int(agent_idx)] += race_fitnesses[i]
                    race_counts[int(agent_idx)] += 1
        
        # Average fitness across all races each agent participated in
        self.fitness_scores = fitness_totals / race_counts
    
    def selection_tournament(self):
        """Tournament selection - pick best from random group"""
        # Randomly select individuals for tournament
        indices = np.random.choice(self.population_size, TOURNAMENT_SIZE, replace=False)
        
        # Return the best one from tournament
        winner_idx = indices[np.argmax(self.fitness_scores[indices])]
        return self.population[winner_idx]
    
    def crossover(self, parent1, parent2):
        """Uniform crossover - randomly mix parent genes"""
        child = NeuralNetwork(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        
        weights1 = parent1.get_weights()
        weights2 = parent2.get_weights()
        
        # For each weight, randomly choose from parent1 or parent2
        mask = np.random.rand(len(weights1)) < 0.5
        child_weights = np.where(mask, weights1, weights2)
        
        child.set_weights(child_weights)
        return child
    
    def mutate(self, network):
        """Add random noise to network weights"""
        weights = network.get_weights()
        
        # For each weight, randomly decide if it mutates
        mutation_mask = np.random.rand(len(weights)) < MUTATION_RATE
        
        # Add Gaussian noise to selected weights
        mutations = np.random.randn(len(weights)) * MUTATION_SCALE
        weights += mutation_mask * mutations
        
        network.set_weights(weights)
    
    def evolve(self):
        """Create next generation through selection, crossover, and mutation"""
        # Sort population by fitness (best first)
        sorted_indices = np.argsort(self.fitness_scores)[::-1]
        
        # ELITISM: Keep top individuals unchanged
        elite_size = max(1, int(self.population_size * ELITE_PERCENTAGE))
        new_population = [self.population[i] for i in sorted_indices[:elite_size]]
        
        # Fill rest of population with offspring
        while len(new_population) < self.population_size:
            # SELECTION: Pick two parents
            parent1 = self.selection_tournament()
            parent2 = self.selection_tournament()
            
            # CROSSOVER: Combine parents to create child
            if np.random.rand() < CROSSOVER_PROBABILITY:
                child = self.crossover(parent1, parent2)
            else:
                # Clone one parent
                child = self.crossover(parent1, parent1)
            
            # MUTATION: Randomly modify child
            if np.random.rand() < MUTATION_PROBABILITY:
                self.mutate(child)
            
            new_population.append(child)
        
        self.population = new_population
    
    def train(self, tracks):
        """Main training loop"""
        print(f"\n{'='*70}")
        print(f"GENETIC ALGORITHM TRAINING")
        print(f"{'='*70}")
        print(f"Population size: {POPULATION_SIZE}")
        print(f"Generations: {GENERATIONS}")
        print(f"Elite percentage: {ELITE_PERCENTAGE}")
        print(f"Tournament size: {TOURNAMENT_SIZE}")
        print(f"Mutation rate: {MUTATION_RATE}")
        print(f"Mutation scale: {MUTATION_SCALE}")
        print(f"Mutation probability: {MUTATION_PROBABILITY}")
        print(f"{'='*70}\n")
        
        for gen in range(GENERATIONS):
            # Evaluate all individuals
            self.evaluate_population(tracks, gen)
            
            # Track statistics
            best_fitness = np.max(self.fitness_scores)
            avg_fitness = np.mean(self.fitness_scores)
            
            self.best_fitness_history.append(best_fitness)
            self.avg_fitness_history.append(avg_fitness)
            
            print(f"Generation {gen+1}/{GENERATIONS}: Best = {best_fitness:.2f}, Average = {avg_fitness:.2f}")
            
            # Save best model this generation
            best_idx = np.argmax(self.fitness_scores)
            gen_model_path = os.path.join(self.run_dir, f'{gen+1}.pkl')
            with open(gen_model_path, 'wb') as f:
                pickle.dump(self.population[best_idx], f)
            
            # Evolve to next generation (skip on last generation)
            if gen < GENERATIONS - 1:
                self.evolve()
        
        # Save final plot
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(range(1, len(self.best_fitness_history) + 1), self.best_fitness_history, label='Best Fitness', linewidth=2)
        ax.plot(range(1, len(self.avg_fitness_history) + 1), self.avg_fitness_history, label='Average Fitness', linewidth=2, alpha=0.7)
        ax.set_xlabel('Generation')
        ax.set_ylabel('Fitness')
        ax.set_title('Training Progress')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.savefig(os.path.join(self.run_dir, 'training_progress.png'))
        plt.close(fig)
        
        print(f"\n{'='*70}")
        print("TRAINING COMPLETE!")
        print(f"{'='*70}")
        
        # Return best individual
        best_idx = np.argmax(self.fitness_scores)
        return self.population[best_idx]

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Load cached tracks once
    all_tracks = load_cached_tracks()
    print(f"Loaded {len(all_tracks)} cached tracks, using {min(MAPS_TESTED, len(all_tracks))} for training")
    
    # Limit tracks to MAPS_TESTED
    tracks = all_tracks[:min(MAPS_TESTED, len(all_tracks))]
    
    # Create and train GA
    ga = GeneticAlgorithm()
    best_network = ga.train(tracks)
    
    # Save final best model
    final_model_path = os.path.join(ga.run_dir, 'final.pkl')
    with open(final_model_path, 'wb') as f:
        pickle.dump(best_network, f)
    
    print("\nTesting best model on random tracks...")
    final_fitness = ga.evaluate_individual(best_network, all_tracks, render=True, num_episodes=EVALUATION_EPISODES)
    print(f"Final best fitness (avg over {EVALUATION_EPISODES} tracks): {final_fitness:.2f}")
    
    # Print improvement over training
    print(f"\nImprovement: {ga.best_fitness_history[0]:.2f} → {ga.best_fitness_history[-1]:.2f}")
    print(f"Total gain: {ga.best_fitness_history[-1] - ga.best_fitness_history[0]:.2f}")