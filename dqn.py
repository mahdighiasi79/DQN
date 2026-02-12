import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.optim as optim
import torch.nn.functional as F

from replay_buffer import ReplayBuffer
from neural_network import NeuralNetwork
from utils import visualize_agent, episode_reward_plot


class DQN:
    """The DQN method."""

    def __init__(self, env, replay_size=10000, batch_size=32, gamma=0.99, sync_after=5, lr=0.001, use_target_network=False):
        """ Initializes the DQN method.

        Parameters
        ----------
        env: gym.Environment
            The gym environment the agent should learn in.
        replay_size: int
            The size of the replay buffer.
        batch_size: int
            The number of replay buffer entries an optimization step should be performed on.
        gamma: float
            The discount factor.
        sync_after: int
            Timesteps after which the target network should be synchronized with the main network.
        lr: float
            Adam optimizer learning rate.
        use_target_network: bool
            Whether to use target network
        """

        if isinstance(env.action_space, gym.spaces.Box):
            raise NotImplementedError('Continuous actions not implemented!')

        self.obs_dim, self.act_dim = env.observation_space.shape[0], env.action_space.n
        self.env = env
        self.replay_buffer = ReplayBuffer(replay_size)
        self.sync_after = sync_after
        self.batch_size = batch_size
        self.gamma = gamma
        self.use_target_network = use_target_network

        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        # Initialize DQN network
        self.net = NeuralNetwork(self.obs_dim, self.act_dim).to(self.device)

        if self.use_target_network:
            # TODO 1.6: Initialize DQN target network
            self.target_net = NeuralNetwork(self.obs_dim, self.act_dim).to(self.device)

        # Set up optimizer, only needed for DQN network
        self.opt = optim.Adam(self.net.parameters(), lr=lr)

    def learn(self, timesteps):
        """Train the agent for timesteps steps inside self.env.
        After every step taken inside the environment observations, rewards, etc. have to be saved inside the replay buffer.
        If there are enough elements already inside the replay buffer (>batch_size), compute MSBE loss and optimize DQN network.

        Parameters
        ----------
        timesteps: int
            Number of timesteps to optimize the DQN network.
        """
        all_rewards = []
        episode_rewards = []

        s, _ = self.env.reset()
        for timestep in range(1, timesteps + 1):
            sys.stdout.write('\rTimestep: {}/{}'.format(timestep, timesteps))
            sys.stdout.flush()

            epsilon = epsilon_by_timestep(timestep)
            a = self.predict(s, epsilon)

            s_, r, terminated, _, _ = self.env.step(a)
            self.replay_buffer.put(s, a, r, s_, terminated)

            s = s_
            episode_rewards.append(r)

            if terminated or len(episode_rewards) >= 500:
                s, _ = self.env.reset()
                all_rewards.append(sum(episode_rewards))
                episode_rewards = []

            if len(self.replay_buffer) > self.batch_size:
                self.opt.zero_grad()
                loss = self.compute_msbe_loss()
                loss.backward()
                self.opt.step()

            if self.use_target_network and 0 == timestep % self.sync_after:
                # TODO 1.6: Synchronize DQN target network
                self.target_net.load_state_dict(self.net.state_dict())

            if timestep % 500 == 0:
                episode_reward_plot(all_rewards, timestep, window_size=7, step_size=1)

    def predict(self, s, epsilon=0.0):
        """Predict the best action based on state. With probability epsilon take random action

        Returns
        -------
        int
            The action to be taken.
        """

        # TODO 1.3: Implement epsilon-greedy action selection
        if np.random.uniform(0, 1) > epsilon:
            # input needs to be batched with e.g. `unsqueeze(0)` before passing through network
            s_tensor = torch.from_numpy(s).to(self.device)
            s_tensor = s_tensor.unsqueeze(0)
            s_tensor = self.net.forward(s_tensor)
            s_tensor = torch.argmax(s_tensor)
            return s_tensor.to('cpu').numpy()
        else:
            return self.env.action_space.sample()

    def compute_msbe_loss(self):
        """Compute the MSBE loss between self.dqn_net predictions and expected Q-values.

        Returns
        -------
        float
            The MSE between Q-value prediction and expected Q-values.
        """

        # TODO 1.5: Sample from replay buffer
        mini_batch = self.replay_buffer.get(self.batch_size)
        states, actions, rewards, states_, terminated = mini_batch[0], mini_batch[1], mini_batch[2], mini_batch[3], mini_batch[4]

        # Convert to Tensors and stack for easier processing -> shape (batch_size, state_dimensionality)
        states = torch.stack([torch.Tensor(state) for state in states]).to(self.device)
        states_ = torch.stack([torch.Tensor(state_) for state_ in states_]).to(self.device)

        # TODO 1.5: Extract Q-values for states
        # Compute Q-values (batch_size x num_actions), select Q-values of actions actually taken (batch_size)
        q_values = self.net.forward(states)
        # print(type(actions), len(actions))
        # print(actions[0])
        q_values = q_values.gather(1, torch.from_numpy(np.array(actions)).unsqueeze(1).to(self.device)).squeeze(1)

        # TODO 1.5: Extract Q-values for states_
        # Compute target either using same or target network (batch_size x num_actions), calculate max (batch_size)
        if self.use_target_network:
            # TODO 1.6: Use target network for updates
            q_values_ = self.target_net.forward(states_)
        else:
            q_values_ = self.net.forward(states_)
        q_values_ = torch.max(q_values_, dim=1).values

        # TODO 1.5: Compute update target
        target_q_values = torch.tensor(rewards).to(self.device) + (self.gamma * (1 - torch.tensor(terminated).to(self.device).int()) * q_values_)

        # Calculate loss
        loss = F.mse_loss(q_values, target_q_values)
        return loss


def epsilon_by_timestep(timestep, epsilon_start=1.0, epsilon_final=0.01, frames_decay=10000):
    """Linearly decays epsilon from epsilon_start to epsilon_final in frames_decay timesteps"""

    # TODO 1.2: Implement epsilon decay function  (can be visualized with flag --plot_epsilon)
    if timestep == 0:
        return epsilon_start
    elif timestep >= frames_decay:
        return epsilon_final
    else:
        return ((timestep / frames_decay) * (epsilon_final - epsilon_start)) + epsilon_start


def parse():
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_timesteps', '-steps', type=int, default=30000)
    parser.add_argument('--replay_size', '-replay', type=int, default=10000)
    parser.add_argument('--batch_size', '-batch', type=int, default=32)
    parser.add_argument('--gamma', '-gamma', type=float, default=0.99)
    parser.add_argument('--sync_after', '-sync', type=int, default=5)
    parser.add_argument('--learning_rate', '-lr', type=float, default=0.001)
    parser.add_argument('--use_target_network', '-target', action='store_true')
    parser.add_argument('--plot_epsilon', '-plot_eps', action='store_true')
    args = parser.parse_args()
    return args


if __name__ == '__main__':

    _args = parse()

    # Plot epsilon rate over time
    if _args.plot_epsilon:
        plt.plot([epsilon_by_timestep(i) for i in range(_args.n_timesteps)])
        plt.show()

    # Train the DQN agent
    dqn = DQN(gym.make("CartPole-v1"), replay_size=_args.replay_size, batch_size=_args.batch_size, gamma=_args.gamma,
              sync_after=_args.sync_after, lr=_args.learning_rate, use_target_network=_args.use_target_network)
    dqn.learn(_args.n_timesteps)

    # Visualize the agent
    visualize_agent(gym.make("CartPole-v1", render_mode='human'), dqn)
