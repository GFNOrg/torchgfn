from __future__ import annotations

from typing import ClassVar, List, Optional, Sequence, Tuple, cast

import torch

from gfn.actions import Actions
from gfn.containers import Trajectories
from gfn.env import DiscreteEnv
from gfn.states import DiscreteStates
from gfn.utils.common import is_int_dtype

# This environment is the torchgfn implmentation of the bit sequences task presented in :Malkin, Nikolay & Jain, Moksh & Bengio, Emmanuel & Sun, Chen & Bengio, Yoshua. (2022).
# Trajectory Balance: Improved Credit Assignment in GFlowNets. https://arxiv.org/pdf/2201.13259


class BitSequenceStates(DiscreteStates):
    """A class representing states of bit sequences in a discrete state space.

    Attributes:
        word_size (ClassVar[int]): The size of each word in the bit sequence.
        words_per_seq (ClassVar[int]): The number of words per sequence.
        tensor (torch.Tensor): The tensor representing the states.
        length (torch.Tensor): The tensor representing the length of each bit sequence.
    """

    word_size: ClassVar[int]
    words_per_seq: ClassVar[int]
    length: torch.Tensor

    def __init__(
        self,
        tensor: torch.Tensor,
        length: Optional[torch.Tensor] = None,
        conditions: Optional[torch.Tensor] = None,
        debug: bool = False,
    ) -> None:
        """Initializes the BitSequenceStates object.

        Args:
            tensor: The tensor representing the states.
            length: The tensor representing the length of each bit sequence.
            conditions: The tensor representing the conditions.
            debug: If True, enable runtime guards in the parent class (not compile-friendly).
        """
        super().__init__(
            tensor,
            conditions=conditions,
            debug=debug,
        )
        if length is None:
            # Compute length from tensor: count non -1 values
            length = (tensor != -1).sum(dim=-1).long()
        assert is_int_dtype(length)
        self.length = length

    def _compute_forward_masks(self) -> torch.Tensor:
        """Computes forward masks for BitSequence states."""
        forward_masks = torch.ones(
            (*self.batch_shape, self.n_actions),
            dtype=torch.bool,
            device=self.device,
        )
        is_done = self.length == self.words_per_seq
        # When done, only exit action is allowed
        forward_masks[is_done, :-1] = False
        # When not done, exit action is not allowed
        forward_masks[~is_done, -1] = False
        return forward_masks

    def _compute_backward_masks(self) -> torch.Tensor:
        """Computes backward masks for BitSequence states."""
        backward_masks = torch.zeros(
            (*self.batch_shape, self.n_actions - 1),
            dtype=torch.bool,
            device=self.device,
        )
        is_sink = self.is_sink_state
        # For non-sink states, the valid backward action is the last action taken
        non_sink_flat = ~is_sink.flatten()
        if non_sink_flat.any():
            flat_tensor = self.tensor.view(-1, *self.state_shape)
            flat_length = self.length.view(-1)
            flat_backward_masks = backward_masks.view(-1, self.n_actions - 1)

            # Get indices of non-sink states with valid length
            non_sink_indices = torch.where(non_sink_flat)[0]
            non_sink_lengths = flat_length[non_sink_indices]

            # Only process states with length > 0
            valid_mask = non_sink_lengths > 0
            if valid_mask.any():
                valid_indices = non_sink_indices[valid_mask]
                valid_lengths = non_sink_lengths[valid_mask]
                # Get the last action for each valid state
                last_actions = flat_tensor[valid_indices, valid_lengths - 1]
                # Set the backward mask for each state
                flat_backward_masks[valid_indices, last_actions] = True
            backward_masks = flat_backward_masks.view(
                *self.batch_shape, self.n_actions - 1
            )
        return backward_masks

    def clone(self) -> BitSequenceStates:
        """Returns a clone of the current BitSequenceStates object.

        Returns:
            A clone of the current BitSequenceStates object.
        """
        return self.__class__(
            self.tensor.detach().clone(),
            self.length.detach().clone(),
            self.conditions.detach().clone() if self.conditions is not None else None,
            debug=self.debug,
        )

    def __getitem__(
        self, index: int | slice | tuple | Sequence[int] | Sequence[bool] | torch.Tensor
    ) -> BitSequenceStates:
        """Returns a subset of the BitSequenceStates object based on the given index.

        Args:
            index: The index to use for subsetting.

        Returns:
            A subset of the BitSequenceStates object.
        """
        return self.__class__(
            self.tensor[index],
            self.length[index],
            self.conditions[index] if self.conditions is not None else None,
            debug=self.debug,
        )

    def __setitem__(
        self, index: int | Sequence[int] | Sequence[bool], states: BitSequenceStates
    ) -> None:
        """Sets a subset of the BitSequenceStates object based on the given index and states.

        Args:
            index: The index to use for subsetting.
            states: The states to set.
        """
        super().__setitem__(index, states)
        self.length[index] = states.length

    def flatten(self) -> BitSequenceStates:
        """Flattens the BitSequenceStates object.

        Returns:
            The flattened BitSequenceStates object.
        """
        states = self.tensor.view(-1, *self.state_shape)
        length = self.length.view(-1)
        if self.conditions is not None:
            conditions = self.conditions.view(-1, self.conditions.shape[-1])
        else:
            conditions = None
        return self.__class__(states, length, conditions, debug=self.debug)

    def extend(self, other: BitSequenceStates, pad_with_s0: bool = False) -> None:
        r"""Extends the current BitSequenceStates object with another BitSequenceStates object.

        Args:
            other: The BitSequenceStates object to extend with. It is not modified.
            pad_with_s0: Whether to pad 2-dimensional batches with $s_0$ instead of
                $s_f$.
        """
        if (
            len(self.batch_shape) == len(other.batch_shape) == 2
            and other.batch_shape[0] < self.batch_shape[0]
        ):
            # Pad a copy of `other` here, so that its `length` is padded too.
            other = other.clone()
            other._pad_dim0(self.batch_shape[0], pad_with_s0)
        super().extend(other, pad_with_s0=pad_with_s0)
        self.length = torch.cat(
            (self.length, other.length), dim=len(self.batch_shape) - 1
        )

    def pad_dim0_with_sf(self, required_first_dim: int) -> None:
        """Extends the current BitSequenceStates object with sink states.

        Args:
            required_first_dim: The required first dimension of the extended states.
        """
        n_rows = self.batch_shape[0]
        super().pad_dim0_with_sf(required_first_dim)
        self._pad_length(self.batch_shape[0] - n_rows)

    def pad_dim0_with_s0(self, required_first_dim: int) -> None:
        """Extends the current BitSequenceStates object with initial states.

        Args:
            required_first_dim: The required first dimension of the extended states.
        """
        n_rows = self.batch_shape[0]
        super().pad_dim0_with_s0(required_first_dim)
        self._pad_length(self.batch_shape[0] - n_rows)

    def _pad_length(self, pad_count: int) -> None:
        """Pads `length` with zeros along the first batch dimension.

        Args:
            pad_count: The number of rows to add.
        """
        if pad_count <= 0:
            return
        length_pad = torch.zeros(
            pad_count,
            *self.length.shape[1:],
            dtype=self.length.dtype,
            device=self.device,
        )
        self.length = torch.cat((self.length, length_pad), dim=0)

    @classmethod
    def stack(cls, states: Sequence[BitSequenceStates]) -> BitSequenceStates:
        """Stacks a list of BitSequenceStates objects into a single BitSequenceStates object.

        Args:
            states: A list of BitSequenceStates objects.

        Returns:
            A single stacked BitSequenceStates object.
        """
        stacked_states = cast(BitSequenceStates, super().stack(states))
        stacked_states.length = torch.stack([s.length for s in states], dim=0)
        return stacked_states

    def to_str(self) -> List[str]:
        """Converts the tensor to a list of binary strings.

        The tensor is reshaped according to the state shape and then each row is
        converted to a binary string, ignoring entries with a value of -1.

        Returns:
            A list of binary strings representing the tensor.
        """
        tensor = self.tensor.view(-1, *self.state_shape)
        mask = tensor != -1

        def row_to_binary_string(row, row_mask):
            valid_entries = row[row_mask]
            return "".join(
                format(x.item(), f"0{self.word_size}b") for x in valid_entries
            )

        return [row_to_binary_string(tensor[i], mask[i]) for i in range(tensor.shape[0])]


class BitSequence(DiscreteEnv):
    """Append-only BitSequence environment.

    This environment represents a sequence of binary words and provides methods to
    manipulate and evaluate these sequences. The possible actions are adding
    binary words at once. Each binary word is represented as its decimal
    representation in both states and actions.

    Attributes:
        word_size: The size of each binary word in the sequence.
        seq_size: The total number of digits of the sequence.
        n_modes: The number of unique modes in the sequence.
        temperature: The temperature parameter for reward calculation.
        H: A tensor used to create the modes.
        device_str: The device to run the computations on ("cpu" or "cuda").
        words_per_seq: The number of words per sequence.
        modes: The set of modes written as binary.
    """

    def __init__(
        self,
        word_size: int = 4,
        seq_size: int = 120,
        n_modes: int = 60,
        temperature: float = 1.0,
        H: Optional[torch.Tensor] = None,
        device_str: str = "cpu",
        seed: int = 0,
        debug: bool = False,
    ):
        """Initializes the BitSequence environment.

        Args:
            word_size: The size of each binary word in the sequence.
            seq_size: The total number of digits of the sequence.
            n_modes: The number of unique modes in the sequence.
            temperature: The temperature parameter for reward calculation.
            H: A tensor used to create the modes.
            device_str: The device to run the computations on ("cpu" or "cuda").
            seed: The seed for the random number generator.
            debug: If True, emit States with debug guards (not compile-friendly).
        """
        assert seq_size % word_size == 0, "word_size must divide seq_size."
        self.words_per_seq: int = seq_size // word_size
        self.word_size: int = word_size
        self.seq_size: int = seq_size
        self.n_modes: int = n_modes
        self.n_actions = 2**word_size + 1
        s0 = -torch.ones(
            self.words_per_seq, dtype=torch.long, device=torch.device(device_str)
        )
        state_shape = s0.shape
        dummy_action = -torch.ones(1, dtype=torch.long)
        exit_action = (self.n_actions - 1) * torch.ones(1, dtype=torch.long)
        sf = (self.n_actions - 1) * torch.ones(
            self.words_per_seq, dtype=torch.long, device=torch.device(device_str)
        )
        super().__init__(
            self.n_actions,
            s0,
            state_shape,
            dummy_action,
            exit_action,
            sf,
            debug=debug,
        )
        self.H = H
        self.modes = self.make_modes_set(seed)  # set of modes written as binary
        self.temperature = temperature
        self.States: type[BitSequenceStates] = self.States

    def make_states_class(self) -> type[BitSequenceStates]:
        """Creates a BitSequenceStates class implementation.

        Returns:
            A BitSequenceStates class implementation.
        """
        env = self

        class BitSequenceStatesImplementation(BitSequenceStates):
            state_shape = (env.words_per_seq,)
            s0 = env.s0
            sf = env.sf
            make_random_states = env.make_random_states
            n_actions = env.n_actions
            word_size = env.word_size
            words_per_seq = env.words_per_seq

        return BitSequenceStatesImplementation

    def states_from_tensor(
        self, tensor: torch.Tensor, length: Optional[torch.Tensor] = None
    ) -> BitSequenceStates:
        """Wraps the supplied Tensor in a States instance.

        Args:
            tensor: The tensor of shape `state_shape` representing the states.
            length: The length of each state in the tensor.

        Returns:
            An instance of States.
        """
        if length is None:
            mask = tensor != -1
            length = mask.long().sum(dim=-1)
        states_instance = self.make_states_class()(
            tensor, length=length, debug=self.debug
        )
        return states_instance

    # In some cases overwritten by the user to support specific use-cases.
    def reset(
        self,
        batch_shape: int | Tuple[int] | None = None,
        sink: bool = False,
    ) -> BitSequenceStates:
        """Generates initial or sink states from batch_shape.

        Args:
            batch_shape: The shape of the batch. If None, defaults to (1,).
                If an integer is provided, it is converted to a tuple.
            sink: If True, sink state is created. Defaults to False.

        Returns:
            The initial states of the environment after reset.
        """

        if batch_shape is None:
            batch_shape = (1,)
        if isinstance(batch_shape, int):
            batch_shape = (batch_shape,)
        states = self.states_from_batch_shape(
            batch_shape=batch_shape, random=False, sink=sink
        )
        assert isinstance(states, BitSequenceStates)
        return states

    def step(self, states: BitSequenceStates, actions: Actions) -> BitSequenceStates:
        """Performs a step in the environment.

        Args:
            states: The current states.
            actions: The actions to take.

        Returns:
            The next states.
        """
        is_exit = actions.is_exit
        old_tensor = states.tensor.clone()
        old_tensor[~is_exit, states.length] = actions.tensor[~is_exit].squeeze().clone()
        old_tensor[is_exit] = torch.full_like(
            old_tensor[is_exit],
            self.n_actions - 1,
            dtype=torch.long,
            device=old_tensor.device,
        )
        return self.States(old_tensor)

    def backward_step(
        self, states: BitSequenceStates, actions: Actions
    ) -> BitSequenceStates:
        """Performs a backward step in the environment.

        Args:
            states: The current states.
            actions: The actions to take.

        Returns:
            The previous states.
        """
        if self.debug:
            assert (
                actions.tensor.squeeze()
                == states.tensor[
                    torch.arange(states.tensor.shape[0], device=states.tensor.device),
                    states.length - 1,
                ]
            ).all(), "Backward action must match the last appended token"
        old_tensor = states.tensor.clone()
        old_tensor[..., states.length - 1] = -1
        return self.States(old_tensor)

    def _step(self, states: BitSequenceStates, actions: Actions):
        """Perform a step in the environment by applying the given actions to the current states.

        Args:
            states: The current states of the environment.
            actions: The actions to be applied to the current states.

        Returns:
            The new states of the environment after applying the actions.
        """
        length = states.length.detach().clone()
        new_states = super(DiscreteEnv, self)._step(states, actions)
        assert isinstance(new_states, BitSequenceStates)
        new_states.length = length + 1
        return new_states

    def _backward_step(self, states: BitSequenceStates, actions: Actions):
        """Perform a backward step in the environment by undoing the given actions to the current states.

        Args:
            states: The current states of the environment.
            actions: The actions to be applied to the current states.

        Returns:
            The new states after performing the backward step.
        """
        length = states.length.clone()
        new_states = super(DiscreteEnv, self)._backward_step(states, actions)
        assert isinstance(new_states, BitSequenceStates)
        new_states.length = length - 1
        return new_states

    def make_modes_set(self, seed) -> torch.Tensor:
        """Generates a set of unique mode sequences based on the predefined tensor H.

        Args:
            seed: The seed for random number generation.

        Returns:
            A tensor containing the unique mode sequences.

        Raises:
            ValueError: If the number of requested modes exceeds the number of
                possible unique sequences.
        """

        if self.H is None:
            self.H = torch.tensor(
                [
                    [0, 0, 0, 0, 0, 0, 0, 0],
                    [1, 1, 1, 1, 1, 1, 1, 1],
                    [1, 1, 1, 1, 0, 0, 0, 0],
                    [0, 0, 0, 0, 1, 1, 1, 1],
                    [0, 0, 1, 1, 1, 1, 0, 0],
                ]
            )

        motif_size = int(self.H.shape[-1])
        # Modes are built by tiling `m` motifs of width `motif_size`, so they are
        # `m * motif_size` bits wide. Unless that divides evenly the modes come out
        # narrower than the states, and every reward comparison against them fails --
        # previously not here, but much later and far from the cause, as a broadcast
        # error inside log_reward. Fail at construction instead.
        if self.seq_size % motif_size != 0:
            raise ValueError(
                f"seq_size ({self.seq_size}) must be a multiple of the mode motif "
                f"width ({motif_size}); otherwise the generated modes are "
                f"{(self.seq_size // motif_size) * motif_size} bits wide and cannot be "
                f"compared against {self.seq_size}-bit states. Either pick a seq_size "
                f"that is a multiple of {motif_size}, or pass H with a motif width "
                "that divides seq_size (e.g. H of shape (n_modes, seq_size))."
            )
        m = self.seq_size // motif_size

        num_possible = self.H.shape[0] ** m
        if self.n_modes > num_possible:
            raise ValueError(
                f"Not enough unique sequences available for the set of modes: "
                f"{self.H.shape[0]} motifs over {m} slot(s) give {num_possible} "
                f"distinct sequences, but n_modes={self.n_modes} were requested."
            )

        g = torch.Generator(device=self.device)
        g.manual_seed(seed)

        unique_indices = set()
        unique_sequences = []

        while len(unique_sequences) < self.n_modes:
            candidate = tuple(
                torch.randint(0, self.H.shape[0], (m,), generator=g).tolist()
            )
            if candidate not in unique_indices:
                unique_indices.add(candidate)
                unique_sequences.append(candidate)

        indices_iter = torch.tensor(unique_sequences)
        references_iter = self.H[indices_iter].reshape(self.n_modes, -1)

        return references_iter.to(self.device)

    @staticmethod
    def integers_to_binary(tensor: torch.Tensor, k: int) -> torch.Tensor:
        """Convert a tensor of integers to their binary representation using k bits.

        Args:
            tensor: A tensor containing integers.
            k: The number of bits to use for the binary representation of each
                integer.

        Returns:
            A tensor containing the binary representation of the input integers.
        """
        assert is_int_dtype(tensor), "Tensor must contain integers"

        batch_shape = tensor.shape[:-1]
        length = tensor.shape[-1]

        # Compute binary representation for each integer using k bits.
        binary_tensor = (
            tensor.unsqueeze(-1) >> torch.arange(k - 1, -1, -1, device=tensor.device)
        ) & 1

        # Create a mask for elements that equal -1.
        # For these, we want a vector of k copies of -1.
        mask = (tensor == -1).unsqueeze(-1)  # Shape becomes (..., length, 1)
        binary_tensor = torch.where(
            mask, torch.full_like(binary_tensor, -1), binary_tensor
        )

        # Reshape so that the last dimension has length * k,
        # concatenating the k bits (or -1's) for each integer.
        result = binary_tensor.view(*batch_shape, length * k)
        return result

    @staticmethod
    def binary_to_integers(binary_tensor: torch.Tensor, k: int) -> torch.Tensor:
        """Convert a binary tensor to a tensor of integers.

        Args:
            binary_tensor: A tensor containing binary values. The tensor must be
                of type int64.
            k: The number of bits in each integer.

        Returns:
            A tensor of integers obtained from the binary tensor.
        """
        assert binary_tensor.dtype in [
            torch.int64,
            torch.long,
        ], "Binary tensor must be of type int64"
        batch_shape = binary_tensor.shape[:-1]
        length = binary_tensor.shape[-1] // k

        binary_tensor = binary_tensor.view(*batch_shape, length, k)
        powers = 2 ** torch.arange(k - 1, -1, -1, device=binary_tensor.device)
        result = (binary_tensor * powers).sum(dim=-1)
        result = torch.where(result < 0, torch.tensor(-1, device=result.device), result)
        return result

    @staticmethod
    def hamming_distance(
        candidates: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        """Compute the smallest edit distance from each candidate row to any reference row.

        Args:
            candidates: Tensor of shape `(*batch_shape, length)`.
            reference: Tensor of shape `(n_ref, length)`.

        Returns:
            Tensor of shape `(*batch_shape)` containing the smallest edit
            distance for each candidate row.
        """
        candidates_exp = candidates.unsqueeze(-2)
        reference_exp = reference.unsqueeze(0)
        distances = (candidates_exp != reference_exp).sum(dim=-1)
        min_distances = distances.min(dim=-1).values

        return min_distances

    def reward(self, final_states: BitSequenceStates):
        """Calculate the reward for the given final states.

        The reward is computed based on the Hamming distance between the binary
        representation of the final states and the predefined modes. The reward
        is then scaled using an exponential function with a temperature parameter.

        Args:
            final_states: The final states for which the reward is to be calculated.

        Returns:
            The calculated reward for the given final states.
        """

        return torch.exp(self.log_reward(final_states))

    def log_reward(self, final_states: BitSequenceStates) -> torch.Tensor:
        """Calculates the log-reward for the given final states.

        Args:
            final_states: The final states for which to calculate the log-reward.

        Returns:
            The calculated log-reward.
        """
        binary_final_states = self.integers_to_binary(
            final_states.tensor, self.word_size
        )
        edit_distance = self.hamming_distance(binary_final_states, self.modes)
        return -edit_distance / self.temperature

    def create_test_set(self, k: int, seed: int = 0) -> BitSequenceStates:
        """Create a test set by altering k times each mode a random number of bits.

        Test set of size n_modes * k.

        Args:
            k: Number of variations per mode.
            seed: Seed for reproducibility. If None, randomness is not fixed.

        Returns:
            The generated test set in the decimal representation.
        """
        g = torch.Generator(device=self.device)
        if seed is not None:
            g.manual_seed(seed)

        K = torch.randint(
            0, self.seq_size, (self.n_modes, k), generator=g, device=self.device
        )
        test_set = self.modes.repeat_interleave(k, dim=0)
        for i in range(self.n_modes * k):
            n_changes = int(K.view(-1)[i].item())
            indices = torch.randperm(self.seq_size, generator=g, device=self.device)[
                :n_changes
            ]
            test_set[i, indices] = 1 - test_set[i, indices]
        return self.states_from_tensor(
            self.binary_to_integers(test_set, k=self.word_size)
        )

    def trajectory_from_terminating_states(
        self, terminating_states_tensor: torch.Tensor
    ) -> Trajectories:
        """Generate trajectories from terminating states.

        This works because the DAG is a tree in the append-only version of
        BitSequence.

        Args:
            terminating_states_tensor: A tensor containing the terminating
                states from which to generate the trajectories. The shape of the
                tensor should be `(batch_size, words_per_seq)`.

        Returns:
            An object containing the generated trajectories.
        """
        batch_size = terminating_states_tensor.shape[0]
        list_of_states = []
        list_of_actions = []

        for i in range(self.words_per_seq + 1):
            if i > 0:
                prefix = terminating_states_tensor[:, :i].to(self.device)
            else:
                prefix = torch.empty(
                    (batch_size, 0),
                    dtype=terminating_states_tensor.dtype,
                    device=self.device,
                )

            suffix = torch.full(
                (batch_size, self.words_per_seq - i),
                -1,
                dtype=terminating_states_tensor.dtype,
                device=self.device,
            )

            new_tensor = torch.cat((prefix, suffix), dim=1)

            list_of_states.append(self.states_from_tensor(new_tensor))

        list_of_states.append(self.reset((batch_size,), sink=True))
        states = BitSequenceStates.stack(list_of_states)

        for i in range(self.words_per_seq):
            word_tensor = terminating_states_tensor[:, i].to(self.device)
            list_of_actions.append(self.actions_from_tensor(word_tensor.unsqueeze(-1)))

        list_of_actions.append(
            self.Actions.make_exit_actions((batch_size,), device=self.device)
        )
        actions = self.Actions.stack(list_of_actions)

        traj: Trajectories = Trajectories(
            self,
            states,
            actions=actions,
            terminating_idx=(self.words_per_seq + 1)
            * torch.ones(batch_size, dtype=torch.long, device=self.device),
            log_rewards=torch.zeros(batch_size, device=self.device),
        )

        return traj

    @property
    def terminating_states(self) -> BitSequenceStates:
        """Returns all terminating states of the environment."""
        list_of_integers = torch.arange(
            0, 2**self.seq_size, device=self.device
        ).unsqueeze(-1)
        binary = self.integers_to_binary(list_of_integers, self.seq_size)
        integers = self.binary_to_integers(binary, self.word_size)
        return self.states_from_tensor(
            integers,
            length=torch.full(
                (2**self.seq_size,), self.words_per_seq, device=self.device
            ),
        )

    @property
    def n_terminating_states(self) -> int:
        """Returns the number of terminating states."""
        return 2**self.seq_size

    @property
    def n_states3(self) -> int:
        """Returns the total number of states in the environment."""
        return 2 ** (self.seq_size + 1) - 1

    def true_dist(self, condition=None) -> torch.Tensor:  # condition is ignored
        """Returns the true probability mass function of the reward distribution."""
        states = self.terminating_states
        rewards = self.reward(states)
        true_dist = rewards / rewards.sum()
        return true_dist


class BitSequencePlus(BitSequence):
    """Prepend-Append version of BitSequence env.

    This environment is similar to BitSequence, but allows to prepend and append
    words to the sequence.
    """

    def __init__(
        self,
        word_size: int = 4,
        seq_size: int = 120,
        n_modes: int = 60,
        temperature: float = 1.0,
        H: Optional[torch.Tensor] = None,
        device_str: str = "cpu",
        seed: int = 0,
    ):
        """Initializes the BitSequencePlus environment.

        Args:
            word_size: The size of each binary word in the sequence.
            seq_size: The total number of digits of the sequence.
            n_modes: The number of unique modes in the sequence.
            temperature: The temperature parameter for reward calculation.
            H: A tensor used to create the modes.
            device_str: The device to run the computations on ("cpu" or "cuda").
            seed: The seed for the random number generator.
        """
        assert seq_size % word_size == 0, "word_size must divide seq_size."
        self.words_per_seq: int = seq_size // word_size
        self.word_size: int = word_size
        self.seq_size: int = seq_size
        self.n_modes: int = n_modes
        n_actions = 2 ** (word_size + 1) + 1
        s0 = -torch.ones(
            self.words_per_seq, dtype=torch.long, device=torch.device(device_str)
        )
        state_shape = s0.shape
        dummy_action = -torch.ones(1, dtype=torch.long)
        exit_action = (n_actions - 1) * torch.ones(1, dtype=torch.long)
        sf = ((n_actions - 1) // 2) * torch.ones(
            self.words_per_seq, dtype=torch.long, device=torch.device(device_str)
        )
        DiscreteEnv.__init__(
            self,
            n_actions,
            s0,
            state_shape,
            dummy_action,
            exit_action,
            sf,
        )
        self.H = H
        self.modes = self.make_modes_set(seed)  # set of modes written as binary
        self.temperature = temperature

    def make_states_class(self) -> type[BitSequenceStates]:
        """Creates a BitSequenceStates class implementation for BitSequencePlus.

        Returns:
            A BitSequenceStates class implementation with prepend-append mask logic.
        """
        env = self

        class BitSequencePlusStates(BitSequenceStates):
            state_shape = (env.words_per_seq,)
            s0 = env.s0
            sf = env.sf
            make_random_states = env.make_random_states
            n_actions = env.n_actions
            word_size = env.word_size
            words_per_seq = env.words_per_seq

            def _compute_backward_masks(self) -> torch.Tensor:
                """Computes backward masks for BitSequencePlus states.

                Allows removing from either end (prepend or append).
                """
                backward_masks = torch.zeros(
                    (*self.batch_shape, self.n_actions - 1),
                    dtype=torch.bool,
                    device=self.device,
                )
                is_sink = self.is_sink_state
                non_sink_flat = ~is_sink.flatten()
                if non_sink_flat.any():
                    flat_tensor = self.tensor.view(-1, *self.state_shape)
                    flat_length = self.length.view(-1)
                    flat_backward_masks = backward_masks.view(-1, self.n_actions - 1)

                    non_sink_indices = torch.where(non_sink_flat)[0]
                    non_sink_lengths = flat_length[non_sink_indices]

                    # Only process states with length > 0
                    valid_mask = non_sink_lengths > 0
                    if valid_mask.any():
                        valid_indices = non_sink_indices[valid_mask]
                        valid_lengths = non_sink_lengths[valid_mask]
                        valid_tensors = flat_tensor[valid_indices]

                        # Last action (remove from end)
                        last_actions = valid_tensors[
                            torch.arange(len(valid_lengths), device=self.device),
                            valid_lengths - 1,
                        ]
                        flat_backward_masks[valid_indices, last_actions] = True

                        # First action (remove from front) - shifted by (n_actions-1)//2
                        first_actions = valid_tensors[:, 0]
                        flat_backward_masks[
                            valid_indices, first_actions + (env.n_actions - 1) // 2
                        ] = True

                    backward_masks = flat_backward_masks.view(
                        *self.batch_shape, self.n_actions - 1
                    )
                return backward_masks

        return BitSequencePlusStates

    def step(self, states: BitSequenceStates, actions: Actions) -> BitSequenceStates:
        """Performs a step in the environment.

        Args:
            states: The current states.
            actions: The actions to take.

        Returns:
            The next states.
        """
        is_exit = actions.is_exit
        old_tensor = states.tensor.clone()
        append_mask = (actions.tensor < (self.n_actions - 1) // 2).squeeze()
        prepend_mask = ~append_mask
        assert states.length
        old_tensor[append_mask & ~is_exit, states.length[append_mask & ~is_exit]] = (
            actions.tensor[append_mask & ~is_exit].squeeze()
        )

        old_tensor[prepend_mask & ~is_exit, 1:] = old_tensor[
            prepend_mask & ~is_exit, :-1
        ]
        old_tensor[prepend_mask & ~is_exit, 0] = (
            actions.tensor[prepend_mask & ~is_exit].squeeze() - (self.n_actions - 1) // 2
        )

        old_tensor[is_exit] = torch.full_like(
            old_tensor[is_exit],
            self.n_actions - 1,
            dtype=old_tensor.dtype,
            device=old_tensor.device,
        )
        return self.States(old_tensor)

    def backward_step(
        self, states: BitSequenceStates, actions: Actions
    ) -> BitSequenceStates:
        """Performs a backward step in the environment.

        Args:
            states: The current states.
            actions: The actions to take.

        Returns:
            The previous states.
        """
        old_tensor = states.tensor.clone()
        remove_end_mask = (actions.tensor < (self.n_actions - 1) // 2).squeeze()
        remove_front_mask = ~remove_end_mask
        assert states.length
        old_tensor[remove_end_mask, states.length[remove_end_mask] - 1] = -1

        old_tensor[remove_front_mask, :-1] = old_tensor[remove_front_mask, 1:]

        old_tensor[remove_front_mask, -1] = -1
        return self.States(old_tensor)

    def trajectory_from_terminating_states(
        self, terminating_states_tensor: torch.Tensor
    ) -> Trajectories:
        """Generates trajectories from terminating states. Not implemented for this environment.

        Args:
            terminating_states_tensor: A tensor of terminating states.

        Raises:
            NotImplementedError: This method is not implemented for this environment.
        """
        raise NotImplementedError("Only available for append-only BitSequence.")
