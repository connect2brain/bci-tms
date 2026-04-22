import time
import multiprocessing
from enum import Enum
import numpy as np
from collections import deque
import cpp_bindings


# Override Python's native print() function.
def print(x):
    """
    Overrides the native print function to log messages using cpp_bindings.
    
    Args:
        x: The object to be printed/logged.
    """
    cpp_bindings.log(str(x))


# NOTE: The following Enum classes (States, TrialIntros, Trials, TrialResults) 
# MUST be identical in both the decider and the presenter to ensure correct communication.

class States(Enum):
    WELCOME = "WELCOME"
    BREAK = "BREAK"
    TRIAL_INTRO = "TRIAL_INTRO"
    TRIAL = "TRIAL"
    TRIAL_RESULT = "TRIAL_RESULT"
    ITI = "ITI"
    QUESTION = "QUESTION"
    RESTING_STATE = "RESTING_STATE"
    FINISH = "FINISH"
    CLASSIFY = "CLASSIFY"
    TRAIN_CLASSIFIER = "TRAIN_CLASSIFIER"
    CONTROL = "CONTROL"
    TRIGGER = "TRIGGER"
    ROBOT_INTRO = "ROBOT_INTRO"
    PULSE = "PULSE"
    ROBOT_MOVE_HOME = "ROBOT_MOVE_HOME"
    ROBOT_MOVE = "ROBOT_MOVE"


class TrialIntros(Enum):
    MOVE_RIGHT = 2
    MOVE_LEFT = 1
    MOVE_NOTHING = 0
    IMAGINE_WITH_ARROW = 3
    MOVE_WITH_ARROW = 4
    RIGHT = 5
    LEFT = 6
    NOTHING = 7

class Trials(Enum):
    RIGHT_MI = 0
    LEFT_MI = 1
    NOTHING = 2
    RIGHT_ME = 3
    LEFT_ME = 4

class TrialResults(Enum):
    RIGHT = 2
    LEFT = 1
    NOTHING = 0
    TIMEOUT = 3


class StateFactory:
    """
    A factory class to manage and build the sequence of states for the BCI experiment.
    """
    WELCOME_DURATION = 4.0

    def __init__(self):
        """
        Initializes the StateFactory with an empty state sequence and resets state tracking.
        """
        self.state_sequence = []

        self.current_state_index = None
        self.current_state = None
        self.current_state_start_time = None

    # State sequence-related methods.
    def append_welcome(self, checkpoint=False):
        """
        Appends a welcome state to the sequence.

        Args:
            checkpoint (bool): Whether this state is a checkpoint for navigation.
        """
        self.state_sequence.append({
            'state': States.WELCOME.value,
            'parameter': 0,
            'duration': self.WELCOME_DURATION,
            'checkpoint': checkpoint,
        })

    def append_trial_intro(self, trial_intro, duration, checkpoint=False):
        """
        Appends a trial introduction state to the sequence.

        Args:
            trial_intro (TrialIntros): The type of trial introduction.
            duration (float): Duration of the intro.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.TRIAL_INTRO.value,
            'parameter': trial_intro.value,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_trial(self, moves, checkpoint=False):
        """
        Appends one or more trial states to the sequence.

        Args:
            moves (list): List of dictionaries containing 'move' (Trials enum) and 'duration'.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        for move in moves:
            self.state_sequence.append({
                'state': States.TRIAL.value,
                'parameter': move['move'].value,
                'duration': move['duration'],
                'checkpoint': checkpoint,
            })

    def append_iti(self, duration, checkpoint=False):
        """
        Appends an Inter-Trial Interval (ITI) state to the sequence.

        Args:
            duration (float): Duration of the ITI.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.ITI.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_question(self, question_index, duration, checkpoint=True):
        """
        Appends a question/block info state to the sequence.

        Args:
            question_index (int): Index of the question or block.
            duration (float): Duration to display.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.QUESTION.value,
            'parameter': question_index,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_break(self, duration, checkpoint=False):
        """
        Appends a series of break states (1 second each) to form a longer break.

        Args:
            duration (int): Total duration of the break in seconds.
            checkpoint (bool): Whether these states are checkpoints.
        """
        while duration >= 0:
            self.state_sequence.append({
                'state': States.BREAK.value,
                'parameter': duration,
                'duration': 1,
                'checkpoint': checkpoint,
            })
            duration -= 1

    def append_resting_state_intro(self, duration, checkpoint=False):
        """
        Appends a resting state introduction to the sequence.

        Args:
            duration (float): Duration of the intro.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.RESTING_STATE.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_finish(self, duration, checkpoint=True):
        """
        Appends a series of finish states (1 second each) to the sequence.

        Args:
            duration (int): Total duration of the finish state in seconds.
            checkpoint (bool): Whether these states are checkpoints.
        """
        while duration >= 0:
            self.state_sequence.append({
                'state': States.FINISH.value,
                'parameter': duration,
                'duration': 1,
                'checkpoint': checkpoint,
            })
            duration -= 1

    def append_trigger(self):
        """
        Appends a trigger state to the sequence. Used for synchronization.
        """
        self.state_sequence.append({
            'state': States.TRIGGER.value,
            'parameter': 0,
            'duration': 0,
            'checkpoint': False,
        })

    # State-related methods.
    def update_state(self, current_time):
        """
        Checks if the current state has expired and advances to the next state if so.

        Args:
            current_time (float): The current experiment time.

        Returns:
            tuple: (current_state dictionary, changed boolean)
        """
        changed = self.current_state is None or current_time - self.current_state_start_time >= self.current_state['duration']

        if changed:
            self.current_state_start_time = current_time

            self.current_state_index = self.current_state_index + 1 if self.current_state_index is not None else 0
            if self.current_state_index >= len(self.state_sequence):
                print("Reached the end of the state sequence.")
                return None, False

            self.current_state = self.state_sequence[self.current_state_index]

        return self.current_state, changed

    def go_to_state(self, state_index, current_time):
        """
        Jumps to a specific state in the sequence.

        Args:
            state_index (int): Index of the state to jump to.
            current_time (float): Current experiment time.
        """
        self.current_state_index = state_index
        self.current_state = self.state_sequence[state_index]

        self.current_state_start_time = current_time

    def go_to_next_checkpoint(self, current_time):
        """
        Advances the sequence to the next available checkpoint state.

        Args:
            current_time (float): Current experiment time.
        """
        for i in range(self.current_state_index + 1, len(self.state_sequence)):
            if self.state_sequence[i]['checkpoint']:
                # A bit hacky: where does i - 1 come from?
                self.go_to_state(i - 1, current_time)
                break

    def set_state_parameter_for_next_state(self, parameter):
        """
        Sets a parameter for the state immediately following the current one.

        Args:
            parameter: The parameter value to set.
        """
        self.state_sequence[self.current_state_index + 1]['parameter'] = parameter

    def set_state_parameter(self, parameter):
        """
        Sets a parameter for the current state.

        Args:
            parameter: The parameter value to set.
        """
        self.current_state['parameter'] = parameter

    def set_state_duration(self, duration):
        """
        Overrides the duration of the current state.

        Args:
            duration (float): New duration for the state.
        """
        self.current_state['duration'] = duration

    def end_state(self):
        """
        Immediately ends the current state by setting its duration to 0.
        """
        self.current_state['duration'] = 0


class ClassifierOutput(Enum):
    RIGHT = 0
    LEFT = 1
    NOTHING = 2


class Decider:
    """
    Main logic controller for the BCI experiment. Manages state transitions,
    data collection, and experimental parameters.
    """
    NUMBER_OF_TRIALS = 10
    NUMBER_OF_EPOCHS = NUMBER_OF_TRIALS * 3
    UPPER_LIMIT_OF_TRAINING_DURATION = 500  # seconds
    BREAK_DURATION = 20
    LONG_BREAK_DURATION = 120
    TRIAL_DURATION = 1.5 #in seconds
    INTRO_DURATION = 6
    ARROW_DURATION = 1
    RESTING_INTRO_DURATION = 6
    RESTING_DURATION = 120
    TOTAL_NUMBER_OF_BLOCKS = 20
    TOTAL_NUMBER_OF_BLOCKS_FOR_TRAINING = 5

    def __init__(self, num_of_eeg_channels, num_of_emg_channels, sampling_frequency):
        """
        Initializes the Decider, sets up buffers, and prepares the state sequence.

        Args:
            num_of_eeg_channels (int): Number of EEG channels.
            num_of_emg_channels (int): Number of EMG channels.
            sampling_frequency (float): Sampling frequency of the data.
        """
        self.num_of_eeg_channels = num_of_eeg_channels
        self.num_of_emg_channels = num_of_emg_channels
        self.sampling_frequency = sampling_frequency
        self.current_eeg_buffer = np.zeros((self.num_of_eeg_channels, int(self.TRIAL_DURATION * self.sampling_frequency)))
        self.last_full_eeg_buffer = np.zeros((self.num_of_eeg_channels, int(self.TRIAL_DURATION * self.sampling_frequency)))
        self.training_set = np.zeros((self.NUMBER_OF_EPOCHS*3, self.num_of_eeg_channels, int(self.TRIAL_DURATION * self.sampling_frequency)))
        self.eeg_buffer_index = 0
        self.current_epoch = 0

        # Initialize state.
        self.sample_count = 0
        self.current_state_index = None
        self.current_state = None
        self.current_state_start_time = None

        # Not using mTMS; so not targets.
        self.targets = []

        # Open a file with the current timestamp formatted as %Y-%m-%d-%H-%M-%S. Append a path
        path = '../eeg_recorder/preprocessed/'
        filename = time.strftime("%Y-%m-%d-%H-%M-%S") + "_triggers.txt"

        self.file = open(path + filename, "w")

        # Configure the length of sample window.
        self.sample_window = [0, 0]
        self.process_on_trigger = False
        self.processing_interval_in_samples = 1


        # Define trial
        self.trial_right = [
            {
                'move': Trials.RIGHT_ME,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_left = [
            {
                'move': Trials.LEFT_ME,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_nothing = [
            {
                'move': Trials.NOTHING,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_resting_state = [
            {
                'move': Trials.NOTHING,
                'duration': self.RESTING_DURATION,
            },
        ]
        self.trial = [
            {
                'move': Trials.RIGHT_ME,
                'intro': TrialIntros.RIGHT,
                'duration': self.TRIAL_DURATION,
            },
            {
                'move': Trials.LEFT_ME,
                'intro': TrialIntros.LEFT,
                'duration': self.TRIAL_DURATION,
            },
            {
                'move': Trials.NOTHING,
                'intro': TrialIntros.NOTHING,
                'duration': self.TRIAL_DURATION,
            },
        ]

         # Create the state sequence.
        self.create_state_sequence()

    def get_configuration(self):
        """
        Returns the initial configuration for the decider.

        Returns:
            dict: Configuration parameters.
        """
        return {
            'processing_interval_in_samples': 1,  # Process once per second
            'process_on_trigger': False,
            'sample_window': [0, 0],
            'events': [],
            'sensory_stimuli': [],
        }

    def create_state_sequence(self):
        """
        Builds the entire experimental protocol sequence using StateFactory.
        """
        state_factory = StateFactory()
        state_factory.append_trigger()
        state_factory.append_welcome()

        state_factory.append_trial_intro(TrialIntros.MOVE_WITH_ARROW, duration=self.INTRO_DURATION)
        for question_index in range(self.TOTAL_NUMBER_OF_BLOCKS):
            state_factory.append_question(question_index, duration=3.0)
            for i in range(self.NUMBER_OF_TRIALS):
                np.random.shuffle(self.trial)
                for j in range(len(self.trial)):
                    state_factory.append_trial_intro(self.trial[j]['intro'], duration=self.ARROW_DURATION)
                    state_factory.append_trigger()
                    state_factory.append_trial([self.trial[j]])
                    state_factory.append_iti(duration=np.round(np.random.uniform(1,3),2))
            if question_index == 4 or question_index == 9 or question_index == 14:
                state_factory.append_break(duration=self.LONG_BREAK_DURATION)
            else:
                state_factory.append_break(duration=self.BREAK_DURATION)

        state_factory.append_resting_state_intro(duration=self.RESTING_INTRO_DURATION)
        state_factory.append_trigger()
        state_factory.append_trial(self.trial_resting_state)
        
        state_factory.append_finish(duration=10)

        # Store the state sequence.
        self.state_factory = state_factory

    def process(self, current_time, timestamps, valid_samples, eeg_buffer, emg_buffer, current_sample_index, ready_for_trial, is_trigger, is_event, event_type, coil_at_target):
        """
        Processes incoming EEG/EMG data, updates experimental state, and manages triggers.

        Args:
            current_time (float): Current experiment time.
            timestamps: Data timestamps.
            valid_samples: Number of valid samples in the buffers.
            eeg_buffer: Buffer containing EEG data.
            emg_buffer: Buffer containing EMG data.
            current_sample_index: Index of the current sample.
            ready_for_trial: Flag indicating system readiness.
            is_trigger (bool): Whether a trigger was received.
            is_event (bool): Whether an event occurred.
            event_type: Type of event.
            coil_at_target: TMS coil status.

        Returns:
            dict or None: Sensory stimuli or timed triggers to be executed.
        """
        # Update the current state if needed.
        current_state, changed = self.state_factory.update_state(current_time)
        if current_state is None:
            return

        state = current_state['state']
        parameter = current_state['parameter']
        duration = current_state['duration']

        if state == States.TRIGGER.value:
            return {
                'timed_trigger': current_time,
                }

        # For debugging: during a trial, print the current sound being played. A similar approach can be used to
        # branch the code based on the current state.
        if state == States.TRIAL.value:
            # Collect data during these samples.
            self.current_eeg_buffer[:, self.eeg_buffer_index] = eeg_buffer[0, :]
            self.eeg_buffer_index += 1

            # If full, move to the next epoch.
            if self.eeg_buffer_index == self.current_eeg_buffer.shape[1]:
                # The trails counter includes the resting state trials (120).
                print("Running trial " + str(self.current_epoch) + "/" + str((self.NUMBER_OF_EPOCHS*(self.TOTAL_NUMBER_OF_BLOCKS))))
                self.eeg_buffer_index = 0
                if self.current_epoch < self.NUMBER_OF_EPOCHS*3:
                    print("Collected data for training " + str(self.current_epoch))
                    self.training_set[self.current_epoch, :, :] = self.current_eeg_buffer
                self.last_full_eeg_buffer = self.current_eeg_buffer
                self.current_epoch += 1

        # Only send a sensory stimulus to the presenter if the state has changed.
        if not changed:
            return

        # Before sending the trigger, write the timestamp and the new state name and parameter into the file in csv format.
        state_name = States(state).name

        parameter_str = ''

        # If state is trial intro, translate parameter into a string.
        if state == States.TRIAL_INTRO.value:
            parameter_str = TrialIntros(parameter).name

        # If state is trial, translate parameter into a string.
        if state == States.TRIAL.value:
            parameter_str = Trials(parameter).name

        time_str = str(round(current_time, 4))

        self.file.write(time_str + "," + state_name + "," + str(state) + "," + parameter_str + "," + str(parameter) + "\n")
        self.file.flush()

        return {
            'sensory_stimuli': [{
                'time': current_time,
                'type': state,
                'parameters': {'duration': duration,
                               'text': parameter_str,
                               'parameter': parameter},
            }]
        }