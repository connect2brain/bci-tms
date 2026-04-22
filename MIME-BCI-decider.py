import time
import multiprocessing
from enum import Enum
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from mne.decoding import (
    Scaler,
    SlidingEstimator,
    Vectorizer
)
from mne.filter import filter_data
import mneflow
import numpy as np
from collections import deque
import cpp_bindings

# Define mTMS targets. 
# NOTE: Displacements (x, y), rotation_angle, and intensity MUST be defined 
# by the user based on the specific brain target for mTMS stimulation.
TARGET_C3 = [
    {
        'displacement_x': 0,
        'displacement_y': 0,
        'rotation_angle': 0,
        'intensity': 100,
        'algorithm': 'genetic',
    },
]
TARGET_C4 = [
    {
        'displacement_x': 0,
        'displacement_y': 0,
        'rotation_angle': 0,
        'intensity': 100,
        'algorithm': 'genetic',
    },
]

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
            checkpoint (bool): Whether this state is a checkpoint.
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

    def append_trial_result(self, duration, checkpoint=False):
        """
        Appends a trial result state to the sequence.

        Args:
            duration (float): Duration to display the result.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.TRIAL_RESULT.value,
            'parameter': TrialResults.TIMEOUT.value,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_robot_intro(self, duration, checkpoint=False):
        """
        Appends a robot introduction state to the sequence.

        Args:
            duration (float): Duration of the intro.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.ROBOT_INTRO.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_pulse(self, checkpoint=False):
        """
        Appends a pulse state to the sequence, used for triggering TMS.

        Args:
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.PULSE.value,
            'parameter': 0,
            'duration': 0,
            'checkpoint': checkpoint,
        })

    def append_train_classifier(self, duration, checkpoint=True):
        """
        Appends a state to train the classifier.

        Args:
            duration (float): Maximum duration for training.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.TRAIN_CLASSIFIER.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_classify(self, duration, checkpoint=False):
        """
        Appends a state to classify the current data.

        Args:
            duration (float): Duration of the classification step.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.CLASSIFY.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_iti(self, duration, checkpoint=False):
        """
        Appends an Inter-Trial Interval (ITI) state.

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
        Appends a question/block info state.

        Args:
            question_index (int): Index of the block.
            duration (float): Duration.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.QUESTION.value,
            'parameter': question_index,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_control(self, duration, checkpoint=True):
        """
        Appends a control state.

        Args:
            duration (float): Duration.
            checkpoint (bool): Whether this state is a checkpoint.
        """
        self.state_sequence.append({
            'state': States.CONTROL.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': checkpoint,
        })

    def append_break(self, duration, checkpoint=False):
        """
        Appends a series of break states (1 second each).

        Args:
            duration (int): Total duration in seconds.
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
        Appends a resting state introduction.

        Args:
            duration (float): Duration.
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
        Appends a series of finish states (1 second each).

        Args:
            duration (int): Total duration in seconds.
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
        Appends a trigger state for synchronization.
        """
        self.state_sequence.append({
            'state': States.TRIGGER.value,
            'parameter': 0,
            'duration': 0,
            'checkpoint': False,
        })

    def append_robot_move_home(self, duration):
        """
        Appends a state to move the robot to the home position.

        Args:
            duration (float): Duration of the movement.
        """
        self.state_sequence.append({
            'state': States.ROBOT_MOVE_HOME.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': False,
        })

    def append_robot_move(self, duration):
        """
        Appends a state to move the robot to a target position.

        Args:
            duration (float): Duration of the movement.
        """
        self.state_sequence.append({
            'state': States.ROBOT_MOVE.value,
            'parameter': 0,
            'duration': duration,
            'checkpoint': False,
        })

    # State-related methods.
    def update_state(self, current_time):
        """
        Checks if the current state has expired and advances to the next state if so.

        Args:
            current_time (float): Current experiment time.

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
        Jumps to a specific state index.

        Args:
            state_index (int): Target state index.
            current_time (float): Current experiment time.
        """
        self.current_state_index = state_index
        self.current_state = self.state_sequence[state_index]

        self.current_state_start_time = current_time

    def go_to_next_checkpoint(self, current_time):
        """
        Advances to the next available checkpoint state.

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
        Sets a parameter for the next state in the sequence.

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
            duration (float): New duration.
        """
        self.current_state['duration'] = duration

    def end_state(self):
        """
        Immediately ends the current state.
        """
        self.current_state['duration'] = 0


class ClassifierOutput(Enum):
    RIGHT = 2
    LEFT = 1
    NOTHING = 0


class Classifier:
    """
    Handles the loading and execution of the BCI classification model.
    """
    def __init__(self):
        """
        Initializes the Classifier and loads the pre-trained model.
        """
        self.training_process = None
        self.model = self.initialize_decoder()
        self.list_of_classification = []

    def initialize_decoder(self):
        """
        Loads the pre-trained model using mneflow.

        Returns:
            The loaded model instance.
        """
        path = '/app/projects/MI-bci/decider/models/'
        data_id = 'varcnn_ME_sub6_online_2'

        meta = mneflow.utils.load_meta(path + data_id)
        meta.model_specs['model_path'] = '/app/projects/MI-bci/decider/'
        meta.data['path'] = '/app/projects/MI-bci/decider/'
        model = meta.restore_model()
        return model

    def classify(self, eeg_samples, sampling_frequency):
        """
        Preprocesses EEG samples and predicts the movement type.

        Args:
            eeg_samples: Raw EEG data for the trial.
            sampling_frequency (float): Data sampling frequency.

        Returns:
            ClassifierOutput: The predicted movement class.
        """
        preprocessed = preprocess(eeg_samples, sampling_frequency)

        prediction = self.model.predict_sample(preprocessed)

        if prediction == 0:
            print("output: RIGHT")
            self.list_of_classification.append(ClassifierOutput.RIGHT)
            return ClassifierOutput.RIGHT
        elif prediction == 1:
            print("output: LEFT")
            self.list_of_classification.append(ClassifierOutput.LEFT)
            return ClassifierOutput.LEFT
        else:
            print("output: NOTHING")
            self.list_of_classification.append(ClassifierOutput.NOTHING)
            return ClassifierOutput.NOTHING

    def __getstate__(self):
        """
        Removes non-pickleable attributes for multiprocessing.

        Returns:
            dict: The modified object state.
        """
        self_dict = self.__dict__.copy()
        del self_dict['pool']
        return self_dict


def preprocess(eeg_samples, sampling_frequency, target_sfreq=125, eps=1e-12):
    """
    Applies standard preprocessing steps to EEG data: filtering, downsampling,
    referencing, and normalization.

    Args:
        eeg_samples: Raw EEG data.
        sampling_frequency (float): Original sampling frequency.
        target_sfreq (float): Target sampling frequency after downsampling.
        eps (float): Small value to avoid division by zero during normalization.

    Returns:
        np.ndarray: Preprocessed EEG data.
    """
    # Ensure array and at least 3D: (epochs, channels, time)
    eeg_samples = np.asarray(eeg_samples)
    if eeg_samples.ndim == 1:
        eeg_samples = eeg_samples[None, None, :]  # (1, 1, time)
    elif eeg_samples.ndim == 2:
        # Assumes (channels, time). If your input is (time, channels), use: eeg_samples = eeg_samples.T[None, ...]
        eeg_samples = eeg_samples[None, ...]  # (1, channels, time)
    elif eeg_samples.ndim != 3:
        raise ValueError("eeg_samples must be 1D, 2D, or 3D (epochs, channels, time)")

    # Bandpass filter (last axis is time)
    filtered_data = filter_data(
        eeg_samples, sfreq=sampling_frequency,
        l_freq=0.1, h_freq=70.0, method='iir', verbose=False
    )

    # Downsample by integer factor
    ds = int(round(sampling_frequency / target_sfreq))
    if not np.isclose(sampling_frequency / ds, target_sfreq):
        raise ValueError(
            f"sampling_frequency={sampling_frequency} not an integer multiple of target_sfreq={target_sfreq}")
    downsampled_data = filtered_data[:, :, ::ds]

    # Average reference across channels (axis=1)
    average_ref_data = downsampled_data - np.mean(downsampled_data, axis=1, keepdims=True)

    # Normalize: subtract mean over time (per channel), divide by std over channels+time (per epoch)
    mean_over_time = average_ref_data.mean(axis=2, keepdims=True)  # (epochs, channels, 1)
    std_over_chs_time = average_ref_data.std(axis=(1, 2), keepdims=True)  # (epochs, 1, 1)
    normalized = (average_ref_data - mean_over_time) / (std_over_chs_time + eps)

    # Return shape (time, channels) for single epoch; else (epochs, time, channels)
    if normalized.shape[0] == 1:
        out = normalized[0].T  # (channels, time) -> (time, channels)
    else:
        out = np.transpose(normalized, (0, 2, 1))  # (epochs, time, channels)

    return out


class Decider:
    """
    Main controller for the online BCI experiment. Manages real-time data
    processing, state machine transitions, and TMS/robot integration.
    """
    NUMBER_OF_TRIALS = 10
    NUMBER_OF_EPOCHS = NUMBER_OF_TRIALS * 3
    UPPER_LIMIT_OF_TRAINING_DURATION = 500  # seconds
    BREAK_DURATION = 20
    LONG_BREAK_DURATION = 120
    TRIAL_DURATION = 2.008 #in seconds
    INTRO_DURATION = 6
    ARROW_DURATION = 1
    RESTING_INTRO_DURATION = 6
    RESTING_DURATION = 120
    TOTAL_NUMBER_OF_BLOCKS = 20 ##CHECK HERE
    MINIMUM_DELAY_BEFORE_PULSE = 0.050

    def __init__(self, num_of_eeg_channels, num_of_emg_channels, sampling_frequency):
        """
        Initializes the Decider with necessary buffers, state machine, and classifier.

        Args:
            num_of_eeg_channels (int): Number of EEG channels.
            num_of_emg_channels (int): Number of EMG channels.
            sampling_frequency (float): Data sampling frequency.
        """
        self.num_of_eeg_channels = num_of_eeg_channels
        self.num_of_emg_channels = num_of_emg_channels
        self.sampling_frequency = sampling_frequency
        self.current_eeg_buffer = np.zeros(
            (self.num_of_eeg_channels, int(self.TRIAL_DURATION * self.sampling_frequency)))
        self.last_full_eeg_buffer = np.zeros(
            (self.num_of_eeg_channels, int(self.TRIAL_DURATION * self.sampling_frequency)))
        self.training_set = np.zeros(
            (self.NUMBER_OF_EPOCHS * 3, self.num_of_eeg_channels, int(self.TRIAL_DURATION * self.sampling_frequency)))
        self.calibration_labels = np.concatenate(
            [np.zeros(self.NUMBER_OF_EPOCHS), np.ones(self.NUMBER_OF_EPOCHS), 2 * np.ones(self.NUMBER_OF_EPOCHS)])
        np.random.shuffle(self.calibration_labels)
        self.eeg_buffer_index = 0
        self.current_epoch = 0

        # Initialize state.
        self.sample_count = 0
        self.current_state_index = None
        self.current_state = None
        self.current_state_start_time = None
        self.last_state = None
        self.last_parameter = None
        self.last_trial_result = TrialResults.NOTHING.value

        # Initialize mTMS targets.
        self.targets = [TARGET_C3, TARGET_C4]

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
                'move': Trials.RIGHT_MI,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_left = [
            {
                'move': Trials.LEFT_MI,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_right_ME = [
            {
                'move': Trials.RIGHT_ME,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_left_ME = [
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
        self.trial_MI = [
            {
                'move': Trials.RIGHT_MI,
                'intro': TrialIntros.RIGHT,
                'duration': self.TRIAL_DURATION,
            },
            {
                'move': Trials.LEFT_MI,
                'intro': TrialIntros.LEFT,
                'duration': self.TRIAL_DURATION,
            },
            {
                'move': Trials.NOTHING,
                'intro': TrialIntros.NOTHING,
                'duration': self.TRIAL_DURATION,
            },
        ]
        self.trial_ME = [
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

        # Create the classifier.
        self.classifier = Classifier()

        self.warm_up_rounds = 2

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
        Builds the entire online experimental protocol sequence.
        """
        state_factory = StateFactory()
        state_factory.append_trigger()
        state_factory.append_welcome()

        state_factory.append_trial_intro(TrialIntros.MOVE_WITH_ARROW, duration=self.INTRO_DURATION)
        for i in range(self.NUMBER_OF_TRIALS):
            np.random.shuffle(self.trial_ME)
            for j in range(len(self.trial_ME)):
                state_factory.append_robot_move_home(duration=1)
                for w in range(3):
                    state_factory.append_trial_intro(self.trial_ME[j]['intro'], duration=self.ARROW_DURATION)
                    state_factory.append_trigger()
                    state_factory.append_trial([self.trial_ME[j]])
                    state_factory.append_classify(duration=0)
                state_factory.append_trial_result(duration=0, checkpoint=False)
                state_factory.append_robot_move(duration=1)
                state_factory.append_robot_intro(duration=1)
                state_factory.append_pulse()
            state_factory.append_break(duration=self.BREAK_DURATION/10)

        state_factory.append_finish(duration=10)
        # Store the state sequence.
        self.state_factory = state_factory

    def _send_pulse(self, current_time, condition):
        """
        Prepares a TMS pulse trial based on the classification result.

        Args:
            current_time (float): Current experiment time.
            condition: Classification result (RIGHT, LEFT, or NOTHING).

        Returns:
            dict or None: TMS trial configuration.
        """
        first_time = current_time + self.MINIMUM_DELAY_BEFORE_PULSE
        delay = np.round(np.random.uniform(1, 3), 2)
        second_time = first_time + delay

        if condition == TrialResults.RIGHT.value: # C3
            TARGET = TARGET_C3

        elif condition == TrialResults.LEFT.value: # C4
            TARGET = TARGET_C4
        else:
            return

        trial = {
            'targets': TARGET,
            'pulse_times': [first_time],
            'triggers': [
                {'enabled': True, 'delay': 0.0},
                {'enabled': True, 'delay': 0.0},
            ],
        }
        print("SEND PULSE")
        return {
            'trial': trial
        }

    def process(self, current_time, timestamps, valid_samples, eeg_buffer, emg_buffer, current_sample_index,
                ready_for_trial, is_trigger, is_event, event_type, coil_at_target):
        """
        Main processing loop for real-time BCI operation.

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
            coil_at_target (bool): Whether the TMS coil is at the target.

        Returns:
            dict or None: Control commands for stimuli, triggers, robot, or TMS.
        """

        if not ready_for_trial:
            return

        wall_ts = time.time_ns() / 1e9
        time_str = str(round(current_time, 4))

        classification_duration = ""

        # Handle finishing PULSE
        if self.last_state:
            state_name = States(self.last_state).name
            parameter_str = str(self.last_parameter)

        if self.last_state == States.PULSE.value:
            if not coil_at_target:
                return # Wait for coil
            self.last_state = None
            self.last_parameter = None
            if not getattr(self, "trial_has_valid_result", False):
                return

            self.file.write(
                f"{wall_ts:.6f},{time_str},{state_name},{States.PULSE.value},"
                f"{parameter_str},{self.last_parameter},{self.last_trial_result},"
                f"{classification_duration}\n"
            )
            self.file.flush()
            return self._send_pulse(current_time, self.last_trial_result)

        # Update state
        current_state, changed = self.state_factory.update_state(current_time)
        if current_state is None:
            return

        state = current_state['state']
        parameter = current_state['parameter']
        duration = current_state['duration']

        self.last_state = state
        self.last_parameter = parameter

        # Handle PULSE
        if state == States.PULSE.value:
            if not coil_at_target:
                return # Wait for coil
            self.last_state = None
            self.last_parameter = None

            if self.last_trial_result == ClassifierOutput.NOTHING.value:
                return

            self.file.write(
                f"{wall_ts:.6f},{time_str},{States(state).name},{state},"
                f"{parameter},{parameter},{self.last_trial_result},"
                f"{classification_duration}\n"
            )
            self.file.flush()
            return self._send_pulse(current_time, self.last_trial_result)

        if state == States.TRIGGER.value:
            return {'timed_trigger': current_time}

        # Collect EEG
        if state == States.TRIAL.value:
            self.current_eeg_buffer[:, self.eeg_buffer_index] = eeg_buffer[0, :]
            self.eeg_buffer_index += 1

            if self.eeg_buffer_index == self.current_eeg_buffer.shape[1]:
                self.eeg_buffer_index = 0
                self.last_full_eeg_buffer = self.current_eeg_buffer
                self.current_epoch += 1

        # === CLASSIFY (MEASURE EXECUTION TIME) ===
        if state == States.CLASSIFY.value and changed:
            start_ns = time.perf_counter_ns()

            classification_result = self.classifier.classify(
                self.last_full_eeg_buffer, self.sampling_frequency
            )

            end_ns = time.perf_counter_ns()
            classification_duration = (end_ns - start_ns) / 1e9

            self.classification_duration = classification_duration

            print(
                f"Classifier output: {classification_result.name} "
                f"(took {classification_duration:.6f} s)"
            )

        if not changed:
            return

        state_name = States(state).name
        parameter_str = ""

        if state == States.ROBOT_MOVE_HOME.value:
            parameter_str = TrialResults(parameter).name
            coil_target = "Home"

            self.file.write(
                f"{wall_ts:.6f},{time_str},{state_name},{state},"
                f"{parameter_str},{parameter},{coil_target},"
                f"{classification_duration}\n"
            )
            self.file.flush()
            return {'coil_target': coil_target}

        if state == States.ROBOT_MOVE.value:
            if self.last_trial_result == TrialResults.RIGHT.value:
                coil_target = "C3"
            elif self.last_trial_result == TrialResults.LEFT.value:
                coil_target = "C4"
            else:
                coil_target = "Home"

            self.file.write(
                f"{wall_ts:.6f},{time_str},{state_name},{state},"
                f"{parameter_str},{parameter},{coil_target},"
                f"{classification_duration}\n"
            )
            self.file.flush()
            return {'coil_target': coil_target}

        if state == States.TRIAL_INTRO.value:
            parameter_str = TrialIntros(parameter).name

        if state == States.TRIAL.value:
            parameter_str = Trials(parameter).name

        if state == States.TRIAL_RESULT.value:
            if len(self.classifier.list_of_classification) == 0:
                self.last_trial_result = TrialResults.NOTHING.value
            else:
                vals = [co.value for co in self.classifier.list_of_classification]
                values, counts = np.unique(vals, return_counts=True)
                self.last_trial_result = int(values[np.argmax(counts)])

            self.trial_has_valid_result = (
                self.last_trial_result != TrialResults.NOTHING.value
            )
            print(f"FINAL VOTE: {TrialResults(self.last_trial_result).name}")
            parameter = self.last_trial_result
            parameter_str = TrialResults(self.last_trial_result).name
            self.state_factory.set_state_parameter_for_next_state(self.last_trial_result)
            self.classifier.list_of_classification = []

        if state == States.ROBOT_INTRO.value:
            parameter_str = TrialResults(parameter).name
            self.state_factory.set_state_parameter_for_next_state(parameter)

        if state == States.CLASSIFY.value:
            parameter = classification_result.value
            parameter_str = classification_result.name

        # === FINAL CSV WRITE ===
        self.file.write(
            f"{wall_ts:.6f},{time_str},{state_name},{state},"
            f"{parameter_str},{parameter},{classification_duration}\n"
        )
        self.file.flush()

        return {
            'sensory_stimuli': [{
                'time': current_time,
                'type': state,
                'parameters': {
                    'duration': duration,
                    'text': parameter_str,
                    'parameter': parameter
                }
            }]
        }