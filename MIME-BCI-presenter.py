import cpp_bindings

# Override Python's native print() function.
def print(x):
    """
    Overrides the native print function to log messages using cpp_bindings.
    
    Args:
        x: The object to be printed/logged.
    """
    cpp_bindings.log(str(x))

import os
import time
print("importing psychopy")
from psychopy import visual, core, monitors
print("importing psychopy: done")
from psychopy.constants import (NOT_STARTED, STARTED, FINISHED)
import numpy as np
from enum import Enum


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


class Presenter:
    """
    Handles the visual presentation of the BCI experiment using PsychoPy.
    """
    def __init__(self):
        """
        Initializes the Presenter, gets available monitors, and sets up visuals.
        """
        print("Initializing presenter")
        self.monitors = monitors.getAllMonitors()
        print("Available monitors: {}".format(self.monitors))
        self.initialize_visuals()

        pass

    def initialize_visuals(self):
        """
        Sets up the PsychoPy window and initializes all visual elements like text,
        crosses, and arrows used during the experiment.
        """
        scale_factor = 10

        self.win = visual.Window(
            size=[2560, 1440],
            allowGUI=False,
            monitor='testMonitor',
            fullscr=False,
            screen=1,
            color=[0.07059, 0.40392, 0.290196],  # green screen
            colorSpace='rgb', blendMode='avg', useFBO=True,
            units='pix'
        )
        self.win.mouseVisible = False

        self.text_element = visual.TextStim(
            self.win,
            text="",
            autoDraw=False,
            color=[255, 255, 255],
            height=150,
            wrapWidth=1200,
        )

        self.cross_element = visual.ShapeStim(
            self.win,
            vertices='cross',
            size=(15*5, 15*5),
            ori=0.0, pos=(0, 0),
            anchor='center',
            lineWidth=0.25,
            colorSpace='rgb',
            lineColor='white',
            fillColor='white',
            opacity=None,
            depth=-1.0,
            interpolate=True
        )

        # Initialize shape for left arrow.
        vertices_leftarrow = (np.array([(-30, 0), (15, 15), (15, -15)])*scale_factor).tolist()
        self.leftarrow = visual.ShapeStim(
            self.win,
            vertices=vertices_leftarrow,
            fillColor='green',
            lineColor='green',
            autoDraw=False
        )

        # Initialize shape for right arrow.
        vertices_rightarrow = (np.array([(30, 0), (-15, 15), (-15, -15)])*scale_factor).tolist()
        self.rightarrow = visual.ShapeStim(
            self.win,
            vertices=vertices_rightarrow,
            fillColor='green',
            lineColor='green',
            autoDraw=False
        )

        # Initialize shape for up arrow.
        vertices_uparrow = (np.array([(-15, 30), (15, 30), (-15, -30), (15, -30)])*scale_factor).tolist()
        self.uparrow = visual.ShapeStim(
            self.win,
            vertices=vertices_uparrow,
            fillColor='darkkhaki',
            lineColor='darkkhaki',
            autoDraw=False
        )

    def __del__(self):
        """
        Cleans up by closing the PsychoPy window.
        """
        self.win.close()

    # State processing methods.
    def process_welcome(self, state, parameters, duration):
        """
        Displays the welcome message.

        Args:
            state: Current state.
            parameters: Dictionary of parameters.
            duration: Duration to display.
        """
        print("Welcome started")

        text = 'Welcome. The measurement will start in a moment.'
        self.text_element.setText(text)
        self.text_element.draw()

        self.win.flip()

        return True

    def process_break(self, state, parameters, duration):
        """
        Displays the break screen with a countdown timer.

        Args:
            state: Current state.
            parameters: Dictionary containing the 'parameter' key for remaining time.
            duration: Duration to display.
        """
        print("Break started")

        remaining_time = parameters.get('parameter', '0')
        if remaining_time:
            text = "Break!\n Time until next trial: {} s".format(int(remaining_time))
        else:
            text = "Break!\n Time until next trial: 0 s"
        self.text_element.setText(text)
        self.text_element.draw()

        self.win.flip()

        return True

    def process_trial_intro(self, state, parameters, duration):
        """
        Displays the trial introduction instructions or visual cues.

        Args:
            state: Current state.
            parameters: Dictionary containing the trial type parameter.
            duration: Duration to display.
        """
        print("Trial intro started")
        parameter = parameters.get('parameter', 0)

        if parameter == TrialIntros.MOVE_RIGHT.value:
            text = 'Move the right hand.'
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.MOVE_LEFT.value:
            text = 'Move the left hand.'
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.MOVE_NOTHING.value:
            text = 'Rest.'
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.IMAGINE_WITH_ARROW.value:
            text = 'Move the hand on the side where the arrow points.'
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.MOVE_WITH_ARROW.value:
            text = 'Move the hand on the side where the arrow points.'
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.RIGHT.value:
            self.rightarrow.draw()
            self.cross_element.draw()
        elif parameter == TrialIntros.LEFT.value:
            self.leftarrow.draw()
            self.cross_element.draw()
        elif parameter == TrialIntros.NOTHING.value:
            self.uparrow.draw()
            self.cross_element.draw()
        else:
            raise ValueError(f"Unknown parameter for trial intro: {parameter}")

        self.win.flip()

        return True

    def process_robot_intro(self, state, parameters, duration):
        """
        Updates the screen during robot movement.
        NOTE: The user can provide robot movement feedback to the subject here.

        Args:
            state: Current state.
            parameters: Dictionary containing robot movement parameters.
            duration: Duration to display.
        """
        print("Robot moving")
        parameter = parameters.get('parameter', 0)
        if parameter == TrialIntros.MOVE_RIGHT.value:
            #text = 'Robot moving to stimulate the right hand...'
            text = ''
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.MOVE_LEFT.value:
            #text = 'Robot moving to stimulate the left hand...'
            text = ''
            self.text_element.setText(text)
            self.text_element.draw()
        elif parameter == TrialIntros.MOVE_NOTHING.value:
            #text = 'Robot moving to Home position...'
            text = ''
            self.text_element.setText(text)
            self.text_element.draw()
        else:
            raise ValueError(f"Unknown parameter for robot movement: {parameter}")
        self.win.flip()

        return True

    def process_trial(self, state, parameters, duration):
        """
        Displays the visual cue for the actual trial (usually a fixation cross).

        Args:
            state: Current state.
            parameters: Dictionary containing trial parameters.
            duration: Duration to display.
        """
        print("Trial started")
        parameter = parameters.get('parameter', 0)
        if parameter == Trials.RIGHT_MI.value or parameter == Trials.LEFT_MI.value or parameter == Trials.NOTHING.value or Trials.RIGHT_ME.value or parameter == Trials.LEFT_ME.value:
            self.cross_element.draw()
            self.win.flip()
        else:
            raise ValueError(f"Unknown parameter for trial: {parameter}")

        return True

    def process_trial_result(self, state, parameters, duration):
        """
        Displays the result of a trial classification.

        Args:
            state: Current state.
            parameters: Dictionary containing the result parameter.
            duration: Duration to display.
        """
        print("Trial result started")
        parameter = parameters.get('parameter', 0)
        if parameter == TrialResults.RIGHT.value:
            text = 'You moved the right hand.'
        elif parameter == TrialResults.LEFT.value:
            text = 'You moved the left hand.'
        elif parameter == TrialResults.NOTHING.value:
            text = 'You moved nothing!'
        elif parameter == TrialResults.TIMEOUT.value:
            text = 'Reliable classification not reached.'
        else:
            raise ValueError(f"Unknown parameter for trial result: {parameter}")

        self.text_element.setText(text)
        self.text_element.draw()
        self.win.flip()

        return True

    def process_iti(self, state, parameter, duration):
        """
        Handles the Inter-Trial Interval (ITI) state.

        Args:
            state: Current state.
            parameter: State parameter.
            duration: Duration.
        """
        print("ITI started")

        return True

    def process_question(self, state, parameters, duration):
        """
        Displays information about the upcoming measurement block.

        Args:
            state: Current state.
            parameters: Dictionary containing the block number.
            duration: Duration to display.
        """
        print("Block started")
        block = parameters.get('parameter', 0)
        text = "Measurement block {} starting".format(int(block+1))
        self.text_element.setText(text)
        self.text_element.draw()
        self.win.flip()

        return True

    def process_control_block(self, state, parameters, duration):
        """
        Displays instructions for a control block.

        Args:
            state: Current state.
            parameters: Dictionary of parameters.
            duration: Duration to display.
        """
        print("Control block started")

        text = "Do not imagine movements"
        self.text_element.setText(text)
        self.text_element.draw()
        self.win.flip()

        return True

    def process_resting_state(self, state, parameters, duration):
        """
        Displays instructions for the resting state measurement.

        Args:
            state: Current state.
            parameters: Dictionary of parameters.
            duration: Duration to display.
        """
        print("Resting state started")

        text = 'Resting state measurement (2 min), relax and look at the cross'
        self.text_element.setText(text)
        self.text_element.draw()
        self.win.flip()

        return True


    def process_finish(self, state, parameters, duration):
        """
        Displays the finish screen and closes the window if requested.

        Args:
            state: Current state.
            parameters: Dictionary containing the countdown/finish parameter.
            duration: Duration to display.
        """
        print("Finish started")
        parameter = parameters.get('parameter', 0)
        if parameter == 0:
            self.win.close()
            return True

        text = 'We are done!\nWindow closes in {} seconds'.format(int(parameter))
        self.text_element.setText(text)
        self.text_element.draw()
        self.win.flip()

        return True

    # Main processing method.
    def process(self, stimulus_type, parameters):
        """
        Main entry point for processing different states and their visual representation.

        Args:
            stimulus_type: The type of stimulus/state to process.
            parameters: Dictionary of parameters for the state.

        Returns:
            bool: True if processing was successful.
        """
        state = stimulus_type
        duration = parameters.get('duration', 1.0)
        if state == States.WELCOME.value:
            return self.process_welcome(state, parameters, duration)

        elif state == States.BREAK.value:
            return self.process_break(state, parameters, duration)

        elif state == States.TRIAL_INTRO.value:
            return self.process_trial_intro(state, parameters, duration)

        elif state == States.TRIAL.value:
            return self.process_trial(state, parameters, duration)

        elif state == States.TRIAL_RESULT.value:
            return self.process_trial_result(state, parameters, duration)

        elif state == States.ITI.value:
            return self.process_iti(state, parameters, duration)

        elif state == States.QUESTION.value:
            return self.process_question(state, parameters, duration)

        elif state == States.CONTROL.value:
            return self.process_control_block(state, parameters, duration)

        elif state == States.RESTING_STATE.value:
            return self.process_resting_state(state, parameters, duration)

        elif state == States.FINISH.value:
            return self.process_finish(state, parameters, duration)

        elif state == States.CLASSIFY.value:
            print("Classifying...")
            return True

        elif state == States.TRAIN_CLASSIFIER.value:
            print("Training classifier...")
            return True

        elif state == States.TRIGGER.value:
            print("Triggering...")
            return True

        elif state == States.ROBOT_INTRO.value:
            return self.process_robot_intro(state, parameters, duration)

        else:
            return True