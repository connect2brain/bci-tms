# BCI-TMS Control System

This repository contains the core logic for an integrated Brain-Computer Interface (BCI) and Transcranial Magnetic Stimulation (TMS) system. The application is designed to facilitate state-based motor imagery (MI) and motor execution (ME) experiments with robot-guided TMS stimulation.

## Overview

The system operates within the [NeuroSimo](https://github.com/NeuroSimo/neurosimo) environment (specifically designed to work with version [v0.1.0](https://github.com/NeuroSimo/neurosimo/commits/v0.1.0)), coordinating real-time EEG processing, visual feedback, and robotic precision to provide closed-loop neural stimulation.

### Key Features:
- **Real-time EEG Classification**: Online decoding of motor states using `mneflow` and `sklearn`.
- **Robot-Guided TMS**: Automated movement of the TMS coil to C3/C4 brain targets using [tms-robot-control](https://github.com/biomaglab/tms-robot-control) and [invesalius](https://github.com/invesalius/invesalius3) for precise navigation.
- **mTMS Integration**: Specifically designed to work with the [mtms](https://github.com/connect2brain/mtms) project for multi-locus TMS stimulation.
- **State-Synchronized Visuals**: Precise visual cues using PsychoPy.
- **Flexible Protocol Management**: Modular state factory to design and sequence experimental blocks.

---

## Core Components

### 1. MIME-BCI-presenter.py
Handles the visual presentation of the experiment.
- **Visuals**: Displays fixation crosses, directional arrows, and instructional text.
- **States**: Implements `process_*` methods for every experimental stage (Welcome, Trial, Result, ITI, etc.).
- **Feedback**: Includes a dedicated process where user-provided movement feedback can be displayed.

### 2. MIME-BCI-decider_training.py
Used for the initial data collection and classifier calibration phase.
- **Data Buffering**: Collects EEG/EMG epochs during motor imagery/execution trials.
- **Protocol**: Runs a sequence of blocks to build a comprehensive training dataset.
- **Triggers**: Logs all trial events and state transitions to CSV for offline analysis.

### 3. MIME-BCI-decider.py
The main controller for online, real-time operation.
- **Online Classifier**: Loads pre-trained models to predict movement intention on-the-fly.
- **TMS Logic**: Implements the `_send_pulse` method to trigger specific mTMS targets (C3/C4).
- **Robot Control**: Coordinates with **tms-robot-control** and **invesalius** to command the robot to move between 'Home' and stimulation targets based on classification results.

---

## Related Projects
- **NeuroSimo**: [https://github.com/NeuroSimo/neurosimo](https://github.com/NeuroSimo/neurosimo)
- **mtms**: [https://github.com/connect2brain/mtms](https://github.com/connect2brain/mtms)
- **invesalius3**: [https://github.com/invesalius/invesalius3](https://github.com/invesalius/invesalius3)
- **tms-robot-control**: [https://github.com/biomaglab/tms-robot-control](https://github.com/biomaglab/tms-robot-control)

---

## Configuration & Requirements

### mTMS Target Definition
In `MIME-BCI-decider.py`, the user **must** define the following parameters for the specific brain targets:
- `displacement_x` & `displacement_y`
- `rotation_angle`
- `intensity`

### State Synchronization
> [!IMPORTANT]
> The `States`, `TrialIntros`, `Trials`, and `TrialResults` Enum classes **must be identical** in both the Decider and the Presenter files. Any mismatch will cause communication failures within the system.

---

## Workflow

1. **Training Phase**: Run `MIME-BCI-decider_training.py` while the subject performs movements to collect calibration data.
2. **Model Training**: Train your model (external to this repo, usually via `mneflow`).
3. **Online Operation**: 
    - Ensure your trained model path is correctly set in `MIME-BCI-decider.py`.
    - Run the system to provide real-time robot-guided TMS feedback based on the subject's brain activity.
