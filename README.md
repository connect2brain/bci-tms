# BCI-TMS control system

This repository contains the core logic for an integrated brain-computer interface (BCI) and transcranial magnetic stimulation (TMS) system. The code in the repository is designed to conduct motor imagery (MI) and motor execution (ME) experiments with robot-guided TMS.

## References

Renan H. Matsuda, Matilda Makkonen, Ivan Zubarev, Olli-Pekka Kahilakoski, Leevi A. Kinnunen, Mila Nurminen, Simo-Pekka Simonaho, Risto J. Ilmoniemi, Victor H. Souza, and Pantelis Lioumis. **EEG-guided robotic control of transcranial magnetic stimulation**. BioRxiv preprint (2026). [https://doi.org/10.64898/2026.05.15.725366](https://doi.org/10.64898/2026.05.15.725366)

## Key contributors

**Dr. Renan H. Matsuda, Matilda Makkonen**, Dr. Ivan Zubarev, Dr. Olli-Pekka Kahilakoski, Leevi A. Kinnunen, Mila Nurminen, Dr. Victor H. Souza, **Adj. Prof. Pantelis Lioumis**

Department of Neuroscience and Biomedical Engineering, Aalto University, Espoo, Finland

---
## License

This project is licensed under the GPL v3 License - see the [LICENSE](https://github.com/connect2brain/bci-tms/blob/main/LICENSE) file for details.

---

## Overview

The system operates within the [NeuroSimo](https://github.com/NeuroSimo/neurosimo) environment (designed to work with version [v0.1.0](https://github.com/NeuroSimo/neurosimo/commits/v0.1.0)), coordinating real-time EEG processing, visual stimuli, and robotically guided TMS to provide brain-state-dependent stimulation.

### Key features:
- **Real-time EEG processing and classification**: Preprocessing and decoding of motor execution/imagery states from EEG using `mneflow` and `sklearn`.
- **Robot-guided TMS**: Automated movement of the TMS coil to left/right primary motor cortex (M1) brain targets using [tms-robot-control](https://github.com/biomaglab/tms-robot-control) and [invesalius](https://github.com/invesalius/invesalius3) for precise navigation.
- **mTMS integration**: Designed to work with the [mtms](https://github.com/connect2brain/mtms) project for multi-locus TMS stimulation.
- **State-synchronized visuals**: Precise visual cues using PsychoPy.
- **Flexible protocol management**: Modular state factory to design and sequence experimental blocks.

---

## Core components

### 1. MIME-BCI-presenter.py
Handles the visual presentation throughout the experiment.
- **Visuals**: Displays fixation crosses, arrows, and instructional text.
- **States**: Implements `process_*` methods for every experimental stage (Welcome, Trial, Result, ITI, etc.).
- **Feedback**: Includes a dedicated process where classification results can be displayed in a neurofeedback fashion.

### 2. MIME-BCI-decider_training.py
Used for the data collection for classifier training purposes.
- **Data buffering**: Collects EEG/EMG epochs during motor imagery/execution trials.
- **Protocol**: Runs a sequence of blocks with breaks in between to collect the training dataset.
- **Triggers**: Logs all trial events and state transitions to a CSV log file for offline analysis.

### 3. MIME-BCI-decider.py
The main controller of real-time operation with EEG classification and TMS control.
- **Real-time classifier**: Loads a pre-trained classifier to decode ME/MI states from EEG trials.
- **TMS logic**: Implements the `_send_pulse` method to stimulate specific mTMS targets (left/right M1).
- **Robot control**: Coordinates with **tms-robot-control** and **invesalius** to command the robot to move between 'Home' and stimulation targets based on classification results.

---

## Related projects
- **NeuroSimo**: [https://github.com/NeuroSimo/neurosimo](https://github.com/NeuroSimo/neurosimo)
- **mtms**: [https://github.com/connect2brain/mtms](https://github.com/connect2brain/mtms)
- **invesalius3**: [https://github.com/invesalius/invesalius3](https://github.com/invesalius/invesalius3)
- **tms-robot-control**: [https://github.com/biomaglab/tms-robot-control](https://github.com/biomaglab/tms-robot-control)

---

## Configuration & requirements

### mTMS target definition
In `MIME-BCI-decider.py`, the user **must** define the following parameters for the specific brain targets:
- `displacement_x` & `displacement_y`
- `rotation_angle`
- `intensity`

### State synchronization
> [!IMPORTANT]
> The `States`, `TrialIntros`, `Trials`, and `TrialResults` Enum classes **must be identical** in both the Decider and the Presenter files. Any mismatch will cause communication failures within the system.

---

## Workflow

1. **Training data collection**: Run `MIME-BCI-decider_training.py` in NeuroSimo while the participant performs movements or movement imagery to collect classifier training data.
2. **Model training**: Train your model by running `train_model.py`.
3. **Real-time BCI-TMS operation**: 
    - Ensure your trained model path is correctly set in `MIME-BCI-decider.py`.
    - Run the system in NeuroSimo to administer real-time robot-guided TMS based on the participant's brain activity.
