
import time
from pathlib import Path

import mujoco
import mujoco.viewer


# Locate the robot model
ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "gripper.xml"

# Load model and simulation state
model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
data = mujoco.MjData(model)

print("SimuBot model loaded.")
print("Number of joints:", model.njnt)
print("Number of actuators:", model.nu)

# Desired finger displacement
GRIP_POSITION = 0.038

# Launch interactive viewer
with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        # Control both motors
        data.ctrl[0] = GRIP_POSITION
        data.ctrl[1] = GRIP_POSITION

        # Advance physics
        mujoco.mj_step(model, data)

        # Update visualisation
        viewer.sync()

        time.sleep(model.opt.timestep)

print("Simulation closed.")
