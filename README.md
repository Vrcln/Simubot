# SimuBot: how gently can a robot grip?

A simulation study in MuJoCo. A two-finger gripper lifts blocks of unknown mass (0.05 to 0.3 kg) and friction (0.2 to 1.0). It has to avoid both dropping and breaking them.

## Method
- **Physics check:** the simulated minimum holding force was 0.98 to 0.99 of the theoretical m(g+a)/(2μ) across nine mass and friction pairs.
- **Test:** 200 random blocks, the same for every controller.
- **Dropped:** 10 mm of slip or more. **Broken:** peak force above the block's limit, 1.2 to 4 times its minimum holding force. Controllers never see the mass, friction or limit.
- **Sensor:** slip speed taken from the simulator, with added noise and 20 ms delay.

## Results

Without breaking limits:

![Success against force used](data/baselines.png)

With breaking limits:

| Controller | Success | Dropped | Broken |
|---|---|---|---|
| Fixed 1 N | 22.5% | 71.5% | 6.0% |
| Fixed 2 N | 45.0% | 36.0% | 19.0% |
| Fixed 4 N | 38.5% | 10.0% | 51.5% |
| Fixed 8 N | 16.5% | 0.0% | 83.5% |
| Slip-reactive | 79.5% | 2.0% | 18.5% |
| Probe-then-grasp | 76.0% | 2.5% | 21.5% |
| Pulse-and-wait | 74.0% | 0.5% | 26.0% |

Sensor delay (slip-reactive, noise on):

| Delay | Success | Broken |
|---|---|---|
| 0 ms | 98.0% | 1.5% |
| 10 ms | 88.5% | 10.5% |
| 20 ms | 79.5% | 18.5% |
| 40 ms | 54.0% | 41.0% |

## Findings
1. Reacting to slip did far better than any fixed force tried.
2. In this setup, delay caused most of the breakage. Noise at the level tested had little effect.
3. My two attempted improvements, probing and pulse-and-wait, did not beat the reactive controller. This covers only these designs and the settings tried.

## Limitations
- Simulation only, with box-shaped blocks and a centred grasp.
- The slip sensor is idealised.
- The breaking limit is a simple peak-force threshold.
- One noise level, and one set of random blocks for testing.
- Controllers were tuned at 20 ms delay, and some best settings were at the edge of the range tried.

## Run it
```
pip install -r requirements.txt
python experiments/slip_test.py
python experiments/run_baselines.py
python experiments/plot_baselines.py
python experiments/run_fragile.py
python experiments/run_probe.py
python experiments/delay_test.py
python experiments/run_pulse.py
```