"""LeRobot's HIL-SERL actor, run with this project's env processors from run_env.py.

Start it with the same config as the learner (run_learner.py). The debug tick log and the
MuJoCo viewer are switched off here.
"""

import run_env
from lerobot.rl import actor


actor.make_processors = run_env.session.make_processors
run_env.DEBUG = False
run_env.SIM_VIEW = False


def main():
    try:
        actor.actor_cli()
    finally:
        run_env.session.shutdown()

if __name__ == "__main__":
    main()