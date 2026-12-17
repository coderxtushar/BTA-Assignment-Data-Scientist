"""Entry point for the reward-hacking experiments (attacks A-G).

The implementation lives in rl/reward_tests.py; this wrapper exists so the
experiment can be found under experiments/ as well.

    python experiments/run_reward_attacks.py --tag trocr-small-ft_gray
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rl.reward_tests import main  # noqa: E402

if __name__ == "__main__":
    main()
