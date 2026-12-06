"""Drive with a trained model:  python scripts/evaluate.py --model models/<run>-best.keras"""

from carla_dqn.cli import evaluate_main

if __name__ == "__main__":
    evaluate_main()
