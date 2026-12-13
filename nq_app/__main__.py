"""Command line entry point for data preparation, training and serving."""

import argparse
import logging
import os
import sys


def main():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(prog="python -m nq_app")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare").add_argument("--csv")
    training = commands.add_parser("train")
    training.add_argument("--epochs", type=int, choices=range(1, 11), default=10)
    training.add_argument("--smoke", action="store_true")
    serving = commands.add_parser("serve")
    serving.add_argument("--host", default="127.0.0.1")
    serving.add_argument("--port", type=int, default=8061)
    serving.add_argument("--offline", action="store_true")
    serving.add_argument("--trained", action="store_true")
    commands.add_parser("refresh")
    args = parser.parse_args()
    from nq_app.data import REPLAY, prepare

    if args.action == "prepare":
        prepare(args.csv)
    elif args.action == "train":
        from nq_app.training import train

        train(args.epochs, args.smoke)
    elif args.action == "refresh":
        from nq_app.process import running_api
        from nq_app.recent import refresh

        with running_api() as url:
            print(refresh(url))
    else:
        if args.offline:
            os.environ["NQ_OFFLINE"] = "1"
        elif not REPLAY.exists():
            try:
                prepare()
            except Exception as exc:
                logging.warning(
                    "Kaggle unavailable (%s). Starting labelled synthetic replay.",
                    type(exc).__name__,
                )
        if args.trained:
            os.environ["NQ_TRAINED"] = "1"
        from nq_app.launch import main as launch

        sys.argv = ["serve", "--host", args.host, "--port", str(args.port)]
        launch()


if __name__ == "__main__":
    main()
