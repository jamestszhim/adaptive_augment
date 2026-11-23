import argparse

from torchvision.datasets import CIFAR10


def main():
    parser = argparse.ArgumentParser(description="Download the CIFAR-10 dataset.")
    parser.add_argument(
        "--root",
        default=".",
        help="directory where CIFAR-10 is stored (default: current directory)",
    )
    args = parser.parse_args()

    for train in (True, False):
        split = "training" if train else "test"
        CIFAR10(root=args.root, train=train, download=True)
        print(f"Downloaded CIFAR-10 {split} split to {args.root}")


if __name__ == "__main__":
    main()
