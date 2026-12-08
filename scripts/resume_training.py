import sys

if __name__ == "__main__":
    from train_model import main

    sys.argv.append("--resume")
    main()

