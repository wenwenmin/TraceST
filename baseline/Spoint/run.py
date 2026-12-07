import argparse
import inspect

def main():
    parser = argparse.ArgumentParser(description="Spoint baseline")
    parser.add_argument("--sc-file", required=True)
    parser.add_argument("--st-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cell-key", default="celltype")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    from spoint.main_code import main as run_method
    kwargs = {"cell_key": args.cell_key}
    if "seed" in inspect.signature(run_method).parameters:
        kwargs["seed"] = args.seed
    run_method(args.sc_file, args.st_file, args.output_dir, **kwargs)

if __name__ == "__main__":
    main()
