from functools import partial
from parse_convergence import main, parse_log_file, read_all_results as _read

read_all_results = partial(_read, global_weights=True)

if __name__ == "__main__":
    main(global_weights=True)
