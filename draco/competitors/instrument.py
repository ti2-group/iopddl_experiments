"""Install trace hooks into the pinned, already checked-out contest sources."""
from pathlib import Path
import shutil
import sys


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"Expected {count} occurrences of {old!r}, found {text.count(old)}")
    return text.replace(old, new)


def edit(repository, relative_path, transform):
    path = repository / relative_path
    original = path.read_bytes()
    text = original.decode().replace("\r\n", "\n")
    result = transform(text)
    if b"\r\n" in original:
        result = result.replace("\n", "\r\n")
    path.write_bytes(result.encode())


def morozov(text):
    text = replace(text, '#include "rng.h"', '#include "rng.h"\n#include "trace.hpp"\n#include <functional>')
    text = replace(text, 'Solution init, absl::Time deadline) {',
                   'Solution init, absl::Time deadline,\n'
                   '                                   std::function<void(TotalCost, const Solution&)> report = {}) {')
    text = replace(text, '  bool mul_sol = false;', '  if (report) report(o.sum_costs, o.st);\n  bool mul_sol = false;')
    text = replace(text, '        best_cost = o.sum_costs;', '        best_cost = o.sum_costs;\n        if (report) report(best_cost, best);')
    text = replace(text, '  if (maybe_inf)\n    inf = std::min(inf, *maybe_inf);',
                   '  auto report_original = [](TotalCost cost, const Solution& solution) {\n'
                   '    convergence::record(cost, [&] { return solution; });\n'
                   '  };\n'
                   '  if (maybe_sol) report_original(*maybe_inf - 1, *maybe_sol);\n'
                   '  if (maybe_inf)\n    inf = std::min(inf, *maybe_inf);')
    text = replace(text, 'now + (deadline - now) / (NUM_RUNS - i));',
                   'now + (deadline - now) / (NUM_RUNS - i),\n'
                   '                         [&](TotalCost cost, const Solution& reduced) {\n'
                   '                           auto full = problem.invert(reduced);\n'
                   '                           reduction.invert(full);\n'
                   '                           report_original(cost + ext.forced_cost, full);\n'
                   '                         });')
    return replace(text, 'rnd.seed(228);', 'rnd.seed(convergence::seed(228));')


def uppsala(text):
    text = replace(text, '#include "solution.h"', '#include "solution.h"\n#include "trace.hpp"\n#include <atomic>\n#include <mutex>')
    text = replace(text, 'std::thread::hardware_concurrency()', '8')
    text = replace(text, 'int globalPhase =', 'std::atomic<int> globalPhase =')
    text = replace(text, 'int globalSolutionVersion =', 'std::atomic<int> globalSolutionVersion =')
    text = replace(text, '    bestSolutionLock.lock_shared();\n    if (bestSolution',
                   '    std::unique_lock lock(bestSolutionLock);\n    if (bestSolution')
    text = replace(text, '      globalSolutionVersion++;',
                   '      globalSolutionVersion++;\n'
                   '      convergence::record(sm->cost, [&] {\n'
                   '        auto expanded = *sm;\n'
                   '        expanded.propagateSolution();\n'
                   '        return std::move(expanded.solution);\n'
                   '      });')
    text = replace(text, '    bestSolutionLock.unlock_shared();\n  }', '  }')
    return replace(text, '      while (bestSolution == nullptr)',
                   '      while (globalSolutionVersion == 1)')


def aoyama(text):
    text = replace(text, '#include "solver.h"', '#include "solver.h"\n#include "trace.hpp"')
    text = replace(text, 'static uint64_t state = time(NULL);',
                   'static thread_local uint64_t state =\n'
                   '        static_cast<uint64_t>(convergence::seed(time(NULL))) * 65537 + omp_get_thread_num() + 1;')
    text = replace(text, '  State create_feasible_solution(',
                   '  void report(const State& state) {\n'
                   '    if (state.isValid) convergence::record(state.current_cost, [&] { return state.solution; });\n'
                   '  }\n\n  State create_feasible_solution(')
    text = replace(text, '    State state = create_initial_state(problem);',
                   '    State state = create_initial_state(problem);\n    report(state);', 5)
    text = replace(text, '      if (state.current_cost < (long long)1e18)',
                   '      report(state);\n      if (state.current_cost < (long long)1e18)')
    text = replace(text, '                now_best_solution = state.solution;',
                   '                now_best_solution = state.solution;\n                report(state);')
    return replace(text, '              cur_best_solution = state.solution;',
                   '              cur_best_solution = state.solution;\n              report(state);', 5)


def lens(text):
    text = replace(text, '#include "solver.h"', '#include "solver.h"\n#include "trace.hpp"')
    text = replace(text, 'absl::StatusOr<Solution> Solver::Solve(',
                   'void report(TotalCost cost, const Solution& solution) {\n'
                   '  convergence::record(cost, [&] { return solution; });\n'
                   '}\n\nabsl::StatusOr<Solution> Solver::Solve(')
    text = replace(text, '    best_solution = cur_sol_global;', '    best_solution = cur_sol_global;\n    report(*best_cost, *best_solution);')
    text = replace(text, '                best_sol_local = neo_ctx.get_solution();',
                   '                best_sol_local = neo_ctx.get_solution();\n                report(best_cost_local, best_sol_local);')
    text = replace(text, '            best_sol_local = cur_sol;',
                   '            best_sol_local = cur_sol;\n            report(best_cost_local, best_sol_local);', 3)
    return replace(text, '              std::tie(cur_sol, cur_cost) = gen_init_sol(seed);',
                   '              std::tie(cur_sol, cur_cost) = gen_init_sol(seed);\n'
                   '          report(best_cost_local, best_sol_local);')


def main():
    source_root = Path(sys.argv[1])
    operations = {
        "morozov": ("solver.h", morozov),
        "uppsala": ("src/solver.cc", uppsala),
        "aoyama": ("solver.cc", aoyama),
        "lens": ("solver.cc", lens),
    }
    for method, (relative_path, transform) in operations.items():
        repository = source_root / method
        edit(repository, relative_path, transform)
        shutil.copyfile(Path(__file__).with_name("trace.hpp"), (repository / relative_path).with_name("trace.hpp"))

    edit(source_root / "morozov", "logging.h", lambda text: replace(
        text, "template <std::string_view (*Filename)(), int line, std::string_view (*Names)(), typename... Ts>",
        "template <auto Filename, int line, auto Names, typename... Ts>"))
    for method in ("uppsala", "aoyama", "lens"):
        edit(source_root / method, "CMakeLists.txt", lambda text: text.replace(" -static", ""))



if __name__ == "__main__":
    main()
