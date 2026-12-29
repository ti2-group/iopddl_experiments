#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <sstream>
#include <string>

#include "iopddl.h"

// Same objective and half-open usage intervals as iopddl::Evaluate.
absl::StatusOr<iopddl::TotalCost> evaluate(const iopddl::Problem& problem,
                                          const iopddl::Solution& solution) {
  using namespace iopddl;
  if (solution.size() != problem.nodes.size()) {
    return absl::InvalidArgumentError("Incorrect solution size");
  }

  TimeIdx max_time = 0;
  for (const auto& node : problem.nodes) {
    max_time = std::max(max_time, node.interval.second);
  }
  std::vector<TotalUsage> usage_delta(static_cast<size_t>(max_time) + 1);
  TotalCost cost = 0;
  for (size_t i = 0; i < problem.nodes.size(); ++i) {
    const auto& node = problem.nodes[i];
    const auto strategy = static_cast<size_t>(solution[i]);
    if (strategy >= node.strategies.size()) {
      return absl::OutOfRangeError("Invalid strategy index");
    }
    const auto& values = node.strategies[strategy];
    cost += values.cost;
    usage_delta[node.interval.first] += values.usage;
    usage_delta[node.interval.second] -= values.usage;
  }
  if (problem.usage_limit) {
    TotalUsage usage = 0;
    for (const auto& delta : usage_delta) {
      usage += delta;
      if (usage > *problem.usage_limit) {
        return absl::ResourceExhaustedError("Usage limit exceeded");
      }
    }
  }
  for (const auto& edge : problem.edges) {
    size_t strategy = 0;
    for (const auto node : edge.nodes) {
      strategy = strategy * problem.nodes[node].strategies.size() + solution[node];
    }
    cost += edge.strategies[strategy].cost;
  }
  return cost;
}

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const auto problem = iopddl::ReadProblem(argv[1]);
  if (!problem.ok()) {
    std::cerr << problem.status() << '\n';
    return 2;
  }
  const bool crosscheck = std::getenv("IOPDDL_CONVERGENCE_CROSSCHECK") != nullptr;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.size() < 2 || line.front() != '[' || line.back() != ']') {
      std::cout << "INVALID malformed solution\n";
      continue;
    }
    iopddl::Solution solution;
    std::istringstream input(line.substr(1, line.size() - 2));
    unsigned strategy;
    char separator;
    while (input >> strategy) {
      solution.push_back(strategy);
      if (!(input >> separator) || separator != ',') break;
    }
    const auto cost = evaluate(*problem, solution);
    if (crosscheck) {
      const auto reference = iopddl::Evaluate(*problem, solution);
      if (cost.ok() != reference.ok() || (cost.ok() && *cost != *reference)) {
        std::cerr << "Evaluator disagrees with the original contest evaluator\n";
        return 3;
      }
    }
    if (cost.ok()) {
      std::cout << *cost << '\n';
    } else {
      std::cout << "INVALID " << cost.status() << '\n';
    }
  }
  return std::cin.bad() || std::cout.bad();
}
