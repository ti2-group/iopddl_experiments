"""Install a capture hook and a seeded driver into a private prepared XLA tree."""
import argparse
from pathlib import Path
import shutil

CAPTURE = """
  if (const auto path = GetEnv("GEMMA_EXPERIMENT_REQUEST")) {
    auto* env = tsl::Env::Default();
    TF_RETURN_IF_ERROR(tsl::WriteStringToFile(env, *path, contest.SerializeAsString()));
    TF_RETURN_IF_ERROR(tsl::WriteStringToFile(
        env, *path + ".json", SerializeProblem(problem, &request)));
    return absl::CancelledError("Gemma experiment request captured");
  }
"""
HOOK = """
absl::StatusOr<AutoShardingSolverOutput> (*request_experiment_hook)(
    operations_research::MPSolver&,
    const std::vector<std::vector<operations_research::MPVariable*>>&) = nullptr;
"""
TARGET = """
xla_cc_binary(
    name = "gemma_request_probe",
    srcs = ["gemma_request_probe.cc"],
    deps = [
        ":auto_sharding_iopddl",
        ":auto_sharding_proto_cc",
        ":auto_sharding_solver",
        ":auto_sharding_strategy",
        "@com_google_ortools//ortools/linear_solver:linear_solver",
        "@com_google_ortools//ortools/linear_solver/proto_solver:sat_proto_solver",
    ],
)
"""


def insert(path, anchor, replacement):
    text = path.read_text()
    if replacement in text:
        return
    if text.count(anchor) != 1:
        raise ValueError(f"{path} no longer matches the pinned wheel source")
    path.write_text(text.replace(anchor, replacement))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xla", type=Path)
    folder = parser.parse_args().xla / "xla/hlo/experimental/auto_sharding"
    external = folder / "auto_sharding_external_solver.cc"
    anchor = "  const auto contest = ContestRequest(request, problem);"
    insert(external, anchor, anchor + "\n" + CAPTURE)
    request = folder / "auto_sharding_cpsat_for_request.cc"
    insert(request, "namespace spmd {", "namespace spmd {\n" + HOOK)
    anchor = "  auto status = solver.Solve();"
    insert(request, anchor, "  if (request_experiment_hook) return request_experiment_hook(solver, s);\n" + anchor)
    build = folder / "BUILD"
    if TARGET not in build.read_text():
        with build.open("a") as stream:
            stream.write(TARGET)
    shutil.copyfile(Path(__file__).with_name("request_probe.cc"), folder / "gemma_request_probe.cc")


if __name__ == "__main__":
    main()
