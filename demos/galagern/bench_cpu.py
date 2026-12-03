from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


SOURCE = "作图样|作图链|作图行 16|查物述"
EXPECTED = {"type": "State", "objects": 2, "tick": 16}
ODD = [{"id": 1, "value": 2}, {"id": 2, "value": 1}]
EVEN = [{"id": 1, "value": 1}, {"id": 2, "value": 2}]
PERSIST = "作图样|作图链|作图行 1 -> 晨\n查态值 $晨\n作态再 $晨 15|查态值"
SNAPSHOTS = "作图样|作图链|作图行 1 -> 晨\n作态再 $晨 15 -> 暮\n查态值 $晨\n查态值 $暮"
BATCH = "作图样|作图链|作图行 1 -> 晨\n作态再 $晨 15|查态值"
worker_context = None


def serialize(values):
    return ("\n".join(
        json.dumps(item, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        for item in values
    )).encode("utf-8")


def measure(action, expected, warmup, samples):
    assert action() == expected
    for _ in range(warmup):
        action()
    gc_was_enabled = gc.isenabled()
    times = []
    try:
        gc.disable()
        for _ in range(samples):
            start = time.perf_counter_ns()
            result = action()
            end = time.perf_counter_ns()
            if result != expected:
                raise ValueError(f"Wrong answer: {result!r}")
            times.append((end - start) / 1000)
    finally:
        if gc_was_enabled:
            gc.enable()
    times.sort()
    return {
        "median_us": round(statistics.median(times), 3),
        "p95_us": round(times[(len(times) * 95 + 99) // 100 - 1], 3),
        "samples": samples,
        "warmup": warmup,
    }


def prepare_worker(package, capacity):
    global worker_context
    sys.path.insert(0, package)
    from engine import Session, compile_program, display

    worker_context = ([Session() for _ in range(capacity)], compile_program(BATCH), display, [])


def run_worker(count, verify=False):
    sessions, plan, display, outputs = worker_context
    outputs.clear()
    for session in sessions[:count]:
        session.run(plan, outputs.append)
    if verify and any(display(value) != EVEN for value in outputs):
        raise ValueError("Unexpected result from an Astra process")
    # The full values remain in each process; the parent receives a count.
    return len(outputs)


def parallel_bench(package, workers, warmup, samples):
    def chunks(total):
        base, remainder = divmod(total, workers)
        return [base + (i < remainder) for i in range(workers)]

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=prepare_worker,
        initargs=(str(package.resolve()), max(chunks(16384))),
    ) as pool:
        results = {}
        for size in (1024, 16384):
            counts = chunks(size)

            def dispatch(verify=False):
                jobs = [pool.submit(run_worker, count, verify) for count in counts]
                return sum(job.result() for job in jobs)

            if dispatch(True) != size:
                raise ValueError("Unexpected output count")
            results[size] = measure(dispatch, size, warmup, samples)
        return {"workers": workers, "precompiled_resident_batch": results}


def main():
    parser = argparse.ArgumentParser(description="Benchmark Astra's extracted DAO 0.1 reference.")
    parser.add_argument("--package", type=Path, required=True, help="Directory containing dao.py")
    parser.add_argument("--samples", type=int, default=501)
    parser.add_argument("--warmup", type=int, default=41)
    parser.add_argument("--suite", action="store_true")
    parser.add_argument("--batch-samples", type=int, default=15)
    parser.add_argument("--batch-warmup", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0, help="Only run resident precompiled batches with this many CPU processes")
    args = parser.parse_args()
    if min(args.samples, args.batch_samples) < 1 or min(args.warmup, args.batch_warmup) < 0:
        parser.error("samples must be positive and warmup must be non-negative")
    if not (args.package / "dao.py").is_file():
        parser.error("--package must point at the extracted Galagern_DAO_0_1 directory")
    if not 0 <= args.workers <= 64:
        parser.error("--workers must be in 0..64")
    if args.workers:
        print(json.dumps(
            parallel_bench(args.package, args.workers, args.batch_warmup, args.batch_samples),
            ensure_ascii=False, indent=2,
        ))
        return
    sys.path.insert(0, str(args.package.resolve()))
    from engine import Session, compile_program, display
    from graph_ref import call_graph
    from model import Value

    session = Session()
    request = SOURCE.encode("utf-8")
    plan = compile_program(SOURCE)

    def run(source_plan):
        responses = []
        session.run(source_plan, responses.append)
        (result,) = responses
        return display(result)

    def full_exchange():
        response = run(compile_program(request.decode("utf-8")))
        return json.dumps(
            response, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")

    source_map = call_graph("map.demo", [])
    graph = call_graph("graph.link", [source_map])
    state = call_graph("graph.run", [graph, Value("Int", 16)])
    odd = call_graph("graph.run", [graph, Value("Int", 15)])
    assert state.data["values"] == [1, 2]
    assert odd.data["values"] == [2, 1]
    expected_json = json.dumps(EXPECTED, separators=(",", ":")).encode("utf-8")
    results = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "source": SOURCE,
        "source_bytes": len(request),
        "cpu_seed": graph.data["initial"],
        "cpu_final_values": state.data["values"],
        "output": EXPECTED,
        "compiled_plan_execute": measure(lambda: run(plan), EXPECTED, args.warmup, args.samples),
        "source_parse_and_execute": measure(
            lambda: run(compile_program(SOURCE)), EXPECTED, args.warmup, args.samples
        ),
        "utf8_parse_execute_and_json": measure(
            full_exchange, expected_json, args.warmup, args.samples
        ),
    }
    if args.suite:
        def run_many(sess, source_plan):
            responses = []
            sess.run(source_plan, responses.append)
            return [display(v) for v in responses]

        results["more_programs"] = {}
        for label, source in (("★★", PERSIST), ("★★★", SNAPSHOTS)):
            payload = source.encode("utf-8")
            source_plan = compile_program(source)
            results["more_programs"][label] = {
                "source": source,
                "output": [ODD, EVEN],
                "compiled_plan_execute": measure(
                    lambda: run_many(session, source_plan), [ODD, EVEN], args.warmup, args.samples
                ),
                "source_parse_and_execute": measure(
                    lambda: run_many(session, compile_program(source)), [ODD, EVEN], args.warmup, args.samples
                ),
                "utf8_parse_execute_and_json": measure(
                    lambda: serialize(run_many(session, compile_program(payload.decode("utf-8")))),
                    serialize([ODD, EVEN]), args.warmup, args.samples
                ),
            }

        packed = BATCH.encode("utf-8")
        compiled = compile_program(BATCH)
        results["batch"] = {"source": BATCH, "output_per_engine": [EVEN]}
        for n in (1024, 16384):
            sessions = [Session() for _ in range(n)]
            expected = [[EVEN]] * n
            results["batch"][str(n)] = {
                "compiled_plan_execute": measure(
                    lambda: [run_many(sess, compiled) for sess in sessions],
                    expected, args.batch_warmup, args.batch_samples
                ),
                "source_parse_and_execute": measure(
                    lambda: [run_many(sess, compile_program(BATCH)) for sess in sessions],
                    expected, args.batch_warmup, args.batch_samples
                ),
                "utf8_parse_execute_and_json": measure(
                    lambda: [serialize(run_many(sess, compile_program(packed.decode("utf-8")))) for sess in sessions],
                    [serialize([EVEN])] * n, args.batch_warmup, args.batch_samples
                ),
            }
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
