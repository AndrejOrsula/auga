//! Runs the analytic accuracy matrix through `CpuIntegrator` and `DemView`. Reports
//! DEM accuracy, memory, and bench-only latency with environment labels. It
//! returns a nonzero exit status if any scenario misses its target.

#![forbid(unsafe_code)]

use auga_bench::accuracy::{EnvLabel, a2a_matrix, run_scenario};

fn main() {
    match run() {
        Ok(all_pass) => {
            if !all_pass {
                eprintln!("analytic accuracy FAILED for at least one scenario (details above)");
                std::process::exit(1);
            }
        }
        Err(e) => {
            eprintln!("accuracy harness error: {e}");
            std::process::exit(2);
        }
    }
}

fn run() -> Result<bool, auga_bench::accuracy::AccuracyError> {
    let env = EnvLabel::host("CPU reference (hand-written CpuIntegrator)");
    println!("auga analytic accuracy harness — environment: {env}");
    println!(
        "Wall-clock timings below come from this benchmark run; library crates do not read a clock"
    );
    let mut all_pass = true;
    for scenario in a2a_matrix() {
        let report = run_scenario(&scenario, env.clone())?;
        println!("\n{report}");
        all_pass &= report.meets_a2a();
    }
    println!(
        "\nsummary: {}",
        if all_pass {
            "analytic accuracy PASS for every scenario"
        } else {
            "analytic accuracy FAIL — see the scenario reports above"
        }
    );
    Ok(all_pass)
}
