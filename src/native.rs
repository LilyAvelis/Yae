mod discrete;
mod forest;
mod forest_cpu;
mod graph;
pub mod heat;
mod mask_index;
mod number_add;
mod number_atlas;
mod number_mul;
mod pde;
mod prime_atlas;
mod prime_chain;
mod range_mask;
mod word;

pub fn run(suite: &str) -> Result<(), String> {
    match suite {
        "pde" => pde::run(),
        "discrete" => discrete::run(),
        "graph" => graph::run(),
        "word" => word::run(),
        "graph-overlay" => graph::overlay(),
        "index-count" => mask_index::run(),
        "index-range" => range_mask::run(),
        "prime-atlas" => prime_atlas::run(),
        "prime-chain" => prime_chain::run(),
        "forest" => forest::run(),
        "number-add" => number_add::run(&number_atlas::Gmp::load()?),
        "number-mul" => number_mul::run(&number_atlas::Gmp::load()?),
        "number-atlas" => {
            let gmp = number_atlas::Gmp::load()?;
            number_add::run(&gmp)?;
            number_mul::run(&gmp)
        }
        "scale-pde" => pde::scale(),
        "scale-discrete" => discrete::scale(),
        "scale-graph" => graph::scale(),
        "scale" => {
            pde::scale()?;
            discrete::scale()?;
            graph::scale()
        }
        "all" => {
            heat::run(None)?;
            pde::run()?;
            discrete::run()?;
            graph::run()
        }
        _ => Err(
            "Expected pde, discrete, graph, all, scale-pde, scale-discrete, scale-graph, scale, graph-overlay, index-count, index-range, number-add, number-mul, number-atlas, prime-atlas, prime-chain, forest, or word"
                .into(),
        ),
    }
}
