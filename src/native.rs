mod discrete;
mod factorial_atlas;
mod forest;
mod forest_cpu;
mod galagern;
mod graph;
pub mod heat;
mod heat_fft;
mod heat_render;
mod heat_tiles;
mod mask_index;
mod ntt;
mod number_add;
mod number_atlas;
mod number_mul;
mod object_link;
mod object_program;
mod pde;
mod prime_atlas;
mod prime_chain;
mod range_mask;
mod vm_specialized;
mod word;

pub use galagern::browser_sandbox::run as galagern_browser;
pub use galagern::cli as galagern_cli;
pub use galagern::html::run as galagern_html;
pub use galagern::math_bench::run as galagern_math_bench;
pub use galagern::media::worker as galagern_media_worker;
pub use heat_render::preview as heat_render_preview;

pub fn run(suite: &str) -> Result<(), String> {
    match suite {
        "pde" => pde::run(),
        "poisson-residual" => pde::poisson_experiment(),
        "heat-fft" => heat_fft::run(),
        "heat-render" => heat_render::run(),
        "heat-tiles" => heat_tiles::run(),
        "discrete" => discrete::run(),
        "subset-active" => discrete::subset_experiment(),
        "polynomial-grouped" => discrete::polynomial_experiment(),
        "graph" => graph::run(),
        "graph-rounds" => graph::round_experiment(),
        "graph-validate" => graph::validate_on_device(),
        "graph-methods" => graph::method_experiment(),
        "graph-ring" => graph::ring_experiment(),
        "word" => word::run(),
        "session-upload" => crate::cuda::native::upload_experiment(),
        "vm-specialized" => vm_specialized::run(),
        "object-link" => object_link::run(),
        "object-program" => object_program::run(),
        "galagern" => galagern::bench(),
        "galagern-table" => galagern::table::bench(),
        "field-replay" => crate::field::replay_experiment(),
        "neural-batch" => crate::cuda::neural::batch_comparison(),
        "graph-overlay" => graph::overlay(),
        "index-count" => mask_index::run(),
        "query-diversity" => mask_index::query_diversity(),
        "index-range" => range_mask::run(),
        "index-fused" => range_mask::fused::run(),
        "prime-atlas" => prime_atlas::run(),
        "factorial-atlas" => factorial_atlas::run(),
        "prime-chain" => prime_chain::run(),
        "prime-compressed" => prime_chain::compressed_experiment(),
        "forest" => forest::run(),
        "forest-species" => forest::species_experiment(),
        "forest-factorial-cache" => forest::factorial_cache_experiment(),
        "number-add" => number_add::run(&number_atlas::Gmp::load()?),
        "number-add-local" => number_add::run_local(&number_atlas::Gmp::load()?),
        "number-mul" => number_mul::run(&number_atlas::Gmp::load()?),
        "number-reuse" => number_mul::run_reuse(&number_atlas::Gmp::load()?),
        "number-carry" => number_mul::run_carry(&number_atlas::Gmp::load()?),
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
        _ => Err("Unknown native experiment. Run yae --help for available commands.".into()),
    }
}
