use super::*;
use forest_cpu::{ordinary_interleave, smallest_prime_factors};
use std::fmt::Write as _;

// Disanto et al., Ann. Appl. Probab. 32 (2022), Fig. 4A–C, DOI 10.1214/22-AAP1791.
// Transcribed left to right from the branches. The caption reverses the A/B counts.
const PUBLISHED: [&str; 3] = [
    "(((((((((a,b),c),(d,e)),(f,g)),h),(i,j)),(k,l)),(m,n)),o);",
    "((((((a,b),(c,d)),e),f),(g,h)),(((((i,j),k),(l,m)),n),o));",
    "((((a,b),(c,d)),((e,f),(g,h))),(((i,j),(k,l)),((m,n),o)));",
];

fn consume(tokens: &mut &[u8], expected: u8) -> Result<(), String> {
    if let Some((&token, rest)) = tokens.split_first()
        && token == expected
    {
        *tokens = rest;
        Ok(())
    } else {
        Err(format!(
            "Expected '{}' in species topology",
            char::from(expected)
        ))
    }
}

fn species_parents(topology: &str) -> Result<Vec<u32>, String> {
    fn subtree(tokens: &mut &[u8], parents: &mut Vec<u32>, parent: u32) -> Result<(), String> {
        if tokens.first() == Some(&b'(') {
            consume(tokens, b'(')?;
            let node = u32::try_from(parents.len()).map_err(|_| "Species topology is too large")?;
            parents.push(parent);
            subtree(tokens, parents, node)?;
            consume(tokens, b',')?;
            subtree(tokens, parents, node)?;
            consume(tokens, b')')
        } else {
            let name_len = tokens
                .iter()
                .take_while(|b| b.is_ascii_alphanumeric())
                .count();
            if name_len == 0 {
                return Err("Expected a leaf name in species topology".into());
            }
            *tokens = &tokens[name_len..];
            Ok(())
        }
    }

    let mut tokens = topology.as_bytes();
    let mut parents = Vec::new();
    subtree(&mut tokens, &mut parents, ROOT)?;
    consume(&mut tokens, b';')?;
    if !tokens.is_empty() || parents.is_empty() {
        return Err("Expected one rooted binary topology with at least two taxa".into());
    }
    Ok(parents)
}

fn pack(profile: &'static str, topologies: &[String], taxa: usize) -> Result<Fixture, String> {
    let size = taxa - 1;
    let batch = topologies.len();
    let mut parents = Vec::with_capacity(batch * size);
    for topology in topologies {
        let row = species_parents(topology)?;
        if row.len() != size {
            return Err(format!("Expected {taxa} taxa in {profile}"));
        }
        parents.extend(row);
    }
    Ok(Fixture {
        profile,
        size,
        batch,
        parents,
    })
}

fn synthetic_topologies(taxa: usize, batch: usize) -> Vec<String> {
    fn branch(output: &mut String, taxa: usize, row: usize, leaf: &mut usize) {
        if taxa == 1 {
            write!(output, "t{leaf}").unwrap();
            *leaf += 1;
            return;
        }
        let skew = 2 + (row + *leaf + taxa) % 5;
        let small = (taxa / skew).max(1);
        let left = match row % 4 {
            0 => taxa / 2,
            1 => small,
            2 => taxa - small,
            _ => (taxa / (2 + *leaf % 2)).max(1),
        };
        output.push('(');
        branch(output, left, row, leaf);
        output.push(',');
        branch(output, taxa - left, row, leaf);
        output.push(')');
    }
    (0..batch)
        .map(|row| {
            let mut output = String::new();
            branch(&mut output, taxa, row, &mut 0);
            output.push(';');
            output
        })
        .collect()
}

pub(in crate::native) fn run() -> Result<(), String> {
    let cases = [
        (
            "four-taxa",
            4,
            vec!["((a,b),(c,d));".into(), "(((a,b),c),d);".into()],
            Some(&[2, 1][..]),
        ),
        (
            "disanto-figure-4",
            15,
            PUBLISHED.map(String::from).to_vec(),
            Some(&[14_400, 61_776, 2_745_600][..]),
        ),
        ("synthetic", 128, synthetic_topologies(128, 32), None),
        ("synthetic", 2048, synthetic_topologies(2048, 16), None),
        ("synthetic", 4096, synthetic_topologies(4096, 64), None),
    ];
    let gmp = Gmp::load()?;
    let arithmetic = gmp.word_arithmetic()?;
    let spf = smallest_prime_factors(cases.iter().map(|case| case.1 - 1).max().unwrap());
    println!(
        "Ranked histories of a fixed rooted binary species topology, timings ms. CPU computes binomial interleaving with GMP, {} Rayon threads. Parsing leaf names and packing internal events is measured separately for both paths. GPU full includes parent upload, exact GPU computation, and the complete padded binary output; CUDA context, SPF and work buffers are prepared.",
        rayon::current_num_threads()
    );
    with_gpu(SOURCE, |gpu| {
        let kernels = Kernels::load(gpu)?;
        let device_spf = gpu.upload(&spf)?;
        for (profile, taxa, topologies, known) in cases {
            let fixture = pack(profile, &topologies, taxa)?;
            let parse = cpu_time("species topology packing", &fixture.parents, || {
                Ok(pack(profile, &topologies, taxa)?.parents)
            })?;
            let cpu = |parallel| {
                fixture.map(parallel, |row, threads| {
                    ordinary_interleave(&arithmetic, row, threads)
                })
            };
            let expected = cpu(false)?;
            if let Some(counts) = known {
                let known: Vec<Vec<u32>> = counts.iter().map(|&count| vec![count]).collect();
                verify(&expected, &known, profile)?;
                println!("species control profile={profile} counts={counts:?}");
                if profile == "disanto-figure-4" {
                    println!(
                        "Species histories in visual panel order A/B/C. The figure caption transposes the first two counts."
                    );
                }
            }
            let cpu_serial = cpu_time("species binomial interleaving serial", &expected, || {
                cpu(false)
            })?;
            let cpu_rayon = cpu_time("species binomial interleaving Rayon", &expected, || {
                cpu(true)
            })?;
            let prime_count = spf[..taxa]
                .iter()
                .enumerate()
                .skip(2)
                .filter(|&(p, &small)| p as u32 == small)
                .count();
            let forest = GpuForest::new(gpu, &fixture, prime_count)?;
            let output_words = (forest.capacity as usize + 2) * fixture.batch;
            let [device, returned, full] = gpu_time(
                gpu,
                &forest.parents,
                &fixture.parents,
                &forest.binary,
                output_words,
                || {
                    forest.compute_hooks(gpu, &kernels)?;
                    forest.compute_exponents(gpu, &kernels, device_spf.address())?;
                    let exponents = forest.exponents.address();
                    if forest.leaf_scan.is_some() {
                        forest.product_tree(
                            gpu,
                            &kernels,
                            Leaves::OddPrime(exponents),
                            Assembly::Parallel,
                        )
                    } else {
                        forest.compute_binary(gpu, &kernels.reconstruct, exponents)
                    }
                },
                |actual| forest.check_binary(actual, &expected, "species complete count"),
            )?;
            println!(
                "species profile={profile} taxa={taxa} batch={} parent_bytes={} binary_bytes={} parse={parse:.6} cpu_gmp={cpu_serial:.6} cpu_gmp_rayon={cpu_rayon:.6} gpu_device={device:.6} gpu_return={returned:.6} gpu_full={full:.6} parity=OK",
                fixture.batch,
                fixture.parents.len() * size_of::<u32>(),
                output_words * size_of::<u32>()
            );
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn species_packing_preserves_preorder_of_binary_internal_nodes() {
        assert_eq!(
            species_parents("((taxon1,taxon2),(taxon3,(taxon4,taxon5)));").unwrap(),
            [ROOT, 0, 0, 2]
        );
        assert!(species_parents("(a,b,c);").is_err());
    }

    #[test]
    fn published_topologies_match_the_caption_counts_in_visual_order() {
        for (topology, expected) in PUBLISHED.into_iter().zip([14_400, 61_776, 2_745_600]) {
            let parents = species_parents(topology).unwrap();
            assert_eq!(parents.len(), 14);
            let hooks = forest_cpu::subtree_sizes(&parents).unwrap();
            let factorial = (1..=parents.len() as u64).product::<u64>();
            let denominator = hooks.into_iter().map(u64::from).product::<u64>();
            assert_eq!(factorial / denominator, expected);
        }
    }
}
