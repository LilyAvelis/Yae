use super::number_atlas::WordArithmetic;
use rayon::prelude::*;

const NO_PARENT: u32 = u32::MAX;
const PRODUCT_LEAF: usize = 32;
const PRODUCT_PARALLEL: usize = 1024;

pub(super) fn subtree_sizes(parents: &[u32]) -> Result<Vec<u32>, String> {
    u32::try_from(parents.len()).map_err(|_| "forest exceeds the u32 subtree size range")?;
    let mut sizes = vec![1u32; parents.len()];
    for (node, &parent) in parents.iter().enumerate().rev() {
        if parent == NO_PARENT {
            continue;
        }
        let parent = parent as usize;
        if parent >= node {
            return Err(format!("forest node {node} has invalid parent {parent}"));
        }
        sizes[parent] += sizes[node];
    }
    Ok(sizes)
}

pub(super) fn ordinary_direct(
    arithmetic: &WordArithmetic<'_>,
    parents: &[u32],
) -> Result<Vec<u32>, String> {
    let sizes = subtree_sizes(parents)?;
    let mut quotient = arithmetic.factorial(sizes.len() as u32);
    for size in sizes.into_iter().filter(|&size| size > 1) {
        // The full denominator divides n!, so each successive partial product does too.
        arithmetic.divide_exact(&mut quotient, u64::from(size));
    }
    Ok(limbs32(&quotient))
}

pub(super) fn ordinary_tree(
    arithmetic: &WordArithmetic<'_>,
    parents: &[u32],
    parallel: bool,
) -> Result<Vec<u32>, String> {
    let sizes = subtree_sizes(parents)?;
    let counts = size_histogram(&sizes);
    // When a size occurs in the denominator, cancel its matching integer in n!
    // before forming either large product. Extra copies remain in the denominator.
    let mut numerator = Vec::new();
    let mut denominator = Vec::new();
    for (size, &count) in counts.iter().enumerate().skip(2) {
        if count == 0 {
            numerator.push(size as u64);
        } else {
            denominator.extend(std::iter::repeat_n(size as u64, count as usize - 1));
        }
    }
    let numerator_product = || {
        let last = numerator.last().copied().unwrap_or(1) as usize;
        if last == numerator.len() + 1 {
            arithmetic.factorial(last as u32)
        } else {
            integer_product(arithmetic, &numerator, parallel)
        }
    };
    let denominator_product = || integer_product(arithmetic, &denominator, parallel);
    let (top, bottom) = if parallel && denominator.len() > PRODUCT_PARALLEL {
        rayon::join(numerator_product, denominator_product)
    } else {
        (numerator_product(), denominator_product())
    };
    let result = if bottom == [1] {
        top
    } else {
        arithmetic.exact_quotient(&top, &bottom)
    };
    Ok(limbs32(&result))
}

#[derive(Default)]
struct InterleaveFrame {
    node: u32,
    end: usize,
    nonleaf_nodes: u32,
    leaves: u32,
}

impl InterleaveFrame {
    fn add_child(&mut self, size: u32, terms: &mut Vec<(u32, u32)>) {
        if size == 1 {
            self.leaves += 1;
        } else {
            let choose = self.nonleaf_nodes.min(size);
            self.nonleaf_nodes += size;
            if choose != 0 {
                terms.push((self.nonleaf_nodes, choose));
            }
        }
    }

    fn finish(self, terms: &mut Vec<(u32, u32)>) {
        if self.nonleaf_nodes == 0 {
            if self.leaves > 1 {
                // A group consisting only of leaves may be permuted freely.
                terms.push((self.leaves, 0));
            }
        } else {
            // Inserting leaves one at a time gives a rising product of words.
            terms.extend((1..=self.leaves).map(|i| (self.nonleaf_nodes + i, 1)));
        }
    }
}

fn interleave_terms(parents: &[u32]) -> Result<Vec<(u32, u32)>, String> {
    let sizes = subtree_sizes(parents)?;
    let mut stack = vec![InterleaveFrame {
        node: NO_PARENT,
        end: sizes.len(),
        ..InterleaveFrame::default()
    }];
    let mut terms = Vec::new();
    for (index, (&parent, &size)) in parents.iter().zip(&sizes).enumerate() {
        while stack.last().unwrap().end <= index {
            stack.pop().unwrap().finish(&mut terms);
        }
        let frame = stack.last_mut().unwrap();
        let end = index + size as usize;
        if parent != frame.node || end > frame.end {
            return Err(format!("forest node {index} breaks DFS preorder"));
        }
        frame.add_child(size, &mut terms);
        if size > 1 {
            stack.push(InterleaveFrame {
                node: index as u32,
                end,
                ..InterleaveFrame::default()
            });
        }
    }
    for frame in stack {
        frame.finish(&mut terms);
    }
    Ok(terms)
}

pub(super) fn ordinary_interleave(
    arithmetic: &WordArithmetic<'_>,
    parents: &[u32],
    parallel: bool,
) -> Result<Vec<u32>, String> {
    let mut terms = interleave_terms(parents)?;
    terms.sort_unstable();
    let mut packed = Vec::new();
    let mut word = 1u64;
    let mut groups = Vec::new();
    for group in terms.chunk_by(|left, right| left == right) {
        let (n, k) = group[0];
        let exponent = group.len() as u32;
        if k == 1
            && let Some(factor) = u64::from(n).checked_pow(exponent)
        {
            if let Some(product) = word.checked_mul(factor) {
                word = product;
            } else {
                packed.push(vec![word]);
                word = factor;
            }
        } else {
            groups.push((n, k, exponent));
        }
    }
    if word > 1 {
        packed.push(vec![word]);
    }
    let group_product = |&(n, k, exponent): &(u32, u32, u32)| {
        if k == 1 {
            return power(arithmetic, u64::from(n), exponent);
        }
        let value = if k == 0 {
            arithmetic.factorial(n)
        } else {
            arithmetic.binomial(n, k)
        };
        if exponent == 1 {
            value
        } else {
            power_words(arithmetic, value, exponent)
        }
    };
    let mut products: Vec<_> = if parallel && groups.len() > 1 {
        groups.par_iter().map(group_product).collect()
    } else {
        groups.iter().map(group_product).collect()
    };
    products.append(&mut packed);
    let mut weights = Vec::with_capacity(products.len() + 1);
    weights.push(0);
    for product in &products {
        weights.push(weights.last().unwrap() + product.len() as u64);
    }
    Ok(limbs32(&limb_product(
        arithmetic,
        &mut products,
        &weights,
        parallel,
    )))
}

fn limb_product(
    arithmetic: &WordArithmetic<'_>,
    factors: &mut [Vec<u64>],
    weights: &[u64],
    parallel: bool,
) -> Vec<u64> {
    match factors {
        [] => vec![1],
        [only] => std::mem::take(only),
        _ => {
            let weight = weights[factors.len()] - weights[0];
            let half = weights[0] + weight / 2;
            let split = weights
                .partition_point(|&prefix| prefix < half)
                .clamp(1, factors.len() - 1);
            let (left, right) = factors.split_at_mut(split);
            let (left_weights, right_weights) = (&weights[..=split], &weights[split..]);
            let (left, right) = if parallel && weight >= PRODUCT_PARALLEL as u64 {
                rayon::join(
                    || limb_product(arithmetic, left, left_weights, true),
                    || limb_product(arithmetic, right, right_weights, true),
                )
            } else {
                (
                    limb_product(arithmetic, left, left_weights, false),
                    limb_product(arithmetic, right, right_weights, false),
                )
            };
            arithmetic.product(&left, &right)
        }
    }
}

fn integer_product(arithmetic: &WordArithmetic<'_>, values: &[u64], parallel: bool) -> Vec<u64> {
    if values.len() <= PRODUCT_LEAF {
        let mut product = vec![1];
        let mut short = 1u64;
        for &value in values {
            if let Some(fits) = short.checked_mul(value) {
                short = fits;
            } else {
                arithmetic.multiply(&mut product, short);
                short = value;
            }
        }
        if short != 1 {
            arithmetic.multiply(&mut product, short);
        }
        return product;
    }
    let (left, right) = values.split_at(values.len() / 2);
    let (left, right) = if parallel && values.len() >= PRODUCT_PARALLEL {
        rayon::join(
            || integer_product(arithmetic, left, true),
            || integer_product(arithmetic, right, true),
        )
    } else {
        (
            integer_product(arithmetic, left, false),
            integer_product(arithmetic, right, false),
        )
    };
    arithmetic.product(&left, &right)
}

fn size_histogram(sizes: &[u32]) -> Vec<u32> {
    let mut counts = vec![0; sizes.len() + 1];
    for &size in sizes {
        counts[size as usize] += 1;
    }
    counts
}

pub(super) fn smallest_prime_factors(n: usize) -> Vec<u32> {
    assert!(u32::try_from(n).is_ok(), "SPF index must fit u32");
    let mut spf = vec![0; n + 1];
    for p in 2..=n {
        if spf[p] != 0 {
            continue;
        }
        spf[p] = p as u32;
        if p <= n / p {
            for multiple in (p * p..=n).step_by(p) {
                if spf[multiple] == 0 {
                    spf[multiple] = p as u32;
                }
            }
        }
    }
    spf
}

pub(super) fn exponents_with_spf(
    parents: &[u32],
    spf: &[u32],
    parallel: bool,
) -> Result<Vec<u32>, String> {
    let size = parents.len();
    if spf.len() <= size {
        return Err(format!("SPF table does not cover forest size {size}"));
    }
    let counts = size_histogram(&subtree_sizes(parents)?);
    let numerator = |(p, &factor): (usize, &u32)| {
        if p < 2 || p != factor as usize {
            return 0;
        }
        let mut term = size / p;
        let mut exponent = 0;
        while term != 0 {
            exponent += term as u32;
            term /= p;
        }
        exponent
    };
    let mut exponents: Vec<_> = if parallel {
        spf[..=size].par_iter().enumerate().map(numerator).collect()
    } else {
        spf[..=size].iter().enumerate().map(numerator).collect()
    };

    if parallel {
        // Each local vector only contains observed factors, avoiding an n-entry
        // accumulator per worker. The final subtraction walks those sparse lists.
        const CHUNK: usize = 8192;
        let chunks: Result<Vec<_>, String> = counts
            .par_chunks(CHUNK)
            .enumerate()
            .map(|(chunk, counts)| {
                let mut factors = Vec::new();
                denominator_factors(counts, chunk * CHUNK, spf, |p, amount| {
                    factors.push((p, amount));
                    Ok(())
                })?;
                Ok(factors)
            })
            .collect();
        for (p, amount) in chunks?.into_iter().flatten() {
            subtract(&mut exponents, p, amount)?;
        }
    } else {
        denominator_factors(&counts, 0, spf, |p, amount| {
            subtract(&mut exponents, p, amount)
        })?;
    }
    Ok(exponents)
}

fn denominator_factors(
    counts: &[u32],
    offset: usize,
    spf: &[u32],
    mut emit: impl FnMut(usize, u32) -> Result<(), String>,
) -> Result<(), String> {
    for (i, &count) in counts.iter().enumerate() {
        let mut size = i + offset;
        if count == 0 || size < 2 {
            continue;
        }
        while size > 1 {
            let p = spf[size] as usize;
            if p < 2 || p > size || spf[p] as usize != p || !size.is_multiple_of(p) {
                return Err(format!("invalid SPF entry for {size}: {p}"));
            }
            size /= p;
            let mut exponent = 1;
            while size.is_multiple_of(p) {
                size /= p;
                exponent += 1;
            }
            let amount = count
                .checked_mul(exponent)
                .ok_or("denominator exponent overflows u32")?;
            emit(p, amount)?;
        }
    }
    Ok(())
}

fn subtract(exponents: &mut [u32], prime: usize, amount: u32) -> Result<(), String> {
    exponents[prime] = exponents[prime]
        .checked_sub(amount)
        .ok_or_else(|| format!("denominator uses more copies of {prime} than n!"))?;
    Ok(())
}

pub(super) fn from_exponents(
    arithmetic: &WordArithmetic<'_>,
    exponents: &[u32],
    parallel: bool,
) -> Vec<u32> {
    let factors: Vec<_> = exponents
        .iter()
        .enumerate()
        .skip(2)
        .filter_map(|(prime, &exponent)| (exponent != 0).then_some((prime as u64, exponent)))
        .collect();
    // Split near half the estimated bit length, since powers of small primes
    // can be much larger than the individual factors from most larger primes.
    let mut weights = Vec::with_capacity(factors.len() + 1);
    weights.push(0);
    for &(prime, exponent) in &factors {
        weights.push(weights.last().unwrap() + u64::from(prime.ilog2() + 1) * u64::from(exponent));
    }
    limbs32(&exponent_product(arithmetic, &factors, &weights, parallel))
}

fn exponent_product(
    arithmetic: &WordArithmetic<'_>,
    factors: &[(u64, u32)],
    weights: &[u64],
    parallel: bool,
) -> Vec<u64> {
    match factors {
        [] => vec![1],
        [(prime, exponent)] => power(arithmetic, *prime, *exponent),
        _ => {
            let half = weights[0] + (weights[factors.len()] - weights[0]) / 2;
            let split = weights
                .partition_point(|&weight| weight < half)
                .clamp(1, factors.len() - 1);
            let (left, right) = factors.split_at(split);
            let (left_weights, right_weights) = (&weights[..=split], &weights[split..]);
            let (left, right) = if parallel && factors.len() >= PRODUCT_PARALLEL {
                rayon::join(
                    || exponent_product(arithmetic, left, left_weights, true),
                    || exponent_product(arithmetic, right, right_weights, true),
                )
            } else {
                (
                    exponent_product(arithmetic, left, left_weights, false),
                    exponent_product(arithmetic, right, right_weights, false),
                )
            };
            arithmetic.product(&left, &right)
        }
    }
}

fn power(arithmetic: &WordArithmetic<'_>, base: u64, exponent: u32) -> Vec<u64> {
    if let Some(word) = base.checked_pow(exponent) {
        return vec![word];
    }
    power_words(arithmetic, vec![base], exponent)
}

fn power_words(
    arithmetic: &WordArithmetic<'_>,
    mut square: Vec<u64>,
    mut exponent: u32,
) -> Vec<u64> {
    let mut product = vec![1];
    while exponent != 0 {
        if exponent & 1 != 0 {
            product = arithmetic.product(&product, &square);
        }
        exponent >>= 1;
        if exponent != 0 {
            square = arithmetic.product(&square, &square);
        }
    }
    product
}

fn limbs32(words: &[u64]) -> Vec<u32> {
    let mut output: Vec<_> = words
        .iter()
        .flat_map(|&word| [word as u32, (word >> 32) as u32])
        .collect();
    if output.len() > 1 && output.last() == Some(&0) {
        output.pop();
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    fn orders(parents: &[u32], used: usize) -> u32 {
        if used.count_ones() as usize == parents.len() {
            return 1;
        }
        parents
            .iter()
            .enumerate()
            .filter(|&(node, &parent)| {
                used & (1 << node) == 0 && (parent == NO_PARENT || used & (1 << parent) != 0)
            })
            .map(|(node, _)| orders(parents, used | (1 << node)))
            .sum()
    }

    #[test]
    fn reverse_accumulation_and_sparse_factor_counts() {
        let forest = [NO_PARENT, 0, 1, 0, NO_PARENT, 4];
        assert_eq!(subtree_sizes(&forest).unwrap(), [4, 2, 1, 1, 2, 1]);
        let spf = smallest_prime_factors(64);
        let expected = [0, 0, 0, 2, 0, 1, 0]; // 6! / (4 × 2 × 2) = 45.
        assert_eq!(exponents_with_spf(&forest, &spf, false).unwrap(), expected);
        assert_eq!(exponents_with_spf(&forest, &spf, true).unwrap(), expected);
        assert!(subtree_sizes(&[NO_PARENT, 1]).is_err());
        assert!(subtree_sizes(&[4]).is_err());
        assert!(exponents_with_spf(&forest, &[0, 0], false).is_err());
        assert!(interleave_terms(&[NO_PARENT, NO_PARENT, 0]).is_err());
    }

    #[test]
    fn exponent_result_matches_explicit_topological_orders() {
        let fixtures: &[&[u32]] = &[
            &[],
            &[NO_PARENT],
            &[NO_PARENT, 0, 1, 2],
            &[NO_PARENT, 0, 0, 0],
            &[NO_PARENT, 0, NO_PARENT, 2, 2],
            &[NO_PARENT, 0, 1, 0, NO_PARENT, 4],
            &[
                NO_PARENT, NO_PARENT, NO_PARENT, NO_PARENT, NO_PARENT, NO_PARENT,
            ],
        ];
        let spf = smallest_prime_factors(64);
        let factorial = |n: u32| (1..=n).product::<u32>();
        for &forest in fixtures {
            let dense = exponents_with_spf(forest, &spf, false).unwrap();
            let small = dense
                .iter()
                .enumerate()
                .skip(2)
                .map(|(p, &exponent)| (p as u32).pow(exponent))
                .product::<u32>();
            let expected = orders(forest, 0);
            assert_eq!(small, expected);
            let interleaved = interleave_terms(forest)
                .unwrap()
                .into_iter()
                .map(|(n, k)| {
                    if k == 0 {
                        factorial(n)
                    } else {
                        factorial(n) / (factorial(k) * factorial(n - k))
                    }
                })
                .product::<u32>();
            assert_eq!(interleaved, expected);
        }
    }

    #[test]
    fn parallel_denominator_cancels_a_chain_across_multiple_chunks() {
        let mut parents = vec![NO_PARENT];
        parents.extend(0..8194);
        let spf = smallest_prime_factors(parents.len());
        for parallel in [false, true] {
            let result = exponents_with_spf(&parents, &spf, parallel).unwrap();
            assert_eq!(result.len(), parents.len() + 1);
            assert!(result.iter().all(|&exponent| exponent == 0));
        }
    }
}
